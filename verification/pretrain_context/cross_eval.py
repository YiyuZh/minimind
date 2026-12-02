"""Score continuous held documents and native greedy continuations on every frozen checkpoint."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from cross_plan import dump, sha
from cross_train import PLAN_SHA, file_sha


def evaluate(model, held, tok, lengths, horizon):
    import torch
    device = model.device
    outputs = []
    for meta, seq in held:
        x = torch.tensor([seq], device=device)
        gold = x[:,1:]
        logits = model(x[:,:-1]).logits.float()
        nll = -logits.log_softmax(-1).gather(-1,gold.unsqueeze(-1)).squeeze(-1)
        assert torch.isfinite(nll).all()
        outputs.append({**meta, "tokens":gold.numel(),"nll_sum":nll.double().sum().item(),
                        "end_nll":nll[0,-1].item(),"end_top1":int(logits[0,-1].argmax().item()==tok.eos_token_id),
                        "prefixes":{}})
    indices = [i for i,(m,_) in enumerate(held) if m["band"] in ("long","extended")]
    assert len(indices)==64
    for length in lengths:
        for i in range(0,len(indices),8):
            group = indices[i:i+8]
            rows = [held[idx][1][:length+horizon] for idx in group]
            assert all(len(seq)==length+horizon and tok.eos_token_id not in seq for seq in rows)
            x = torch.tensor(rows,device=device)
            gold = x[:,length:]
            # Use all logits then explicitly take the required positions, independently of the public CLI.
            logits = model(x[:,:-1]).logits[:,length-1:,:].float()
            logp = logits.log_softmax(-1)
            nll = -logp.gather(-1,gold.unsqueeze(-1))[:,:,0]
            top = logits.argmax(-1).eq(tok.eos_token_id).tolist()
            peos = logp[:,:,tok.eos_token_id].exp().tolist()
            generated = model.generate(inputs=x[:,:length],max_new_tokens=horizon,do_sample=False,use_cache=True,
                                       repetition_penalty=1.,eos_token_id=tok.eos_token_id)[:,length:].tolist()
            for j,(idx,ids) in enumerate(zip(group,generated)):
                step = ids.index(tok.eos_token_id)+1 if tok.eos_token_id in ids else None
                if step is not None:
                    ids=ids[:step]
                ref=rows[j][length:]
                outputs[idx]["prefixes"][str(length)]={"eos_step":step,"correct_first":ids[0]==ref[0],
                    "exact_span":ids==ref,"nll_sum":nll[j].double().sum().item(),"forced_eos_top1":top[j],
                    "forced_eos_probability":peos[j],"generated_ids_sha256":sha(json.dumps(ids,separators=(",",":")).encode())}
    return outputs


def summarize(rows,lengths,horizon):
    total = sum(r["tokens"] for r in rows)
    out={"all_tokens":total,"all_nll":sum(r["nll_sum"] for r in rows)/total,"natural":{},"prefixes":{}}
    for band in ("short","near","long","extended"):
        band_rows=[r for r in rows if r["band"]==band]
        out["natural"][band]={"docs":len(band_rows),"eos_nll":sum(r["end_nll"] for r in band_rows)/len(band_rows),
                              "eos_top1":sum(r["end_top1"] for r in band_rows)}
    for length in lengths:
        docs=[r["prefixes"][str(length)] for r in rows if str(length) in r["prefixes"]]
        hist=Counter(d["eos_step"] for d in docs if d["eos_step"] is not None)
        out["prefixes"][str(length)]={"docs":len(docs),"early_eos":sum(hist.values()),
            "first_eos_by_step":[hist[i] for i in range(1,horizon+1)],"correct_first":sum(d["correct_first"] for d in docs),
            "exact_span":sum(d["exact_span"] for d in docs),"gold_tokens":len(docs)*horizon,
            "mean_gold_nll":sum(d["nll_sum"] for d in docs)/(len(docs)*horizon),
            "forced_eos_top1_by_step":[sum(d["forced_eos_top1"][i] for d in docs) for i in range(horizon)],
            "forced_eos_probability_by_step":[sum(d["forced_eos_probability"][i] for d in docs)/len(docs) for i in range(horizon)]}
    return out


def main(root, tree):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(tree))
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    study=root/"results/pretrain-context-study"
    pf=study/"inputs/plan.json"
    assert file_sha(pf)==PLAN_SHA
    plan=json.loads(pf.read_bytes())
    mf=study/"matrix.json"
    matrix=json.loads(mf.read_bytes())
    held_file=study/"inputs/held.jsonl"
    assert file_sha(held_file)==plan["files"]["held"] and matrix["plan_sha256"]==PLAN_SHA
    tok=AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True)
    held=[]
    for meta,line in zip(plan["held"],held_file.read_text("utf8").splitlines(),strict=True):
        text=json.loads(line)["text"]
        ids=tok.encode(text,add_special_tokens=False)
        assert sha(text.encode())==meta["sha256"] and len(ids)==meta["length"] and set(ids).isdisjoint(tok.all_special_ids)
        held.append((meta,[tok.bos_token_id,*ids,tok.eos_token_id]))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
    assert max(len(s) for _,s in held)<=model.config.max_position_embeddings
    weights={"official":(root/"weights/pretrain_768.pth", plan["official_weight_sha256"])}
    for name,row in matrix["trials"].items():
        weights[name]=(study/"trials"/name/"step_768.pth",row["sha256"])
    out={"plan_sha256":PLAN_SHA,"matrix_sha256":file_sha(mf),"evaluator_sha256":file_sha(Path(__file__)),"models":{}}
    raw=study/"observations.jsonl"
    with torch.inference_mode(), raw.open("w",encoding="utf8",newline="\n") as f:
        for name,(path,digest) in weights.items():
            assert file_sha(path)==digest
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            rows=evaluate(model,held,tok,plan["prefix_lengths"],plan["horizon"])
            for row in rows:
                f.write(json.dumps({"model":name,**row},separators=(",",":"),allow_nan=False)+"\n")
            summary=summarize(rows,plan["prefix_lengths"],plan["horizon"])
            out["models"][name]=summary
            print(name,"early339",summary["prefixes"]["339"]["early_eos"],"shortEOS",
                  round(summary["natural"]["short"]["eos_nll"],4),"whole", round(summary["all_nll"],4),flush=True)
    out["observations_sha256"]=file_sha(raw)
    diffs=[]
    for seed in plan["seeds"]:
        a,b=[out["models"][arm+"-"+str(seed)] for arm in ("fixed","mixed")]
        diffs.append({"seed":seed,"drop_at_339":(a["prefixes"]["339"]["early_eos"]-b["prefixes"]["339"]["early_eos"])/64,
            "short_eos_delta":b["natural"]["short"]["eos_nll"]-a["natural"]["short"]["eos_nll"],
            "near_eos_delta":b["natural"]["near"]["eos_nll"]-a["natural"]["near"]["eos_nll"],
            "all_nll_delta":b["all_nll"]-a["all_nll"]})
    out["primary_paired_seeds"]=diffs
    out["met_registered_criteria"]=(all(d["drop_at_339"]>=.20 for d in diffs) and
        all(sum(d[key] for d in diffs)/len(diffs)<=limit for key,limit in
            (("short_eos_delta",.10),("near_eos_delta",.15),("all_nll_delta",.05))))
    dump(study/"outcomes.json",out)


if __name__=="__main__":
    main(*[Path(s).resolve() for s in sys.argv[1:]])
