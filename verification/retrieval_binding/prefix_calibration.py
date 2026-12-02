"""Compare the training and inference teacher at the same factual answer positions."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

from binding_train import read, save, digest


def main(root, tree, study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindForCausalLM, MiniMindConfig
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    torch.set_num_threads(2)
    plan=read(study/"inputs/plan.json")
    weight=root/"weights/full_sft_768_moe.pth"
    assert digest(weight)==plan["official_weights"][weight.name]
    meta=[json.loads(x) for x in (study/"inputs/train-meta.jsonl").read_text("utf8").splitlines()]
    rows=[json.loads(x) for x in (study/"inputs/train.jsonl").read_text("utf8").splitlines()]
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    data=SFTDataset.__new__(SFTDataset); data.tokenizer=tok;data.max_length=192
    data.bos_id=tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    data.eos_id=tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    full=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=True)).eval().to("cuda")
    full.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    support=[i for i,m in enumerate(meta) if m["foil"] is not None]
    examples={}
    for keep in (False,True):
        ex=[]
        for i in support:
            conv=rows[i]["conversations"]
            rendered=data.create_chat_prompt(conv)
            rendered=post_processing_chat(rendered,remove_empty_think=not keep)
            ids=tok(rendered).input_ids
            assert len(ids)<=192 and ("<think>\n\n</think>\n\n" in rendered)==keep
            ids=ids+[tok.pad_token_id]*(192-len(ids))
            gold=tok.encode(meta[i]["gold"],add_special_tokens=False)+[tok.eos_token_id]
            foil=tok.encode(meta[i]["foil"],add_special_tokens=False)+[tok.eos_token_id]
            offset=next(j for j,(g,f) in enumerate(zip(gold,foil)) if g!=f)
            labels=data.generate_labels(ids)
            starts=[j for j in range(len(labels)-len(gold)+1) if labels[j:j+len(gold)]==gold]
            assert len(starts)==1
            j=starts[0]+offset
            ex.append((i,ids,j-1,gold[offset],foil[offset]))
        examples[keep]=ex
    recs=[]
    for dtype in ("float32","float16"):
        full=full.to(getattr(torch,dtype));assert str(next(full.parameters()).dtype)=="torch."+dtype
        for keep,ex in examples.items():
            for start in range(0,len(ex),5):
                batch=ex[start:start+5]
                with torch.inference_mode():
                    x=torch.tensor([s[1] for s in batch],device="cuda")
                    logits=full(x).logits
                    assert str(logits.dtype)=="torch."+dtype
                    z=logits[torch.arange(len(batch),device="cuda"),[s[2] for s in batch]].float()
                    top=z.argmax(-1).tolist()
                    for t in (1.,1.5):
                        p=(z/t).softmax(-1)
                        for j,(idx,_,__,gold,foil) in enumerate(batch):
                            recs.append({"index":idx,"keep_empty_think":keep,"dtype":dtype,"temperature":t,"gold_id":gold,"foil_id":foil,
                                         "p_gold":p[j,gold].item(),"p_foil":p[j,foil].item(),"winner_id":top[j],
                                         "winner_text":tok.decode([top[j]],skip_special_tokens=False),"p_winner":p[j,top[j]].item()})
    assert len(recs)==1280
    lookup={(r["index"],r["keep_empty_think"],r["dtype"],r["temperature"]):r for r in recs}
    groups={}
    for dtype in ("float32","float16"):
        for keep in (False,True):
            for t in (1.,1.5):
                rows_=[lookup[i,keep,dtype,t] for i in support]
                tops=Counter((r["winner_id"],r["winner_text"]) for r in rows_)
                summary=dict(cases=len(rows_),gold_beats_foil=sum(r["p_gold"]>r["p_foil"] for r in rows_),
                             gold_is_vocab_top=sum(r["winner_id"]==r["gold_id"] for r in rows_),
                             foil_is_vocab_top=sum(r["winner_id"]==r["foil_id"] for r in rows_),
                             median_pair_mass=statistics.median(r["p_gold"]+r["p_foil"] for r in rows_),
                             top_tokens=[dict(id=k[0],text=k[1],count=v) for k,v in tops.most_common(12)])
                cells=defaultdict(dict)
                for row in rows_:
                    m=meta[row["index"]]
                    side,world,order=m["side"],m["world"],m["order"]
                    canonical=1 if (side^world)==0 else -1
                    cells[m["unit"]][side,world,order]=canonical*math.log(row["p_gold"]/row["p_foil"])
                axes={}
                for dim,name in enumerate(("query","facts","order")):
                    differences=[]
                    flips=0; gold_both=0
                    for cube in cells.values():
                        for key,value in cube.items():
                            if key[dim]:continue
                            partner=list(key);partner[dim]=1;v=cube[tuple(partner)]
                            differences.append(abs(value-v))
                            flips+=value*v<0
                            if name!="order":
                                expect=1 if (key[0]^key[1])==0 else -1
                                gold_both+=value*expect>0 and v*expect<0
                    axes[name]=dict(pairs=len(differences),median_absolute_A_to_B_log_odds_change=statistics.median(differences),
                                    preferred_candidate_changed=flips, **({"both_gold":gold_both} if name!="order" else {}))
                summary["single_axis_changes"]=axes
                groups[f"{dtype}-keep{int(keep)}-T{t}"]=summary
    # Identify the matching render on each observed minibatch. Reordered evaluation batches can change rounding.
    match={}
    for seed in (42,73,107):
        source=study/"traces"/f"native-{seed}-teacher.jsonl"
        traces=[r for l in source.read_text("utf8").splitlines() for r in json.loads(l)["choices"]]
        errors=[]
        for row in traces:
            errors.append(min(max(abs(row["teacher_gold"]-lookup[row["index"],keep,"float32",1.5]["p_gold"]),
                                  abs(row["teacher_foil"]-lookup[row["index"],keep,"float32",1.5]["p_foil"])) for keep in (False,True)))
        match[str(seed)]={"n":len(errors),"median_min_absolute_difference":statistics.median(errors),"max_min_absolute_difference":max(errors)}
    save(study/"prefix-calibration.json",{"weights":digest(weight),"script_sha256":digest(Path(__file__)),"cells":recs,"summary":groups,"native_match":match})
    print("prefix calibration",len(recs),match,flush=True)
    for key,g in groups.items():print(key,g["gold_is_vocab_top"],g["foil_is_vocab_top"],round(g["median_pair_mass"],6),g["top_tokens"][:3])


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
