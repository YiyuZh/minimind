"""Train source-attributed responses using native MiniMind labels, models, CE and KL."""
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import zipfile
import subprocess

from source_plan import ARMS, CITED, PLAIN, TRAINER, render, save, sha


def read(path):
    return json.loads(path.read_bytes())


def verify_tree(tree, reference, archive, files):
    if (tree/".git").exists():
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],text=True).strip()==reference
        subprocess.run(["git","-C",str(tree),"diff","--quiet","HEAD","--",*files],check=True)
    else:
        with zipfile.ZipFile(archive) as z:
            assert z.comment.decode()==reference
            for name in files: assert (tree/name).read_bytes().replace(b"\r\n",b"\n")==z.read(name).replace(b"\r\n",b"\n")


def build_cache(tree, retrieval, study):
    import torch
    from transformers import AutoTokenizer
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    import importlib.util
    spec=importlib.util.spec_from_file_location("native_retrieval_source",retrieval/"scripts/eval_retrieval.py")
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    plan=read(study/"inputs/plan.json")
    rows=[json.loads(l) for l in (study/"inputs/train.jsonl").read_text("utf8").splitlines()]
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    native=SFTDataset.__new__(SFTDataset);native.tokenizer=tok;native.max_length=plan["fit"]["length"]
    native.bos_id=tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    native.eos_id=tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    layouts={};stats={}
    finished=list(range(0,len(rows),5))
    assert all(len({r["block"] for r in rows[i:i+5]})==1 for i in finished)
    for mode in ("short","cited","value_first","wrong_source"):
        inputs=[];labels=[];positions=[];foils=[];prefixes=[]
        for keep in (False,True):
            xs=[];ys=[];ps=[];fs=[];prefix_lengths=[]
            for record in rows:
                case,meta,full=record["case"],record["meta"],record["complete"]
                msg=api.make_messages(case,case["passages"],PLAIN if mode=="short" else CITED)
                value=case["answers"][0] if full else case["abstain"]
                support=(meta["foil_sources"] if mode=="wrong_source" else case["support_ids"]) if full else []
                text=value if mode=="short" else render(support,value,first=mode!="value_first")
                prompt=native.create_chat_prompt(msg+[{"role":"assistant","content":text}])
                prompt=post_processing_chat(prompt,remove_empty_think=not keep)
                tail=tok.eos_token+"\n";assert prompt.endswith(text+tail)
                prefix=prompt[:-len(text+tail)]
                if keep:
                    assert prefix==tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,open_thinking=False)
                ids=tok(prompt).input_ids
                assert len(ids)<=native.max_length
                all_ids=ids+[tok.pad_token_id]*(native.max_length-len(ids))
                gold=native.generate_labels(all_ids)
                assert gold.count(-100)<len(gold) and all(v==all_ids[i] for i,v in enumerate(gold) if v!=-100)
                loc=[-1,-1];foil=[-1,-1]
                if mode=="cited" and full:
                    alts=[render(meta["foil_sources"],value),render(support,meta["foil"])]
                    for j,alt in enumerate(alts):
                        neg=tok(prefix+alt+tail).input_ids
                        k=next(i for i,(a,b) in enumerate(zip(ids,neg)) if a!=b)
                        assert gold[k]==ids[k] and gold[k]!=-100 and ids[k]!=neg[k]
                        loc[j],foil[j]=k,neg[k]
                    assert 0<loc[0]<loc[1]
                xs.append(all_ids);ys.append(gold);ps.append(loc);fs.append(foil);prefix_lengths.append(len(tok(prefix).input_ids))
            inputs.append(xs);labels.append(ys);positions.append(ps);foils.append(fs);prefixes.append(prefix_lengths)
        layouts[mode]={k:torch.tensor(v,dtype=torch.int16) for k,v in [("x",inputs),("y",labels),("p",positions),("f",foils),("prefix",prefixes)]}
        y=layouts[mode]["y"]
        stats[mode]={"nonignored_over_both_renders":int(y.ne(-100).sum()),"max_length":int(layouts[mode]["x"].ne(tok.pad_token_id).sum(-1).max()),
                     "complete":sum(r["complete"] for r in rows)}
    a,b=layouts["cited"],layouts["wrong_source"]
    same_masks=(a["y"].ne(-100)==b["y"].ne(-100)).all(-1)
    # Both labels contain exactly the same answer with only a different opaque source in the response.
    stats["matching"]={"source_first_vs_sham_equal_label_counts":int((a["y"].ne(-100).sum(-1)==b["y"].ne(-100).sum(-1)).sum()),
                       "source_first_vs_sham_equal_label_masks":int(same_masks.sum()),"rendered_rows":len(rows)*2,
                       "source_first_vs_value_first_equal_label_counts":int((a["y"].ne(-100).sum(-1)==layouts["value_first"]["y"].ne(-100).sum(-1)).sum())}
    assert stats["matching"]["source_first_vs_sham_equal_label_masks"]==len(rows)*2
    assert torch.equal(a["prefix"],b["prefix"]) and torch.equal(a["prefix"],layouts["value_first"]["prefix"])
    path=study/"tensors.pt";tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:torch.save(layouts,f)
    tmp.replace(path)
    save(study/"layout.json",{"plan":sha(study/"inputs/plan.json"),"script":sha(Path(__file__)),"tensor_sha256":sha(path),"layouts":stats})
    print("materialized",stats,flush=True)
    return layouts


def schedule(seed, n, epochs):
    import torch
    result=[]
    order_hash=hashlib.sha256()
    for epoch in range(epochs):
        rng=random.Random(10_000*seed+epoch)
        blocks=list(range(n//5));rng.shuffle(blocks)
        seen=[]
        for begin in range(0,len(blocks),2):
            ids=[]
            for block in blocks[begin:begin+2]:
                siblings=list(range(block*5,block*5+5));rng.shuffle(siblings);ids.extend(siblings)
            keep=[int(rng.random()<.2) for _ in ids]
            order_hash.update(json.dumps([ids,keep],separators=(",",":")).encode());seen.extend(ids)
            result.append((torch.tensor(keep),torch.tensor(ids)))
        assert sorted(seen)==list(range(n))
    return result,order_hash.hexdigest()


def fit(tree, study, root, layouts, tag, arm, seed, moe, plan, adapted=None):
    import psutil
    import torch
    import torch.nn.functional as F
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    from trainer.trainer_utils import get_lr,setup_seed
    from trainer.train_distillation import distillation_loss
    cfg=plan["fit"];setup_seed(seed)
    def init(is_moe,path):
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=is_moe))
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        return model.to("cuda")
    device="cuda"
    official=root/"weights"
    it_moe=official/"full_sft_768_moe.pth"
    student=init(moe,it_moe if moe else official/"full_sft_768.pth").train()
    teacher=None
    if arm in ("kd_official","kd_adapted"):
        teacher=init(True,it_moe if arm=="kd_official" else adapted).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(student.parameters(),lr=cfg["lr"])
    layout_name=arm if arm in ("short","value_first","wrong_source") else "cited"
    data=layouts[layout_name]
    batches,order_digest=schedule(seed,data["x"].shape[1],cfg["epochs"])
    assert len(batches)==cfg["updates"]
    trace=[]; tracked=hashlib.sha256(); label_stream=hashlib.sha256(); source_critical=0; value_critical=0
    process=psutil.Process();peak_rss=0;torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    for step,(keep,ids) in enumerate(batches,1):
        chosen_x=data["x"][keep,ids];chosen_y=data["y"][keep,ids]
        tracked.update(chosen_x.numpy().tobytes());label_stream.update(chosen_y.numpy().tobytes())
        x=chosen_x.to(device,dtype=torch.long);y=chosen_y.to(device,dtype=torch.long)
        active=y[:,1:].ne(-100)
        b,t=active.nonzero(as_tuple=True);indices=b*x.size(1)+t;target=y[b,t+1]
        rate=get_lr(step,len(batches),cfg["lr"],cfg["warmup_ratio"]);optimizer.param_groups[0]["lr"]=rate
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            output=student(x,logit_indices=indices)
        logits=output.logits.float();ce=F.cross_entropy(logits,target);loss=ce
        extra=0.;kl=0.
        if arm in ("contrast","critical_ce"):
            pos=data["p"][keep,ids].to(device,dtype=torch.long);other=data["f"][keep,ids].to(device,dtype=torch.long)
            row,role=pos.ge(0).nonzero(as_tuple=True)
            loc=pos[row,role];wrong=other[row,role]
            # The compact logits preserve the row-major order of nonignored next-token labels.
            correspondence=active.reshape(-1).cumsum(0)-1;at=correspondence[row*(x.size(1)-1)+loc-1]
            assert torch.equal(target[at],y[row,loc]) and torch.all(active[row,loc-1])
            g=logits[at,target[at]];negative=logits[at,wrong]
            source_critical+=int(role.eq(0).sum());value_critical+=int(role.eq(1).sum())
            if arm=="contrast":
                auxiliary=F.softplus(negative-g).mean()
                if step in (1,len(batches)):
                    scalar=F.cross_entropy(torch.stack((g,negative),-1),torch.zeros_like(at));torch.testing.assert_close(auxiliary,scalar)
            else: auxiliary=F.cross_entropy(logits[at],target[at])
            loss=(1-cfg["aux_mix"])*ce+cfg["aux_mix"]*auxiliary;extra=auxiliary.detach().item()
        if teacher is not None:
            with torch.no_grad():teacher_logits=teacher(x,logit_indices=indices).logits
            kd=distillation_loss(logits,teacher_logits,temperature=cfg["temperature"]);loss=.5*ce+.5*kd;kl=kd.detach().item()
        if moe:loss=loss+output.aux_loss
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(student.parameters(),1.0));assert norm>=0 and norm<float("inf")
        optimizer.step()
        trace.append(dict(step=step,labels=target.numel(),ce=float(ce.detach()),extra=extra,kl=kl,loss=float(loss.detach()),lr=rate))
        peak_rss=max(peak_rss,process.memory_info().rss)
        if step%120==0: print(tag,step,"CE",round(trace[-1]["ce"],4),flush=True)
    folder=study/"weights"/tag;folder.mkdir(parents=True,exist_ok=True)
    dest=folder/("trial_768_moe.pth" if moe else "trial_768.pth");tmp=dest.with_suffix(".tmp")
    with tmp.open("wb") as f:torch.save({k:v.detach().half().cpu() for k,v in student.state_dict().items()},f)
    tmp.replace(dest)
    tracefile=study/"traces"/(tag+".json");save(tracefile,trace)
    info=dict(arm=arm,seed=seed,moe=moe,weight=sha(dest),parameters=sum(p.numel() for p in student.parameters()),
              updates=len(trace),effective_labels=sum(r["labels"] for r in trace),source_critical=source_critical,value_critical=value_critical,
              input_sha256=tracked.hexdigest(),label_sha256=label_stream.hexdigest(),batch_order_sha256=order_digest,
              trace_sha256=sha(tracefile),mode=layout_name,final_ce=trace[-1]["ce"],seconds=round(time.monotonic()-start,2),
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_worker_rss_bytes=peak_rss)
    if arm=="kd_adapted":info["teacher_sha256"]=sha(adapted)
    if arm=="kd_official":info["teacher_sha256"]=sha(it_moe)
    return info


def main(root,tree,retrieval,study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    import transformers
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    under=study/"inputs";plan=read(under/"plan.json")
    for name,check in plan["files"].items():assert sha(under/name)==check
    for name,check in plan["official_weights"].items():assert sha(root/"weights"/name)==check
    verify_tree(tree,TRAINER,root/"sources/projection-7b6a6be0.zip",["trainer/train_distillation.py","model/model_minimind.py","dataset/lm_dataset.py","trainer/trainer_utils.py","model/tokenizer.json","model/tokenizer_config.json"])
    verify_tree(retrieval,plan["reference_retrieval"],root/"sources/binding-b3ed411c.zip",["scripts/eval_retrieval.py","eval_llm.py"])
    layout_path=study/"layout.json"
    if layout_path.is_file():
        record=read(layout_path)
        assert record["script"]==sha(Path(__file__)) and record["tensor_sha256"]==sha(study/"tensors.pt") and record["plan"]==sha(under/"plan.json")
        tensors=torch.load(study/"tensors.pt",map_location="cpu",weights_only=True)
    else:tensors=build_cache(tree,retrieval,study)
    if os.environ.get("SOURCE_PREP_ONLY")=="1":return
    (study/"traces").mkdir(exist_ok=True);(study/"weights").mkdir(exist_ok=True)
    path=study/"training.json"
    signature={"script":sha(Path(__file__)),"plan":sha(under/"plan.json"),"layout":sha(layout_path),"trainer":TRAINER,
               "torch":str(torch.__version__),"transformers":transformers.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)}
    matrix=read(path) if path.exists() else {"signature":signature,"runs":{}}
    assert matrix["signature"]==signature
    todo=[("adapted-teacher","contrast",plan["teacher_seed"],True)]+[(f"{arm}-{seed}",arm,seed,False) for seed in plan["seeds"] for arm in ARMS]
    for tag,arm,seed,moe in todo:
        target=study/"weights"/tag/("trial_768_moe.pth" if moe else "trial_768.pth")
        if tag in matrix["runs"]:
            assert sha(target)==matrix["runs"][tag]["weight"]
            continue
        adapted=study/"weights/adapted-teacher/trial_768_moe.pth"
        if arm=="kd_adapted":assert sha(adapted)==matrix["runs"]["adapted-teacher"]["weight"]
        rec=fit(tree,study,root,tensors,tag,arm,seed,moe,plan,adapted)
        if arm in ("contrast","critical_ce"):assert rec["source_critical"]==rec["value_critical"]==2880
        matrix["runs"][tag]=rec
        if not moe:
            same=[v for v in matrix["runs"].values() if not v["moe"] and v["seed"]==seed]
            assert len({v["batch_order_sha256"] for v in same})==1
            same_layout=[v for v in same if v["mode"]=="cited"]
            if same_layout:assert len({(v["input_sha256"],v["label_sha256"],v["effective_labels"]) for v in same_layout})==1
            if "cited-"+str(seed) in matrix["runs"] and arm=="wrong_source":
                assert rec["effective_labels"]==matrix["runs"]["cited-"+str(seed)]["effective_labels"]
        save(path,matrix);print("trained",tag,rec["weight"][:12],rec["seconds"],flush=True)
        gc.collect();torch.cuda.empty_cache()
    assert len(matrix["runs"])==25
    print("ALL 25 FITS COMPLETE",flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:5]))
