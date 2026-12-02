"""Measure fp32 gradient parity, real 32-update CUDA trajectories and upstream checkpoints on the frozen transfer set."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(root, sha):
    import datasets
    import torch
    root = root.resolve()
    torch.set_num_threads(2)
    src = root/"validation-inputs"
    prior = root/"results"/"distillation-scope-deterministic"
    training = read(prior/"matrix.json")
    native = read(root/"results"/"retrieval-checkpoints"/"native-trial.json")
    out = root/"results"/"distill-projection"
    outputs = out/("trajectory-"+sha[:8])
    outputs.mkdir(exist_ok=True)
    evaluator=root/"trees"/"retrieval-final-0352c920"
    candidate=root/"trees"/("projection-"+sha[:8])
    baseline=root/"trees"/"baseline"
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    proof_file=out/("precision-transfer-"+sha[:8]+".json")
    proof=read(proof_file) if proof_file.exists() else {"candidate":sha, "fp32":{}, "trajectories":{}, "upstream_models":{}}
    def save():
        tmp=proof_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(proof_file)
    def run(tag,argv,cwd,tree):
        log=outputs/(tag+".log")
        with log.open("w",encoding="utf-8") as stream:
            p=subprocess.run([sys.executable,"-B","-u",*map(str,argv)],cwd=cwd,
                             env=dict(env,PYTHONPATH=str(tree)),stdout=stream,stderr=subprocess.STDOUT)
        text=log.read_text(encoding="utf-8",errors="replace")
        if p.returncode:raise RuntimeError(tag+"\n"+text[-2800:])
        return text
    def difference(a,b):
        assert a.keys()==b.keys()
        error,norm,maximum,n=0.,0.,0.,0
        for k in a:
            delta=a[k].double()-b[k].double()
            error+=delta.square().sum().item()
            norm+=a[k].double().square().sum().item()
            maximum=max(maximum,delta.abs().max().item())
            n+=delta.numel()
        return {"max_abs":maximum,"relative_l2":(error/norm)**.5,"stored_values":n,"tensors":len(a)}
    def state(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    def file_hash(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    for shape in ("native-340-b8-median","retrieval-160-b5-median"):
        if shape in proof["fp32"]:continue
        with TemporaryDirectory(dir=out) as temp:
            t=Path(temp)
            metrics={}
            for variant in ("before","after"):
                dst=t/(variant+".json")
                run("grad-fp32-"+shape+"-"+variant,[src/"distill_projection_benchmark.py","child",root,sha,variant,shape,"gradient_fp32",dst],root,src)
                metrics[variant]=read(dst)
            values=difference(state(t/"before.pt"),state(t/"after.pt"))
            proof["fp32"][shape]={"metrics":metrics,**values}
            save()
            print("fp32",shape,values,flush=True)
    def evaluate(label,weight_dir,weight,moe=False,mode="chat",data="transfer"):
        dst=outputs/(label+".json")
        cases=src/("scope-transfer.jsonl" if data=="transfer" else "retrieval-holdout.jsonl")
        run(label,["eval_llm.py","--save_dir",weight_dir,"--weight",weight,"--use_moe",int(moe),"--device","cuda",
                   "--retrieval_prompt",mode,"--retrieval_eval",cases,dst,"--retrieval_k",2,"--max_new_tokens",48],evaluator,evaluator)
        r=read(dst)
        assert r["settings"]["cases_sha256"]==file_hash(cases)
        return r
    shared=root/"weights"
    for name,expected in native["official_weight_sha256"].items():
        assert file_hash(shared/name)==expected
    for order in (42,17):
        key=str(order)
        if key in proof["trajectories"]:continue
        trajectories={}
        for label,tree in (("before",baseline),("default",candidate),("after",candidate)):
            work=outputs/(label+"-workspace")
            for folder in ("trainer","model","out"):
                (work/folder).mkdir(parents=True,exist_ok=True)
            for f in (tree/"model").glob("*.json"):
                shutil.copyfile(f,work/"model"/f.name)
            for nm in ("full_sft_768.pth","full_sft_768_moe.pth"):
                path=work/"out"/nm
                if not path.exists():os.link(shared/nm,path)
                assert path.samefile(shared/nm)
            name=f"trajectory_{label}_{order}"
            cmd=[src/"distill_scope_trial.py","deterministic",tree/"trainer"/"train_distillation.py",
                 "--from_student_weight","full_sft","--from_teacher_weight","full_sft","--student_use_moe",0,
                 "--teacher_use_moe",1,"--device","cuda","--dtype","bfloat16","--epochs",1,"--batch_size",5,
                 "--accumulation_steps",1,"--max_seq_len",160,"--learning_rate","0.00002","--alpha",0.5,
                 "--temperature",1.5,"--num_workers",0,"--from_resume",0,"--log_interval",8,"--save_interval",1000,
                 "--save_weight",name,"--save_dir",outputs,"--data_path",src/f"retrieval-train-order-{order}.jsonl"]
            if label=="after":
                cmd.append("--supervised_logits")
            log=run(name+"-train",cmd,work/"trainer",tree)
            assert "(32/32), loss:" in log
            weight=outputs/(name+"_768.pth")
            trajectory={"weight_sha256":file_hash(weight),"updates":32}
            if label in ("before","default"):
                previous=prior/"weights"/(f"o{order}_s42_all_768.pth")
                control=difference(state(weight),state(previous))
                assert control["max_abs"]==0, control
                trajectory["matches_frozen_native_weights"]=True
            for ds in ("transfer","previous"):
                # Bitwise-identical native weights have already been scored on both frozen sets.
                ref=read(prior/(f"o{order}_s42_all-"+ds+".json"))
                result=ref if label in ("before","default") else evaluate(name+"-"+ds,outputs,name,data=ds)
                s=result["summary"]
                assert s["retrieval"]==ref["summary"]["retrieval"]
                equal=sum(refrow["runs"][mode]["answer"]==row["runs"][mode]["answer"] and refrow["runs"][mode]["finish"]==row["runs"][mode]["finish"]
                          for refrow,row in zip(ref["cases"],result["cases"],strict=True) for mode in row["runs"])
                trajectory[ds]={"summary":s,"same_reply_and_finish_as_baseline":equal,"conditions":len(result["cases"])*3}
            trajectories[label]=trajectory
        trajectories["native_vs_candidate_weights"]=difference(state(outputs/f"trajectory_before_{order}_768.pth"),state(outputs/f"trajectory_after_{order}_768.pth"))
        proof["trajectories"][key]=trajectories
        save()
        print("native training",key,trajectories["native_vs_candidate_weights"],flush=True)
    for tag,weight,moe,mode in (("pretrain-plain","pretrain",False,"plain"),("pretrain-chat","pretrain",False,"chat"),
                                 ("dense-sft","full_sft",False,"chat"),("moe-sft","full_sft",True,"chat")):
        if tag in proof["upstream_models"]:continue
        r=evaluate("official-"+tag,shared,weight,moe,mode)
        proof["upstream_models"][tag]=r["summary"]
        save()
        print(tag,r["summary"]["candidate_preferences"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
