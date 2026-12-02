"""Run the native CLI on matched teacher-ranked and random data, then score every saved student."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

from teacher_retrieval_cases import EVALUATOR


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path,data):
    stage=path.with_suffix(".tmp")
    stage.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    stage.replace(path)


def train_entry(tree, seed, args):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from trainer import trainer_utils
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    # The upstream CLI fixes the seed at 42, at startup and at each epoch.
    # The first block calls it untouched. The second substitutes only its seed offset.
    if seed!=42:
        native_seed=trainer_utils.setup_seed
        def shifted(value):
            return native_seed(value+(seed-42))
        trainer_utils.setup_seed=shifted
    script=tree/"trainer/train_distillation.py"
    sys.argv=[str(script),*args]
    runpy.run_path(str(script),run_name="__main__")


def observations(report):
    answerable=[r for r in report["cases"] if r.get("support_ids") and
                set(r["support_ids"]).issubset(r["found_support_ids"])]
    pairs={}
    for r in answerable:
        if "pair_id" in r:
            pairs.setdefault(r["pair_id"],[]).append(r)
    def correct_both(row):
        return all(row["runs"][o]["exact_answer"] for o in ("ranked","reversed"))
    primary=sum(correct_both(r) and r["runs"]["without_support"]["abstained"] for r in answerable)
    both=sum(len(group)==2 and all(correct_both(r) for r in group) for group in pairs.values())
    return {"complete":len(answerable),"primary":primary, "both_orders_exact":sum(map(correct_both,answerable)),
            "worlds_and_orders_exact":both, "summary":report["summary"]}


def main(root):
    root=root.resolve()
    tree=root/"trees/baseline"
    evaluator=root/"trees"/("retrieval-final-"+EVALUATOR[:8])
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from dataset.lm_dataset import SFTDataset
    from trainer.trainer_utils import setup_seed
    torch.set_num_threads(2)
    work=root/"results/teacher-selection"
    inputs=work/"inputs"
    selection=read(work/"selection.json")
    plan=read(inputs/"plan.json")
    assert sha(inputs/"plan.json")==selection["plan_sha256"]
    assert sha(inputs/"test-cases.jsonl")==plan["files"]["test-cases"]
    assert sha(inputs/"dev-cases.jsonl")==plan["files"]["dev-cases"]
    paths={k:inputs/(k+"-train.jsonl") for k in ("random","ranked")}
    assert all(sha(p)==selection["training_files"][k] for k,p in paths.items())
    native=root/"results/retrieval-checkpoints/native-trial.json"
    official=read(native)["official_weight_sha256"]
    common=work/"native-work"
    for dir_ in (common/"out",common/"trainer",common/"model",work/"reports",work/"logs",work/"weights"):
        dir_.mkdir(parents=True,exist_ok=True)
    for file in (tree/"model").glob("*.json"):
        shutil.copyfile(file,common/"model"/file.name)
    for name in ("full_sft_768.pth","full_sft_768_moe.pth"):
        file=root/"weights"/name
        assert sha(file)==official[name]
        target=common/"out"/name
        if not target.exists():os.link(file,target)
        assert target.samefile(file)
    dest=work/"matrix.json"
    signature={"plan":sha(inputs/"plan.json"),"selection":sha(work/"selection.json"),"training_inputs":selection["training_files"],
               "official_weights":{n:official[n] for n in ("full_sft_768.pth","full_sft_768_moe.pth")},
               "runner_sha256":sha(Path(__file__)),"native_trainer_sha256":sha(tree/"trainer/train_distillation.py")}
    matrix=read(dest) if dest.exists() else {"signature":signature,"label_checks":{},"runs":{},"official":{}}
    assert matrix["signature"]==signature
    tk=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    ds={k:SFTDataset(str(path),tk,max_length=192) for k,path in paths.items()}
    for seed in (42,73):
        layouts={}
        for k,data in ds.items():
            setup_seed(seed)
            order=torch.randperm(len(data)).tolist()
            layouts[k]=[]
            for idx in order:
                x,y=data[idx]
                layouts[k].append((idx,int((x!=tk.pad_token_id).sum()),tuple(y[y!=-100].tolist())))
        assert layouts["random"]==layouts["ranked"] and len(layouts["ranked"])==200
        values=layouts["ranked"]
        matrix["label_checks"][str(seed)]={"rows":len(values),"nonpad_tokens":sum(r[1] for r in values),
                "supervised_tokens":sum(len(r[2]) for r in values),"same_at_every_slot":True,
                "permutation_and_active_targets_sha256":hashlib.sha256(json.dumps(values).encode()).hexdigest()}
    save(dest,matrix)
    env=dict(os.environ,PYTHONPATH=str(tree),CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    def run(tag,argv,cwd,code_tree):
        log=work/"logs"/(tag+".log")
        with log.open("w",encoding="utf-8") as stream:
            proc=subprocess.run([sys.executable,"-B","-u",*map(str,argv)],cwd=cwd,env=dict(env,PYTHONPATH=str(code_tree)),
                                stdout=stream,stderr=subprocess.STDOUT)
        logtext=log.read_text("utf-8",errors="replace")
        if proc.returncode:raise RuntimeError(tag+"\n"+logtext[-3000:])
        return logtext
    for seed in (42,73):
        for cohort in ("random","ranked"):
            for objective in ("ce","kd"):
                key=f"{cohort}-{objective}-s{seed}"
                entry=matrix["runs"].setdefault(key,{})
                out=work/"weights"/key
                out.mkdir(exist_ok=True)
                weight=out/"trial_768.pth"
                if "weight_sha256" in entry:
                    assert sha(weight)==entry["weight_sha256"]
                    continue
                argv=[Path(__file__),"train",tree,seed,"--device","cuda","--epochs",1,"--dtype","bfloat16",
                      "--from_student_weight","full_sft","--from_teacher_weight","full_sft","--student_use_moe",0,
                      "--teacher_use_moe",1,"--batch_size",5,"--accumulation_steps",1,"--max_seq_len",192,"--learning_rate","0.00002",
                      "--temperature",1.5,"--alpha",1 if objective=="ce" else .5,"--num_workers",0,"--log_interval",8,
                      "--save_interval",1000,"--from_resume",0,"--save_weight","trial","--save_dir",out,"--data_path",paths[cohort]]
                log=run(key,argv,common/"trainer",tree)
                assert "(40/40), loss:" in log
                entry.update(weight_sha256=sha(weight),updates=40,logged_losses=[float(x) for x in re.findall(r"\), loss: ([0-9.]+)",log)])
                save(dest,matrix)
                print("trained",key,entry["weight_sha256"][:12],flush=True)
    sets={"dev":inputs/"dev-cases.jsonl","test":inputs/"test-cases.jsonl","previous":root/"validation-inputs/scope-transfer.jsonl"}
    assert sha(sets["previous"])=="450c24e001a8d858af0e1d57b2180d178ed452d55773d9cb95251d4c9ca19c6f"
    def evaluate(tag,entry,dataset,out,name,moe):
        report=work/"reports"/(tag+"-"+dataset+".json")
        if dataset in entry:
            assert sha(report)==entry[dataset]["report_sha256"]
            return
        run(tag+"-"+dataset,["eval_llm.py","--load_from",evaluator/"model","--save_dir",out,"--weight",name,
            "--use_moe",moe,"--device","cuda","--retrieval_prompt","chat","--retrieval_eval",sets[dataset],report,
            "--retrieval_k",2,"--max_new_tokens",48],evaluator,evaluator)
        r=read(report)
        assert r["settings"]["cases_sha256"]==sha(sets[dataset])
        entry[dataset]=dict(observations(r),report_sha256=sha(report))
        save(dest,matrix)
        print("scored",tag,dataset,entry[dataset]["primary"],"/",entry[dataset]["complete"],flush=True)
    for tag,moe in (("teacher",1),("student",0)):
        entry=matrix["official"].setdefault(tag,{})
        for dataset in ("dev","test"):
            evaluate(tag,entry,dataset,root/"weights","full_sft",moe)
    for dataset in ("test","previous"):
        for key,entry in matrix["runs"].items():
            evaluate(key,entry,dataset,work/"weights"/key,"trial",0)


if __name__=="__main__":
    if sys.argv[1]=="train":
        train_entry(Path(sys.argv[2]).resolve(),int(sys.argv[3]),sys.argv[4:])
    else:
        main(Path(sys.argv[1]))
