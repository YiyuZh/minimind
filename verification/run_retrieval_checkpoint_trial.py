"""Run matched native distillation updates and replay each checkpoint through eval_llm.py."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main(root):
    tree=root/"trees"/"retrieval-evaluation"
    inputs=root/"validation-inputs"
    results=root/"results"/"retrieval-checkpoints"
    results.mkdir(exist_ok=True)
    official=root/"weights"
    models=tree/"out"
    models.mkdir(exist_ok=True)
    trained=root/"weights"/"retrieval-checkpoints"
    trained.mkdir(exist_ok=True)
    manifest=json.loads((inputs/"checkpoint-trial-manifest.json").read_text(encoding="utf-8"))
    for name,expected in manifest["files"].items():
        assert sha(inputs/name)==expected, name
    wanted={"full_sft_768.pth":"5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
            "full_sft_768_moe.pth":"a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1",
            "pretrain_768.pth":"0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"}
    for name,expected in wanted.items():
        assert sha(official/name)==expected
        if name.startswith("full_sft") and not (models/name).exists():
            os.link(official/name,models/name)
        if name.startswith("full_sft"):
            assert (models/name).samefile(official/name)
    env=dict(os.environ, PYTHONPATH=str(tree), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    sys.path.insert(0,str(tree))
    from dataset.lm_dataset import SFTDataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    random.seed(42)
    data=SFTDataset(str(inputs/"retrieval-train-order-17.jsonl"),tok,max_length=manifest["max_seq_len"])
    lengths=[int(labels[1:].ne(-100).sum()) for ids,labels in data]
    assert len(lengths)==160 and min(lengths)>0
    proof={"manifest":manifest, "supervised_positions":{"min":min(lengths),"max":max(lengths),"rows":len(lengths)},
           "official_weight_sha256":wanted,"training":{},"evaluations":{}}
    summary_path=results/"native-trial.json"

    def write_proof():
        summary_path.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding="utf-8")

    def run(label, cmd, cwd):
        log=results/(label+".log")
        with log.open("w",encoding="utf-8") as out:
            code=subprocess.run([sys.executable,"-u",*cmd],cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
        text=log.read_text(encoding="utf-8",errors="replace")
        if code:
            raise RuntimeError(f"{label}: exit {code}\n{text[-2200:]}")
        return text

    def evaluate(label,folder,weight,moe=False):
        report=results/(label+".json")
        cmd=["eval_llm.py","--weight",weight,"--save_dir",str(folder),"--use_moe",str(int(moe)),"--device","cuda",
             "--retrieval_eval",str(inputs/"retrieval-holdout.jsonl"),str(report),"--retrieval_k","2","--max_new_tokens","48"]
        run(label,cmd,tree)
        actual=json.loads(report.read_text(encoding="utf-8"))
        assert len(actual["cases"])==30 and actual["settings"]["cases_sha256"]==manifest["files"]["retrieval-holdout.jsonl"]
        proof["evaluations"][label]=actual["summary"]
        write_proof()
        print(label,actual["summary"]["order"],actual["summary"]["changed_answers"],flush=True)

    write_proof()
    for key,weight,moe in (("official-sft","full_sft",False),("official-pretrain","pretrain",False),("official-teacher","full_sft",True)):
        evaluate(key,official,weight,moe)
    for seed in (17,42):
        for method,alpha in (("ce",1.0),("kd",0.5)):
            label=f"retrieval_{method}_{seed}"
            cmd=["train_distillation.py","--from_student_weight","full_sft","--from_teacher_weight","full_sft",
                 "--student_use_moe","0","--teacher_use_moe","1","--device","cuda","--dtype","bfloat16",
                 "--epochs","1","--batch_size","5","--accumulation_steps","1","--max_seq_len","160",
                 "--learning_rate","0.00002","--alpha",str(alpha),"--temperature","1.5","--num_workers","0",
                 "--from_resume","0","--log_interval","32","--save_interval","1000","--save_weight","retrieval_trial",
                 "--save_dir",str(trained),"--data_path",str(inputs/f"retrieval-train-order-{seed}.jsonl")]
            text=run(label+"-train",cmd,tree/"trainer")
            match=re.search(r"\(32/32\), loss: ([0-9.]+), ce: ([0-9.]+), aux_loss: ([0-9.]+), distill: ([0-9.]+)",text)
            if not match:
                raise RuntimeError("unexpected final training log: "+text[-600:])
            target=trained/(label+"_768.pth")
            (trained/"retrieval_trial_768.pth").replace(target)
            proof["training"][label]={"order_seed":seed, "alpha":alpha, "updates":32,"weight_sha256":sha(target),
                                      "last_logged_loss":dict(zip(("loss","ce","aux","distill"),map(float,match.groups())))}
            write_proof()
            evaluate(label,trained,label)
    # The native trainer writes additional copies for resume. Only remove the two files this experiment owns.
    for name in ("retrieval_trial_768.pth","retrieval_trial_768_resume.pth"):
        path=tree/"checkpoints"/name
        if path.parent.resolve()==(tree/"checkpoints").resolve() and path.is_file() and not path.is_symlink():
            path.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]))
