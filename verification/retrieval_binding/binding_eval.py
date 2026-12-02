"""Score every preregistered checkpoint using the submitted retrieval CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from binding_train import read, save, digest

EVALUATOR = "e47b6fc70320851815a41d453657a3e7a4e5b562"


def main(root, tree, study):
    plan=read(study/"inputs/plan.json")
    source=study/"inputs/held.jsonl"
    assert digest(source)==plan["inputs"]["held.jsonl"]
    train=read(study/"training.json")
    assert len(train["runs"])==18 and len(train["references"])==6
    relevant=["scripts/eval_retrieval.py","eval_llm.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"]
    if (tree/".git").exists():
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],text=True).strip()==EVALUATOR
        subprocess.run(["git","-C",str(tree),"diff","--quiet","HEAD","--",*relevant],check=True)
    else:
        with zipfile.ZipFile(root/"sources"/("binding-"+EVALUATOR[:8]+".zip")) as z:
            assert z.comment.decode()==EVALUATOR
            for n in relevant:
                assert (tree/n).read_bytes().replace(b"\r\n",b"\n")==z.read(n).replace(b"\r\n",b"\n")
    out=study/"reports";out.mkdir(exist_ok=True)
    dest=study/"evaluation.json"
    sig={"training_sha256":digest(study/"training.json"),"cases_sha256":digest(source),"evaluator":EVALUATOR,
         "script_sha256":digest(Path(__file__)),"top_k":2,"prompt":"chat","max_new_tokens":48}
    progress=read(dest) if dest.exists() else {"signature":sig,"checkpoints":{}}
    assert progress["signature"]==sig
    todo=[("teacher",root/"weights","full_sft",1,plan["official_weights"]["full_sft_768_moe.pth"]),
          ("student",root/"weights","full_sft",0,plan["official_weights"]["full_sft_768.pth"])]
    for seed in plan["training"]["seeds"]:
        for arm in plan["training"]["arms"]:
            tag=f"{arm}-{seed}";todo.append((tag,study/"weights"/tag,"trial",0,train["runs"][tag]["weight"]))
    for tag,folder,weight,moe,expected in todo:
        assert digest(folder/(weight+"_768"+("_moe" if moe else "")+".pth"))==expected
        report=out/(tag+".json")
        if tag in progress["checkpoints"]:
            assert digest(report)==progress["checkpoints"][tag]["report_sha256"]
            continue
        log=study/"logs"/(tag+"-evaluation.log")
        argv=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(tree/"model"),"--save_dir",str(folder),
              "--weight",weight,"--device","cuda","--use_moe",str(moe),"--retrieval_eval",str(source),str(report),
              "--retrieval_prompt","chat","--retrieval_k","2","--max_new_tokens","48"]
        with log.open("w",encoding="utf8") as stream:
            proc=subprocess.run(argv,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),
                                stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode: raise RuntimeError(tag+"\n"+log.read_text("utf8",errors="replace")[-2500:])
        data=read(report); s=data["summary"]
        assert data["settings"]["cases_sha256"]==digest(source) and len(data["cases"])==96
        assert s["retrieval"]["complete_cases"]==80 and s["missing_in_top_k"]["cases"]==16
        q=s["changed_queries"]["paired_orders"];f=s["paired_orders"]
        assert q["eligible_pairs"]==q["scored_pairs"]==f["eligible_pairs"]==f["scored_pairs"]==40
        progress["checkpoints"][tag]={"weight_sha256":expected,"report_sha256":digest(report),"summary":s}
        save(dest,progress)
        print(tag,"query/fact",q["generated_exact"],f["generated_exact"],"out of 40; preferred",q["preferred"],f["preferred"],
              "missing abstained",s["missing_in_top_k"]["ranked_abstained"],flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
