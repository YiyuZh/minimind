"""Use the updated public CLI to repeat the teacher and compare the pretraining checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as s:
        return hashlib.file_digest(s,"sha256").hexdigest()


def main(root,head):
    root=root.resolve()
    work=root/"results/teacher-selection"
    tree=root/"trees"/("retrieval-orders-"+head[:8])
    tests=work/"inputs/test-cases.jsonl"
    weight_dir=root/"weights"
    manifest=read(root/"results/retrieval-checkpoints/native-trial.json")["official_weight_sha256"]
    if (tree/".git").exists():
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],text=True).strip()==head
        subprocess.run(["git","-C",str(tree),"diff","--quiet","HEAD","--","model","scripts","eval_llm.py"],check=True)
    else:
        with zipfile.ZipFile(root/"sources/retrieval-control.zip") as archive:
            assert archive.comment.decode()==head
            for entry in archive.infolist():
                if not entry.is_dir():
                    path=(tree/entry.filename).resolve()
                    assert path.is_relative_to(tree) and path.read_bytes()==archive.read(entry)
    assert sha(tests)==read(work/"inputs/plan.json")["files"]["test-cases"]
    recorded=read(work/"matrix.json")
    assert len(recorded["runs"])==8 and all(v["updates"]==40 for v in recorded["runs"].values())
    result={"evaluation_head":head,"test_sha256":sha(tests),"reports":{}}
    for tag,weight,moe,style in (("teacher-repeat","full_sft",1,"chat"),("pretrain-plain","pretrain",0,"plain"),("pretrain-chat","pretrain",0,"chat")):
        weight_name=weight+"_768"+("_moe" if moe else "")+".pth"
        assert sha(weight_dir/weight_name)==manifest[weight_name]
        path=work/"reports"/(tag+"-test.json")
        log=work/"logs"/(tag+"-newhead-test.log")
        with log.open("w",encoding="utf-8") as f:
            argv=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(tree/"model"),"--save_dir",str(weight_dir),
                  "--weight",weight,"--device","cuda","--use_moe",str(moe),"--retrieval_eval",str(tests),str(path),
                  "--retrieval_prompt",style,"--retrieval_k","2","--max_new_tokens","48"]
            p=subprocess.run(argv,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),
                             stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(log.read_text("utf-8",errors="replace")[-1200:])
        data=read(path)
        assert data["settings"]["cases_sha256"]==result["test_sha256"]
        result["reports"][tag]={"report_sha256":sha(path),"weight_sha256":manifest[weight_name],"summary":data["summary"]}
        if tag=="teacher-repeat":
            baseline=read(work/"reports/teacher-test.json")
            assert all(data["summary"][k]==v for k,v in baseline["summary"].items())
            assert data["cases"]==baseline["cases"]
            assert [{k:v for k,v in item.items() if k!="log_odds_shift"} for item in data["candidate_scores"]]==baseline["candidate_scores"]
            result["teacher_replay"]={"cases":len(data["cases"]),"conditions":len(data["cases"])*3,
                       "all_prompts_outputs_and_existing_scores_equal":True}
        print(tag,data["summary"]["paired_orders"],flush=True)
    (work/"extras.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
