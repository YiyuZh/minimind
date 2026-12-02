"""Replay the final repeated-answer report from every saved case and one live checkpoint."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from binding_train import read, save, digest

ORIGINAL="e47b6fc70320851815a41d453657a3e7a4e5b562"
FINAL="b3ed411cb8b39adbc358a09874fd038c4d425074"


def main(root, first, final, study):
    for path,sha in ((first,ORIGINAL),(final,FINAL)):
        relative="scripts/eval_retrieval.py"
        if (path/".git").exists():
            assert subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()==sha
            subprocess.run(["git","-C",str(path),"diff","--quiet","HEAD","--",relative,"eval_llm.py","model"],check=True)
        else:
            with zipfile.ZipFile(root/"sources"/("binding-"+sha[:8]+".zip")) as z:
                assert z.comment.decode()==sha
                for n in (relative,"eval_llm.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"):
                    assert (path/n).read_bytes().replace(b"\r\n",b"\n")==z.read(n).replace(b"\r\n",b"\n")
    def functions(tree):
        return {n.name:ast.dump(n) for n in ast.parse((tree/"scripts/eval_retrieval.py").read_text("utf8")).body if isinstance(n,ast.FunctionDef)}
    old,new=functions(first),functions(final)
    assert set(old)==set(new) and {k for k in old if old[k]!=new[k]}=={"_score_pairs","score_changed_answers"}
    sys.path.insert(0,str(final))
    from scripts.eval_retrieval import score_changed_answers
    outputs=read(study/"public/outcomes.json")["checkpoints"]
    checks={}
    chosen="native-73"; expected=None
    for tag,row in outputs.items():
        raw=read(study/"reports"/(tag+".json"))
        data={"cases":raw["cases"],"summary":copy.deepcopy(raw["summary"])}
        existing={}
        for p in raw["candidate_scores"]+raw["query_candidate_scores"]:
            for mode in ("ranked","reversed"):
                for j,world in enumerate(p[mode]):
                    rid=p["case_ids"][j]
                    case=next(c for c in raw["cases"] if c["id"]==rid)
                    prompt=case["runs"][mode]["prompt"]
                    key=(prompt,*p["candidates"])
                    reverse=(prompt,*reversed(p["candidates"]))
                    if key in existing:assert existing[key]==world
                    existing[key]=world
                    existing[reverse]=dict(world,scores=world["scores"][::-1])
        score_changed_answers(data,lambda prompt,choices:existing[prompt,*choices])
        assert data["candidate_scores"]==raw["candidate_scores"] and data["query_candidate_scores"]==raw["query_candidate_scores"]
        measured=data["summary"]["changed_queries"].pop("repeated_answers")
        x=row["axes"]["query"]
        assert measured==dict(completed_pairs=x["completed_pairs"],same_nonabstaining_answer=x["same_completed_nonabstention_in_both_orders"],
                              always_abstained=x["always_abstained"])
        assert data["summary"]==raw["summary"]
        data["summary"]["changed_queries"]["repeated_answers"]=measured
        checks[tag]=measured
        if tag==chosen:expected=data
    assert len(checks)==20
    dest=study/"reports"/"final-native-73.json"
    args=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(final/"model"),"--save_dir",str(study/"weights"/chosen),"--weight","trial",
          "--device","cuda","--use_moe","0","--retrieval_eval",str(study/"inputs/held.jsonl"),str(dest),"--retrieval_prompt","chat",
          "--retrieval_k","2","--max_new_tokens","48"]
    with (study/"logs"/"final-native-73.log").open("w",encoding="utf8") as log:
        p=subprocess.run(args,cwd=final,env=dict(os.environ,PYTHONPATH=str(final),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError((study/"logs/final-native-73.log").read_text("utf8",errors="replace")[-1900:])
    live=read(dest)
    assert all(live[k]==expected[k] for k in ("cases","summary","candidate_scores","query_candidate_scores"))
    save(study/"final-replay.json",{"generation_and_scoring_head":ORIGINAL,"final_head":FINAL,"direct_gpu_replay":chosen,
         "direct_cases":len(live["cases"]),"direct_generation_calls":live["summary"]["generation"]["calls"],"all_outputs_and_scores_identical":True,
         "script_sha256":digest(Path(__file__)),"new_metric_from_all_reports":checks,"models_reaggregated":len(checks)})
    print("final CLI matched all cases and scores for",chosen,"and all per-checkpoint completed-answer counts",flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:5]))
