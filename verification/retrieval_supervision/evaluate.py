"""Generate the registered answers with the native CLI and reuse byte-checked document controls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"retrieval_answer_sources"))
from real_train import EVALUATOR, archive_tree, read, save, sha
from real_eval import FLAGS, ORDERS


def main(root, study):
    tree=archive_tree(root,"bound",EVALUATOR)
    training=read(study/"training.json")
    assert len(training["runs"])==14
    plan=read(HERE/"protocol.json")
    prior=root/"results/retrieval-context-budget"
    previous=read(prior/"training.json")["runs"]
    old_eval=read(prior/"evaluation.json")["models"]
    combined=study/"combined.jsonl";fresh=HERE/"fresh.jsonl"
    cases=[json.loads(line) for line in combined.read_bytes().splitlines()]
    new=[case for case in cases if case["id"].startswith("fresh/")]
    old=[case for case in cases if case["id"].startswith("query/")]
    assert len(new)==48 and len(old)==96 and [json.loads(s) for s in fresh.read_bytes().splitlines()]==new
    assert old==[q for q in map(json.loads,(prior/"inputs/combined.jsonl").read_bytes().splitlines()) if q["id"].startswith("query/")]
    sig={"trainer_receipt":sha(study/"training.json"),"combined":sha(combined),"fresh":sha(fresh),"evaluator":EVALUATOR,"script":sha(Path(__file__))}
    ledger=study/"evaluation.json"
    out=read(ledger) if ledger.is_file() else {"signature":sig,"models":{}}
    assert out["signature"]==sig
    raw_dir=study/"raw";raw_dir.mkdir(exist_ok=True)
    logs=study/"reports";logs.mkdir(exist_ok=True)
    for seed in plan["seeds"]:
        for arm in plan["arms"]:
            for method in plan["methods"]:
                tag=f"{method}-{arm}-{seed}"
                alias=f"query-{arm}-{seed}"
                if method=="document":
                    folder=prior/"query/weights"/alias
                    digest=previous[alias]["weight"]
                else:
                    folder=study/method/"weights"/tag
                    digest=training["runs"][tag]["weight"]
                assert sha(folder/"trial_768.pth")==digest
                rawfile=raw_dir/(tag+".json")
                if tag in out["models"]:
                    assert out["models"][tag]["weight"]==digest and sha(rawfile)==out["models"][tag]["raw_sha256"]
                    continue
                raw={}
                if method=="document":
                    oldraw=prior/"raw"/(alias+".json")
                    assert sha(oldraw)==old_eval[alias]["raw_sha256"] and digest==old_eval[alias]["weight"]
                    original=read(oldraw);raw={case["id"]:original[case["id"]] for case in old}
                test=fresh if method=="document" else combined
                reportfile=logs/(tag+".json")
                args=[sys.executable,"-X","utf8","-B",str(tree/"eval_llm.py"),"--load_from",str(tree/"model"),
                      "--save_dir",str(folder),"--weight","trial","--device","cuda","--retrieval_k","3","--max_new_tokens","48",
                      "--retrieval_prompt","chat","--retrieval_citations","local","--retrieval_eval",str(test),str(reportfile)]
                start=time.monotonic()
                with reportfile.with_suffix(".log").open("w",encoding="utf8") as log:
                    subprocess.run(args,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),HF_HUB_OFFLINE="1"),stdout=log,stderr=subprocess.STDOUT,check=True)
                report=read(reportfile)
                assert report["settings"]["cases_sha256"]==sha(test)
                for case,row in zip(new if method=="document" else cases,report["cases"],strict=True):
                    assert all(row[k]==v for k,v in case.items()),case["id"]
                    raw[case["id"]]={}
                    for order in ORDERS:
                        val=row["runs"][order]
                        assert val["input_tokens"]+48<=340 and val["output_tokens"]<=48
                        raw[case["id"]][order]={"raw":val["raw"],"finish":val["finish"],"input_tokens":val["input_tokens"],"output_tokens":val["output_tokens"],
                                              "prompt_sha256":hashlib.sha256(val["prompt"].encode()).hexdigest(),"displayed":val["source_ids"],
                                              "native":{f:val[f] for f in FLAGS if f in val}}
                assert len(raw)==144
                save(rawfile,raw)
                out["models"][tag]={"weight":digest,"seconds":round(time.monotonic()-start,2),"raw_sha256":sha(rawfile),"report_sha256":sha(reportfile),
                                    "new_calls":report["summary"]["generation"]["calls"],"reused_rows":96 if method=="document" else 0,
                                    "new_native_counts":report["summary"]["citations"],"new_native_pairs":report["summary"]["sufficiency_pairs"]}
                save(ledger,out)
                print("evaluated",tag,out["models"][tag]["seconds"],flush=True)
    assert len(out["models"])==18


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
