"""Run unmodified eval_llm.py once per checkpoint on all held and full-paragraph questions."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from real_train import archive_tree, EVALUATOR, WEIGHTS, read, save, sha

ORDERS = ("ranked","reversed","without_support")
FLAGS = ("exact_answer","abstained","citation_status","cited_source_ids","unknown_source_ids","citations_exact",
         "answer_and_sources_exact","empty_source_abstention","answer_supported_by_passages","cited_labels")


def collect(path, cases, model, input_file):
    data = read(path)
    cfg = data["settings"]
    assert cfg["retrieval_k"] == 3 and cfg["max_new_tokens"] == 48 and cfg["prompt_format"] == "chat"
    assert cfg["retrieval_citation_labels"] == "local" and cfg["retrieval_citations"]
    assert cfg["cases_sha256"] == sha(input_file) and cfg["weight"] == model
    assert len(data["cases"]) == len(cases) == 120
    compact = {}
    common = {}
    for case,row in zip(cases,data["cases"],strict=True):
        assert all(row[k] == v for k,v in case.items())
        name = case["id"]
        compact[name] = {}
        common[name] = {"labels":row["citation_labels"],"answers":row["answers"]}
        assert list(row["citation_labels"].values()) == [d["id"] for d in case["passages"]]
        for order in ORDERS:
            run = row["runs"][order]
            assert run["finish"] in ("length","eos","stop") and run["output_tokens"] <= 48
            compact[name][order] = {
                "raw":run["raw"],"finish":run["finish"],"input_tokens":run["input_tokens"],
                "output_tokens":run["output_tokens"],"prompt_sha256":hashlib.sha256(run["prompt"].encode()).hexdigest(),
                "displayed":run["source_ids"],"native":{k:run[k] for k in FLAGS if k in run}}
    return compact,common,{"sufficiency":data["summary"]["sufficiency_pairs"],"citations":data["summary"]["citations"],
                           "generation":data["summary"]["generation"]}


def main(root,study):
    tree = archive_tree(root,"bound",EVALUATOR)
    plan = read(study/"inputs/plan.json")
    training = read(study/"training.json")
    assert len(training["runs"]) == 10 and training["signature"]["evaluator"] == EVALUATOR
    held,full = (study/"inputs"/n for n in ("held.jsonl","full.jsonl"))
    assert all(sha(p)==plan["files"][p.name] for p in (held,full))
    combined = study/"inputs/combined.jsonl"
    combined.write_bytes(held.read_bytes()+full.read_bytes())
    cases = [json.loads(row) for row in combined.read_bytes().splitlines()]
    assert len({c["id"] for c in cases}) == 120
    old = root/"results/retrieval-sufficiency"
    previous = read(old/"training.json")
    prior_key = "kd_balanced-73"
    prior_info = previous.get("fits",previous.get("runs",{}))[prior_key]
    todo = [("released-dense",False,"full_sft",root/"weights",WEIGHTS["full_sft_768.pth"]),
            ("released-moe",True,"full_sft",root/"weights",WEIGHTS["full_sft_768_moe.pth"]),
            ("synthetic-student",False,"trial",old/"weights"/prior_key,prior_info["weight"])]
    for tag,info in training["runs"].items():
        todo.append((tag,info["moe"],"trial",study/"weights"/tag,info["weight"]))
    for folder in ("reports","raw"):
        (study/folder).mkdir(exist_ok=True)
    output = study/"evaluation.json"
    sig = dict(evaluator=EVALUATOR,combined_sha256=sha(combined),training_sha256=sha(study/"training.json"),
               script_sha256=sha(Path(__file__)),plan_sha256=sha(study/"inputs/plan.json"))
    ledger = read(output) if output.exists() else dict(signature=sig,models={})
    assert ledger["signature"] == sig
    for tag,moe,weight,folder,expected in todo:
        raw = study/"raw"/(tag+".json")
        report = study/"reports"/(tag+".json")
        assert sha(folder/(weight+("_768_moe.pth" if moe else "_768.pth"))) == expected
        if tag in ledger["models"]:
            prior = ledger["models"][tag]
            assert sha(raw) == prior["raw_sha256"] and sha(report) == prior["report_sha256"]
            continue
        args = [sys.executable,"-X","utf8","-B",str(tree/"eval_llm.py"),"--load_from",str(tree/"model"),"--save_dir",str(folder),
                "--weight",weight,"--use_moe",str(int(moe)),"--device","cuda","--max_new_tokens","48",
                "--retrieval_k","3","--retrieval_prompt","chat","--retrieval_citations","local",
                "--retrieval_eval",str(combined),str(report)]
        start = time.monotonic()
        with report.with_suffix(".log").open("w",encoding="utf8") as log:
            subprocess.run(args,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",
                           MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false"),stdout=log,stderr=subprocess.STDOUT,check=True)
        compact,meta,summary = collect(report,cases,weight,combined)
        save(raw,compact)
        mfile = study/"source-labels.json"
        if mfile.exists():
            assert read(mfile) == meta
        else:
            save(mfile,meta)
        ledger["models"][tag] = dict(weight_sha256=expected,report_sha256=sha(report),raw_sha256=sha(raw),
              seconds=round(time.monotonic()-start,2),source_labels_sha256=sha(mfile),summary=summary)
        save(output,ledger)
        print("native CLI",tag,"finished",ledger["models"][tag]["seconds"],flush=True)
    assert len(ledger["models"]) == 13
    print("ALL THIRTEEN NATIVE CLI RUNS COMPLETE",flush=True)


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
