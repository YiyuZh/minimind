"""Fit matched 340-token CE and released-teacher KD students, then replay both views through the native CLI."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PREVIOUS = Path(__file__).resolve().parent.parent / "retrieval_answer_sources"
sys.path.insert(0, str(PREVIOUS))
from real_train import EVALUATOR, TRAINER, WEIGHTS, archive_tree, fit, prepare, read, save, sha
from real_eval import FLAGS, ORDERS


def load_suite(root, study):
    plan = read(Path(__file__).with_name("protocol.json"))
    manifest = read(study / "inputs/manifest.json")
    assert all(sha(study / "inputs" / key) == value for key, value in manifest["files"].items())
    assert all(sha(root / "weights" / name) == fingerprint for name, fingerprint in WEIGHTS.items())
    return plan, manifest


def train(root, study, plan):
    tree = archive_tree(root, "projection", TRAINER)
    evaluator = archive_tree(root, "bound", EVALUATOR)
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    import transformers
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    signature = {"manifest":sha(study / "inputs/manifest.json"), "protocol":sha(Path(__file__).with_name("protocol.json")),
                 "trainer":TRAINER, "evaluator":EVALUATOR, "native_fit_script":sha(PREVIOUS/"real_train.py"),
                 "runner":sha(Path(__file__)), "torch": str(torch.__version__), "transformers":transformers.__version__,
                 "gpu":torch.cuda.get_device_name(0)}
    receipt = study / "training.json"
    fits = read(receipt) if receipt.exists() else {"signature":signature, "runs":{}, "layouts":{}}
    assert fits["signature"] == signature
    for method in plan["methods"]:
        dest = study / method
        inputs = dest / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        src = study / "inputs" / method / "train.jsonl"
        (inputs / "train.jsonl").write_bytes(src.read_bytes())
        (dest / "traces").mkdir(exist_ok=True)
        cfg = {"fit":plan["fit"],"files":{"train.jsonl":sha(src)}}
        x, y = prepare(dest,tree,evaluator,cfg)
        pad = 340-x.shape[-1]
        assert pad >= 0
        tok_pad = 0
        if pad:
            from transformers import AutoTokenizer
            tok_pad = AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True).pad_token_id
        x = torch.nn.functional.pad(x,(0,pad),value=tok_pad)
        y = torch.nn.functional.pad(y,(0,pad),value=-100)
        active = hashlib.sha256()
        for variant in y:
            for row in variant:
                tokens = row[row.ne(-100)].numpy().tobytes()
                active.update(len(tokens).to_bytes(4,"little")+tokens)
        fits["layouts"][method] = {**read(dest/"layout.json"),"fit_width":x.shape[-1],"active_sequence_sha256":active.hexdigest()}
        assert len({v["active_sequence_sha256"] for v in fits["layouts"].values()}) == 1
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                tag = f"{method}-{arm}-{seed}"
                if tag in fits["runs"]:
                    assert sha(dest/"weights"/tag/"trial_768.pth") == fits["runs"][tag]["weight"]
                    continue
                info = fit(tag,arm,seed,False,cfg,dest,tree,root,x,y,None)
                fits["runs"][tag]=info
                controls=[(name,v) for name,v in fits["runs"].items() if v["seed"]==seed]
                assert len({(v["effective_labels"],v["batch_order_sha256"]) for _,v in controls}) == 1
                assert len({(v["input_sha256"],v["label_sha256"]) for name,v in controls if name.startswith(method+"-")}) == 1
                assert (info["teacher_sha256"]==WEIGHTS["full_sft_768_moe.pth"]) if arm.startswith("kd") else info["teacher_sha256"] is None
                save(receipt,fits)
                print("trained", tag, "seconds",info["seconds"],flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    assert len(fits["runs"])==12


def evaluate(root, study, plan):
    tree=archive_tree(root,"bound",EVALUATOR)
    fits=read(study/"training.json")
    baseline=root/"results/retrieval-answer-sources"
    prior=read(baseline/"training.json")["runs"]
    models={"released-dense":(root/"weights","full_sft",False,WEIGHTS["full_sft_768.pth"]),
            "released-moe":(root/"weights","full_sft",True,WEIGHTS["full_sft_768_moe.pth"])}
    for name in plan["previous_students"]:
        models["previous-"+name]=(baseline/"weights"/name,"trial",False,prior[name]["weight"])
    for tag,info in fits["runs"].items():
        method=tag.split("-",1)[0]
        models[tag]=(study/method/"weights"/tag,"trial",False,info["weight"])
    src=study/"inputs/combined.jsonl"
    rows=[json.loads(s) for s in src.read_bytes().splitlines()]
    signature={"cases":sha(src),"training":sha(study/"training.json"),"evaluator":EVALUATOR,"runner":sha(Path(__file__))}
    record=study/"evaluation.json"
    table=read(record) if record.exists() else {"signature":signature,"models":{}}
    assert signature==table["signature"]
    (study/"raw").mkdir(exist_ok=True)
    (study/"reports").mkdir(exist_ok=True)
    for tag,(folder,name,moe,digest) in models.items():
        assert sha(folder/(name+("_768_moe.pth" if moe else "_768.pth")))==digest
        raw=study/"raw"/(tag+".json")
        report=study/"reports"/(tag+".json")
        if tag in table["models"]:
            assert sha(raw)==table["models"][tag]["raw_sha256"] and sha(report)==table["models"][tag]["report_sha256"]
            continue
        args=[sys.executable,"-X","utf8","-B",str(tree/"eval_llm.py"),"--load_from",str(tree/"model"),"--save_dir",str(folder),
              "--weight",name,"--use_moe",str(int(moe)),"--device","cuda","--max_new_tokens","48","--retrieval_k","3",
              "--retrieval_prompt","chat","--retrieval_citations","local","--retrieval_eval",str(src),str(report)]
        started=time.monotonic()
        with report.with_suffix(".log").open("w",encoding="utf8") as log:
            subprocess.run(args,cwd=tree,check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,PYTHONPATH=str(tree),HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false"))
        data=read(report); compact={}
        assert data["settings"]["cases_sha256"]==sha(src)
        for case,result in zip(rows,data["cases"],strict=True):
            assert all(result[k]==v for k,v in case.items())
            compact[case["id"]]={}
            for order in ORDERS:
                run=result["runs"][order]
                assert run["input_tokens"]+48<=340 and run["output_tokens"]<=48
                compact[case["id"]][order]={"raw":run["raw"],"finish":run["finish"],"input_tokens":run["input_tokens"],
                    "output_tokens":run["output_tokens"],"prompt_sha256":hashlib.sha256(run["prompt"].encode()).hexdigest(),
                    "displayed":run["source_ids"],"native":{f:run[f] for f in FLAGS if f in run}}
        save(raw,compact)
        table["models"][tag]={"weight":digest,"seconds":round(time.monotonic()-started,2),"raw_sha256":sha(raw),
                 "report_sha256":sha(report),"generation":data["summary"]["generation"],"sufficiency":data["summary"]["sufficiency_pairs"],
                 "citations":data["summary"]["citations"]}
        save(record,table)
        print("evaluated",tag,table["models"][tag]["seconds"],flush=True)
    assert len(table["models"])==17


if __name__=="__main__":
    root,study=(Path(x).resolve() for x in sys.argv[1:3])
    plan,_=load_suite(root,study)
    if sys.argv[3]=="train":train(root,study,plan)
    elif sys.argv[3]=="eval":evaluate(root,study,plan)
    else:raise ValueError("expected train or eval")
