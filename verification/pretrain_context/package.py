"""Verify all published aggregates against the complete document measurements and saved checkpoints."""
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile
from importlib.metadata import version

from cross_plan import dump
from cross_train import file_sha
from cross_eval import summarize


def pack(root, tree):
    study=root/"results/pretrain-context-study"
    conf=study/"confirmation"
    stage=study/"publication"
    stage.mkdir(exist_ok=True)
    counts={}
    for prefix,folder in (("",study),("confirmation-",conf)):
        outcomes=json.loads((folder/"outcomes.json").read_bytes())
        matrix=json.loads((folder/"matrix.json").read_bytes())
        plan=json.loads((folder/"inputs/plan.json").read_bytes())
        assert file_sha(folder/"inputs/plan.json")==outcomes["plan_sha256"]
        assert file_sha(folder/"matrix.json")==outcomes["matrix_sha256"]
        raw=folder/"observations.jsonl"
        assert file_sha(raw)==outcomes["observations_sha256"]
        actual={}
        for line in raw.read_text("utf8").splitlines():
            row=json.loads(line)
            assert set(row)=={"model","sha256","length","band","tokens","nll_sum","end_nll","end_top1","prefixes"}
            actual.setdefault(row["model"],[]).append(row)
        assert set(actual)==set(outcomes["models"]) and len(actual)==16
        for model,rows in actual.items():
            assert [r["sha256"] for r in rows]==[r["sha256"] for r in plan["held"]]
            assert summarize(rows,plan["prefix_lengths"],plan["horizon"])==outcomes["models"][model]
        for name,entry in matrix["trials"].items():
            if not prefix:
                path=study/"trials"/name/"step_768.pth"
            else:
                path=conf/"fit/arms"/entry["variant"]/"trials"/("mixed-"+str(entry["seed"]))/"step_768.pth"
            assert file_sha(path)==entry["sha256"]
        compressed=stage/(prefix+"observations.jsonl.gz")
        with raw.open("rb") as src, compressed.open("wb") as dst, gzip.GzipFile(filename="",mode="wb",fileobj=dst,mtime=0) as z:
            shutil.copyfileobj(src,z)
        with gzip.open(compressed,"rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==outcomes["observations_sha256"]
        for name in ("outcomes.json","matrix.json"):
            shutil.copyfile(folder/name,stage/(prefix+name))
        counts[prefix or "discovery"]={"checkpoints_verified":len(matrix["trials"]),
            "held_rows_reaggregated":sum(map(len,actual.values())),"raw_sha256":file_sha(raw),"compressed_sha256":file_sha(compressed)}
    for name in ("cuda-cli.json","windows-cli.json","greedy-trace.json"):
        shutil.copyfile(study/name,stage/name)
    log=(study/"targeted.log").read_text("utf8",errors="replace")
    assert "Ran 8 tests" in log and log.strip().endswith("OK")
    script_hashes={n:file_sha(root/"validation-inputs"/n) for n in
                   ("cross_plan.py","cross_train.py","cross_eval.py","cross_cli.py","end_plan.py","end_train.py","end_eval.py","trace_stops.py","package.py")}
    a=json.loads((stage/"matrix.json").read_bytes())
    b=json.loads((stage/"confirmation-matrix.json").read_bytes())
    c=json.loads((stage/"outcomes.json").read_bytes())
    d=json.loads((stage/"confirmation-outcomes.json").read_bytes())
    e=json.loads((stage/"greedy-trace.json").read_bytes())
    assert [script_hashes[n] for n in ("cross_train.py","end_train.py","cross_eval.py","end_eval.py","trace_stops.py")]==[
        a["runner_sha256"],b["runner_sha256"],c["evaluator_sha256"],d["scorer_sha256"],e["script_sha256"]]
    assert d["shared_evaluator_sha256"]==c["evaluator_sha256"]
    import torch
    allowed=("dataset/lm_dataset.py","trainer/train_pretrain.py","trainer/trainer_utils.py","model/model_minimind.py",
             "model/tokenizer.json","model/tokenizer_config.json","scripts/eval_pretrain_boundaries.py")
    result={"candidate":"3e1580580531bfecaaeddff42010f1661cdf8f0e","training_reference":a["reference"],
            "windows_pretrain_unit_tests":8,"native_cli":json.loads((stage/"windows-cli.json").read_bytes()),
            "windows":platform.system(),"python":platform.python_version(),"gpu":torch.cuda.get_device_name(),
            "packages":{n:version(n) for n in ("torch","transformers","datasets","psutil")},"cuda":torch.version.cuda,
            "panels":counts,"scripts_sha256":script_hashes,
            "candidate_source_lf_sha256":{n:hashlib.sha256((tree/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in allowed}}
    dump(stage/"receipt.json",result)
    sources=[n for prefix in ("","confirmation-") for n in (prefix+"observations.jsonl.gz",prefix+"matrix.json",prefix+"outcomes.json")]
    sources+=["cuda-cli.json","windows-cli.json","greedy-trace.json","receipt.json"]
    with zipfile.ZipFile(study/"public-results.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in sources:
            z.write(stage/name,arcname=name)
    print(counts,flush=True)


if __name__=="__main__":
    pack(*[Path(s).resolve() for s in sys.argv[1:]])
