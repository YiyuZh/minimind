"""Run the native retrieval CLI on four evidence conditions at fixed question and passage count."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
from real_eval import FLAGS, ORDERS
from real_train import EVALUATOR, WEIGHTS, archive_tree, read, save, sha


def main(root, study):
    tree = archive_tree(root, "bound", EVALUATOR)
    training = read(study / "training.json")
    assert len(training["runs"]) == 15
    test = study / "inputs/held.jsonl"
    from json import loads
    cases = [loads(line) for line in test.read_bytes().splitlines()]
    assert len(cases) == 96
    sig = {"evaluator": EVALUATOR, "runner": sha(Path(__file__)), "held": sha(test), "training": sha(study / "training.json")}
    ledger = study / "evaluation.json"
    result = read(ledger) if ledger.exists() else {"signature": sig, "models": {}}
    assert result["signature"] == sig
    reports, raw_dir = study / "reports", study / "raw"
    reports.mkdir(exist_ok=True)
    raw_dir.mkdir(exist_ok=True)
    models = [("released-64m", root / "weights", "full_sft", False, WEIGHTS["full_sft_768.pth"]),
              ("released-198m", root / "weights", "full_sft", True, WEIGHTS["full_sft_768_moe.pth"])]
    models.extend((tag, study / "weights" / tag, "trial", False, r["weight"]) for tag,r in training["runs"].items())
    for tag, folder, prefix, moe, digest in models:
        assert sha(folder / (prefix + ("_768_moe.pth" if moe else "_768.pth"))) == digest
        rawfile = raw_dir / (tag + ".json")
        if tag in result["models"]:
            assert result["models"][tag]["raw_sha256"] == sha(rawfile) and result["models"][tag]["weight"] == digest
            continue
        report = reports / (tag + ".json")
        args = [sys.executable, "-X", "utf8", "-B", str(tree / "eval_llm.py"), "--load_from", str(tree / "model"),
                "--save_dir", str(folder), "--weight", prefix, "--use_moe", str(int(moe)), "--device", "cuda",
                "--retrieval_k", "3", "--max_new_tokens", "48", "--retrieval_prompt", "chat",
                "--retrieval_citations", "local", "--retrieval_eval", str(test), str(report)]
        start = time.monotonic()
        with report.with_suffix(".log").open("w", encoding="utf8") as log:
            subprocess.run(args, cwd=tree, env=dict(os.environ, PYTHONPATH=str(tree), HF_HUB_OFFLINE="1"),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        data = read(report)
        cfg = data["settings"]
        assert cfg["cases_sha256"] == sha(test) and cfg["weight"] == prefix
        assert cfg["retrieval_k"] == 3 and cfg["max_new_tokens"] == 48 and cfg["prompt_format"] == "chat"
        assert cfg["retrieval_citation_labels"] == "local"
        raw = {}
        for case, row in zip(cases, data["cases"], strict=True):
            assert all(row[k] == v for k,v in case.items())
            source_ids = [p["id"] for p in case["passages"]]
            assert list(row["citation_labels"].values()) == source_ids
            raw[row["id"]] = {}
            for order in ORDERS:
                run = row["runs"][order]
                assert run["input_tokens"] > 0 and run["output_tokens"] <= 48 and run["finish"] in ("eos","length","stop")
                raw[row["id"]][order] = {k:run[k] for k in ("raw","finish","input_tokens","output_tokens")}
                raw[row["id"]][order].update(prompt_sha256=hashlib.sha256(run["prompt"].encode()).hexdigest(),
                                             displayed=run["source_ids"], native={k:run[k] for k in FLAGS if k in run})
        save(rawfile, raw)
        result["models"][tag] = {"weight":digest, "raw_sha256":sha(rawfile), "report_sha256":sha(report),
                                 "seconds":round(time.monotonic()-start,2), "calls":data["summary"]["generation"]["calls"],
                                 "citations":data["summary"]["citations"]}
        save(ledger,result)
        print("evaluated", tag, result["models"][tag]["seconds"], flush=True)
    assert len(result["models"]) == 17


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:3]))
