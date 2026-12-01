"""Replay verified native checkpoints, the CPU CLI, and the selected prompt on an exact Git archive."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(root, revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full commit SHA")
    root = root.resolve()
    inputs = root / "validation-inputs"
    tag = "retrieval-final-" + revision[:8]
    tree, out = root / "trees" / tag, root / "results" / tag
    tree.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    archive = root / "sources" / ("retrieval-" + revision[:8] + ".zip")
    with ZipFile(archive) as source:
        assert source.comment.decode() == revision
        assert all((tree / p.filename).resolve().is_relative_to(tree.resolve()) for p in source.infolist())
        source.extractall(tree)
    env = dict(os.environ, PYTHONPATH=str(tree), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def run(label, args):
        log = out / (label + ".log")
        with log.open("w", encoding="utf-8") as stream:
            p = subprocess.run([sys.executable, "-u", *map(str, args)], cwd=tree, env=env,
                               stdout=stream, stderr=subprocess.STDOUT)
        log_text = log.read_text(encoding="utf-8", errors="replace")
        if p.returncode:
            raise RuntimeError(label + "\n" + log_text[-4500:])
        return log_text

    units = run("unit", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    count = re.search(r"Ran (\d+) tests", units)
    assert count and "OK" in units and "test_native_lora_checkpoint_from_absolute_save_directory" in units, units
    unit_tests = int(count.group(1))
    with TemporaryDirectory(dir=out) as work:
        cli = run("cli", [inputs / "retrieval_cli.py", root / "trees" / "baseline", tree, work])
    proof = {"candidate": revision, "archive_sha256": digest(archive), "unit_tests": unit_tests,
             "cli": json.loads(cli.strip().splitlines()[-1]), "evaluations": {}, "calibration": {}, "long_budget": {}}
    print(f"native, LoRA and Transformers CPU CLI plus {unit_tests} regression tests passed", flush=True)
    previous = read(root / "results" / "retrieval-checkpoints" / "native-trial.json")
    calibration = read(root / "results" / "retrieval-prompt-calibration.json")
    holdout = inputs / "retrieval-holdout.jsonl"
    assert digest(holdout) == previous["manifest"]["files"][holdout.name]
    subset = out / "six-cases.jsonl"
    selected = {"locker-0-0", "locker-0-1", "time-1-0", "time-1-1", "public-accum", "public-partial"}
    cases = [json.loads(line) for line in holdout.read_text(encoding="utf-8").splitlines()]
    assert selected.issubset(row["id"] for row in cases)
    write_jsonl(subset, [r for r in cases if r["id"] in selected])
    dev = out / "calibration-cases.jsonl"
    write_jsonl(dev, calibration["dev_inputs"])
    official = root / "weights"
    trained = official / "retrieval-checkpoints"

    def check(name, folder, weight, moe=False, mode="auto", data=holdout, budget=48):
        weights_file = folder / (weight + "_768" + ("_moe" if moe else "") + ".pth")
        measured = digest(weights_file)
        wanted = (previous["official_weight_sha256"][weights_file.name] if folder == official
                  else previous["training"][weight]["weight_sha256"])
        assert measured == wanted
        dst = out / (name + ".json")
        run(name, ["eval_llm.py", "--save_dir", folder, "--weight", weight, "--device", "cuda",
                   "--use_moe", int(moe), "--retrieval_eval", data, dst, "--retrieval_k", 2,
                   "--max_new_tokens", budget, "--retrieval_prompt", mode])
        report = read(dst)
        assert report["settings"]["cases_sha256"] == digest(data)
        summary = report["summary"]
        entry = {"checkpoint_sha256": measured, "prompt_format": report["settings"]["prompt_format"], "summary": summary}
        if data == holdout:
            assert summary["retrieval"] == dict(cases=30, cases_with_sources=30, annotated_sources=32, found_sources=30, complete_cases=28)
            assert summary["generation"]["calls"] == 89
            assert len(report["candidate_scores"]) == 12
            for order in ("ranked", "reversed"):
                assert summary["candidate_preferences"][order]["scored_pairs"] == 12
            group = "evaluations"
        elif data == dev:
            label = "moe" if moe else "dense"
            expected = calibration["models"][label]["system_cue_single"]["answers"]
            actual = [{"id": row["id"], "runs": {m: {k: r[k] for k in ("answer", "finish")}
                                                  for m, r in row["runs"].items()}} for row in report["cases"]]
            assert actual == expected, (label, "calibration drift")
            entry["matched_dev_conditions"] = sum(len(x["runs"]) for x in actual)
            group = "calibration"
        else:
            group = "long_budget"
        proof[group][name] = entry
        (out / "replay.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, summary["answerable"]["ranked_exact"], summary["candidate_preferences"], flush=True)

    for name, weight, moe in (("official-sft", "full_sft", False), ("official-teacher", "full_sft", True),
                               ("official-pretrain", "pretrain", False)):
        check(name, official, weight, moe)
    for weight in previous["training"]:
        check(weight, trained, weight)
    check("official-pretrain-chat", official, "pretrain", mode="chat")
    check("official-sft-plain", official, "full_sft", mode="plain")
    for label, moe in (("dense", False), ("moe", True)):
        check(label + "-long", official, "full_sft", moe, "chat", subset, 128)
        check(label + "-dev", official, "full_sft", moe, "chat", dev)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
