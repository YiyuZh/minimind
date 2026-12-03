"""Fit the five pre-registered supervision policies using MiniMind's native labels and trainer."""
from collections import Counter
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
from real_train import TRAINER, WEIGHTS, archive_tree, fit, read, save, sha

ORDERS = ("ranked", "reversed")
ARMS = ("flat_kd", "joint_kd", "teacher_kd", "joint_ce", "shuffled_kd")


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_rows(path, records):
    path.write_bytes(b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in records))


def target(record):
    return record["conversations"][-1]["content"]


def shuffled_targets(cases, records):
    result = deepcopy(records)
    for start in range(0, len(cases), 4):
        block = cases[start:start + 4]
        qid = block[0]["id"].split("/")[0]
        keys = [case["id"].split("/") for case in block]
        assert all(q == qid for q, _ in keys)
        destinations = sorted(range(4), key=lambda i: hashlib.sha256(("joint-placebo-v1/" + "/".join(keys[i])).encode()).digest())
        for src, dst in enumerate(destinations):
            result[start + dst]["conversations"][-1]["content"] = target(records[start + src])
        assert Counter(map(target, result[start:start + 4])) == Counter(map(target, records[start:start + 4]))
    return result


def label_cases(cases, teacher):
    records = []
    for case in cases:
        row = dict(case)
        answer = row["answers"][0]
        selected = teacher["rows"][row["id"]]["selected"]
        if selected:
            ids = [row["passages"][ord(label) - ord("A")]["id"] for label in selected]
            row["answer_support_sets"] = {answer: [ids]}
        else:
            del row["answer_support_sets"]
            row["support_ids"], row["answers"] = [], []
        records.append(row)
    return records


def tensors(paths, tok, width):
    import torch
    from dataset import lm_dataset

    post = lm_dataset.post_processing_chat
    inputs, labels = [], []
    prompt_digest = hashlib.sha256()
    longest = 0
    for path in paths:
        ds = lm_dataset.SFTDataset(str(path), tok, max_length=width)
        assert len(ds) == 128
        for keep in (False, True):
            with patch.object(lm_dataset, "post_processing_chat", side_effect=lambda p: post(p, remove_empty_think=not keep)):
                entries = [ds[i] for i in range(len(ds))]
            x, y = (torch.stack(group).to(torch.int16) for group in zip(*entries, strict=True))
            for xx, yy in zip(x, y, strict=True):
                active = yy.ne(-100).nonzero(as_tuple=True)[0]
                assert len(active) and (yy[active] == xx[active]).all()
                assert yy[active][-len(ds.eos_id):].tolist() == ds.eos_id
                start = active[0].item()
                prompt_digest.update(start.to_bytes(2, "big") + xx[:start].numpy().tobytes())
                longest = max(longest, active[-1].item() + 1)
            inputs.append(x)
            labels.append(y)
    return torch.stack(inputs), torch.stack(labels), prompt_digest.hexdigest(), longest


def make_policies(study, tree, product, tok, plan):
    sys.path.insert(0, str(product / "scripts"))
    from prepare_retrieval_sft import export_sft

    work = study / "policies"
    work.mkdir(exist_ok=True)
    cases = rows(study / "inputs/train.jsonl")
    teacher = read(study / "hotpot-teacher.json")
    assert teacher["signature"]["inputs"][0] == sha(study / "inputs/train.jsonl")
    tfile = work / "teacher-cases.jsonl"
    write_rows(tfile, label_cases(cases, teacher))
    files = {"flat": study / "inputs/train-flat.jsonl", "joint": study / "inputs/train.jsonl", "teacher": tfile}
    receipt, layouts = {}, {}
    for policy in ("joint", "flat", "teacher", "shuffled"):
        folder = work / policy
        folder.mkdir(exist_ok=True)
        receipt[policy] = {}
        paths = []
        for order in ORDERS:
            path = folder / (order + ".jsonl")
            if policy == "shuffled":
                records = shuffled_targets(cases, rows(work / "joint" / path.name))
                write_rows(path, records)
            else:
                export_sft(files[policy], path, order=order, missing="abstain", max_seq_len=plan["fit"]["length"], tokenizer_path=tree / "model")
                records = rows(path)
            base = rows(work / "joint" / path.name)
            assert all(x["conversations"][:-1] == y["conversations"][:-1] for x, y in zip(base, records, strict=True))
            positives = sum(bool(json.loads(target(v))["sources"]) for v in records)
            receipt[policy][order] = {"answered": positives, "abstained": len(records) - positives, "sha256": sha(path),
                                      "same_target_as_joint": sum(target(x) == target(y) for x, y in zip(base, records, strict=True))}
            paths.append(path)
        x, y, prompt_hash, longest = tensors(paths, tok, plan["fit"]["length"])
        layouts[policy] = (x, y)
        receipt[policy].update(prompt_sha256=prompt_hash, longest=longest,
                               x_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                               y_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest())
    assert len({v["prompt_sha256"] for v in receipt.values()}) == 1
    assert all(receipt[p]["ranked"]["answered"] == n for p,n in (("flat",128),("joint",64),("shuffled",64)))
    return receipt, layouts


def main(root, study, product):
    import datasets
    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tree = archive_tree(root, "projection", TRAINER)
    sys.path.insert(0, str(tree))
    plan = read(HERE / "protocol.json")
    for name, digest in read(study / "inputs-manifest.json")["input_files"].items():
        assert sha(study / "inputs" / name) == digest
    for name, digest in WEIGHTS.items():
        assert sha(root / "weights" / name) == digest
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    policies, layouts = make_policies(study, tree, product, tok, plan)
    save(study / "policies.json", policies)
    signature = {"protocol": sha(HERE / "protocol.json"), "control": sha(HERE / "matched-control.json"),
                 "runner": sha(Path(__file__)), "policy": sha(study / "policies.json"), "inputs": sha(study / "inputs-manifest.json"),
                 "native_fit": sha(HERE.parent / "retrieval_answer_sources/real_train.py"), "trainer": TRAINER, "weights": WEIGHTS,
                 "exporter": sha(product / "scripts/prepare_retrieval_sft.py"), "teacher": sha(study / "hotpot-teacher.json"),
                 "torch": str(torch.__version__), "transformers": transformers.__version__, "cuda": torch.version.cuda,
                 "gpu": torch.cuda.get_device_name(0)}
    path = study / "training.json"
    ledger = read(path) if path.exists() else {"signature": signature, "runs": {}}
    assert ledger["signature"] == signature
    (study / "traces").mkdir(exist_ok=True)
    for seed in plan["seeds"]:
        for arm in ARMS:
            tag = f"{arm}-{seed}"
            if tag in ledger["runs"]:
                run = ledger["runs"][tag]
                assert sha(study / "weights" / tag / "trial_768.pth") == run["weight"]
                assert sha(study / "traces" / (tag + ".json")) == run["trace_sha256"]
                continue
            x, y = layouts[arm.split("_")[0]]
            method = "ce" if arm == "joint_ce" else "kd_official"
            run = fit(tag, method, seed, False, plan, study, tree, root, x, y, None)
            ledger["runs"][tag] = run
            save(path, ledger)
            print("fit complete", tag, run["seconds"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        matched = [ledger["runs"][f"{arm}-{seed}"] for arm in ARMS]
        assert len({r["batch_order_sha256"] for r in matched}) == 1
        assert len({matched[i]["effective_labels"] for i in (1, 3, 4)}) == 1
        assert matched[1]["input_sha256"] == matched[3]["input_sha256"] and matched[1]["label_sha256"] == matched[3]["label_sha256"]
    assert len(ledger["runs"]) == 15


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:4]))
