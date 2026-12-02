"""Run the pinned native MiniMind pretrainer and audit its real batch stream and saves.

Usage: python pretrain_rotation_train.py ROOT CANDIDATE_TREE PARENT_TREE
ROOT contains weights/pretrain_768.pth and results/pretrain-window-study/inputs/.
Each trial has an isolated native working directory. Only JSON receipts are public.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import time


PLAN_SHA = "1a8798ff838d72de5577b3157125fa81ee183cceb0bf4686df865f9ed916d509"
CANDIDATE = "ec67b62280f9c908a656b2ef0d8b5f81b6fe86f5"
PARENT = "2d2c963c9b41c14f9a9d2173ba15800b9af7213e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    stage.replace(path)


def tensor_hash(file):
    import torch
    result = hashlib.sha256()
    weights = torch.load(file, weights_only=True, map_location="cpu")
    for key, value in sorted(weights.items()):
        header = json.dumps([key, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        result.update(len(header).to_bytes(4, "big"))
        result.update(header)
        result.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def paths(args):
    return args.root / "results" / "pretrain-window-study"


def child(args):
    import datasets  # import before torch on Windows, as in the upstream trainer
    import torch
    study = paths(args)
    tree = args.parent if args.name.startswith("parent") else args.candidate
    sys.path.insert(0, str(tree))
    from dataset.lm_dataset import PretrainDataset
    from trainer import trainer_utils
    work = study / "native" / args.name
    work.mkdir(parents=True, exist_ok=True)
    for sub in ("trainer", "out", "model", "saved"):
        (work / sub).mkdir(exist_ok=True)
    for source in (tree / "model").glob("*.json"):
        shutil.copyfile(source, work / "model" / source.name)
    cfg = work / "model/tokenizer_config.json"
    meta = json.loads(cfg.read_bytes())
    side = "right" if args.arm[0] == "P" else "left"
    meta["truncation_side"] = side
    write(cfg, meta)
    target = work / "out/pretrain_768.pth"
    official = args.root / "weights/pretrain_768.pth"
    if not target.exists():
        try:
            os.link(official, target)
        except OSError:
            shutil.copyfile(official, target)
    assert digest(target) == json.loads((study / "inputs/plan.json").read_bytes())["official_weight_sha256"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    os.chdir(work / "trainer")
    native_getitem = PretrainDataset.__getitem__
    native_save = trainer_utils.lm_checkpoint
    # The parent has no epoch attribute. Native workers=0 and one row read per
    # sampler index let the observer handle both revisions without changing inputs.
    traces, snapshots = [], []
    def observe_item(data, idx):
        ids, labels = native_getitem(data, idx)
        assert data.tokenizer.truncation_side == side
        shifted = labels[1:]
        buf = struct.pack("<I", idx) + ids.numpy().astype("<i8", copy=False).tobytes()
        buf += labels.numpy().astype("<i8", copy=False).tobytes()
        traces.append([idx, hashlib.sha256(buf).hexdigest(), int((shifted != -100).sum()),
                       int((shifted == data.tokenizer.eos_token_id).sum())])
        return ids, labels

    class RequestedStop(Exception):
        pass

    def observe_save(*a, **kw):
        result = native_save(*a, **kw)
        if kw.get("model") is None:
            return result
        epoch, step = kw["epoch"], kw["step"]
        saved = work / "saved/trial_768.pth"
        if step == 40:
            snapshots.append({"epoch": epoch, "tensor_sha256": tensor_hash(saved),
                              "file_sha256": digest(saved)})
        if args.phase == "interrupt" and (epoch, step) == (1, 20):
            raise RequestedStop()
        return result

    PretrainDataset.__getitem__ = observe_item
    trainer_utils.lm_checkpoint = observe_save
    script = tree / "trainer/train_pretrain.py"
    sys.argv = [str(script), "--from_weight", "pretrain", "--save_weight", "trial",
                "--from_resume", "1" if args.phase == "resume" else "0",
                "--save_dir", str(work / "saved"), "--data_path", str(study / "inputs/train.jsonl"),
                "--epochs", "2", "--batch_size", "8", "--accumulation_steps", "1",
                "--device", "cuda", "--dtype", "bfloat16", "--max_seq_len", "340",
                "--learning_rate", "1e-5", "--num_workers", "0", "--log_interval", "10",
                "--save_interval", "20" if args.phase == "interrupt" else "100000", "--seed", str(args.seed)]
    if args.arm in ("PT", "TP"):
        sys.argv.append("--rotate_windows")
    start = time.monotonic()
    try:
        runpy.run_path(str(script), run_name="__main__")
        assert args.phase != "interrupt", "interruption checkpoint was missed"
    except RequestedStop:
        assert args.phase == "interrupt"
    assert len(traces) == {"full": 640, "interrupt": 480, "resume": 160}[args.phase]
    import psutil
    mem = psutil.Process().memory_info()
    summary = {"arm": args.arm, "seed": args.seed, "phase": args.phase, "source": PARENT if tree == args.parent else CANDIDATE,
               "config_truncation_side": side, "rotate_windows": "--rotate_windows" in sys.argv,
               "snapshots": snapshots, "traces": traces, "elapsed_seconds": round(time.monotonic() - start, 3),
               "peak_cuda_allocated": torch.cuda.max_memory_allocated(), "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
               "peak_process_rss": getattr(mem, "peak_wset", None)}
    write(work / (args.phase + ".json"), summary)
    print(args.name, args.phase, len(traces), snapshots, flush=True)


def trace_stats(rows):
    assert len(rows) == 320 and sorted(i[0] for i in rows) == list(range(320))
    data = hashlib.sha256()
    order = hashlib.sha256()
    for index, content, _, _ in rows:
        order.update(struct.pack("<I", index))
        data.update(bytes.fromhex(content))
    return {"documents": len(rows), "order_sha256": order.hexdigest(), "input_and_labels_sha256": data.hexdigest(),
            "supervised_targets": sum(row[2] for row in rows), "eos_targets": sum(row[3] for row in rows)}


def run(args):
    study = paths(args)
    planfile = study / "inputs/plan.json"
    assert digest(planfile) == PLAN_SHA
    plan = json.loads(planfile.read_bytes())
    assert all(digest(study / "inputs" / (key + ".jsonl")) == sha for key, sha in plan["files"].items())
    script = Path(__file__).resolve()
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf-8")
    trials = [(arm + str(seed), arm, seed, "full") for seed in plan["seeds"] for arm in plan["arms"]]
    trials.extend([("parentPP42", "PP", 42, "full"), ("resumePT42", "PT", 42, "interrupt"),
                   ("resumePT42", "PT", 42, "resume")])
    receipt = {"plan_sha256": PLAN_SHA, "candidate": CANDIDATE, "parent": PARENT,
               "runner_sha256": digest(script), "trials": {}}
    fingerprint = {k: v for k, v in receipt.items() if k != "trials"}
    lock = study / "training-inputs.json"
    if lock.exists():
        assert json.loads(lock.read_bytes()) == fingerprint
    else:
        write(lock, fingerprint)
    for name, arm, seed, phase in trials:
        work = study / "native" / name
        work.mkdir(parents=True, exist_ok=True)
        dest = work / (phase + ".json")
        if not dest.exists():
            command = [sys.executable, "-B", "-u", str(script), str(args.root), str(args.candidate), str(args.parent),
                       "--name", name, "--phase", phase, "--arm", arm, "--seed", str(seed)]
            with (work / (phase + ".log")).open("w", encoding="utf-8") as log:
                ret = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if ret.returncode:
                message = (work / (phase + ".log")).read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(name + "/" + phase + "\n" + message[-2400:])
        info = json.loads(dest.read_bytes())
        assert (info["arm"], info["phase"], info["seed"]) == (arm, phase, seed)
        if phase != "interrupt":
            assert digest(work / "saved/trial_768.pth") == info["snapshots"][-1]["file_sha256"]
        if phase == "full":
            rows = info.pop("traces")
            info["epochs"] = [trace_stats(rows[:320]), trace_stats(rows[320:])]
            receipt["trials"][name] = info
        write(study / "matrix-partial.json", receipt)
        print(name, phase, info["elapsed_seconds"], flush=True)
    results = receipt["trials"]
    for seed in plan["seeds"]:
        rec = {k: results[k + str(seed)] for k in plan["arms"]}
        for a, b in (("PP","PT"), ("TT","TP")):
            assert rec[a]["epochs"][0] == rec[b]["epochs"][0]
            assert rec[a]["snapshots"][0]["tensor_sha256"] == rec[b]["snapshots"][0]["tensor_sha256"]
        for epoch in (0, 1):
            assert len({m["epochs"][epoch]["order_sha256"] for m in rec.values()}) == 1
            assert len({m["epochs"][epoch]["supervised_targets"] for m in rec.values()}) == 1
        for a,b in (("PP","TP"),("PT","TT")):
            assert rec[a]["epochs"][1] == rec[b]["epochs"][1]
    assert results["parentPP42"]["epochs"] == results["PP42"]["epochs"]
    assert [x["tensor_sha256"] for x in results["parentPP42"]["snapshots"]] == [x["tensor_sha256"] for x in results["PP42"]["snapshots"]]
    directory = study / "native/resumePT42"
    interrupted = json.loads((directory / "interrupt.json").read_bytes())
    resumed = json.loads((directory / "resume.json").read_bytes())
    direct = json.loads((study / "native/PT42/full.json").read_bytes())
    assert interrupted["traces"] + resumed["traces"] == direct["traces"]
    assert resumed["snapshots"][-1]["tensor_sha256"] == direct["snapshots"][-1]["tensor_sha256"]
    receipt["resume"] = {"arm": "PT", "seed": 42, "epoch_index": 1, "completed_batches_in_epoch": 20,
                         "remaining_batches": 20, "all_input_and_label_hashes_equal": True,
                         "final_tensor_sha256": resumed["snapshots"][-1]["tensor_sha256"]}
    receipt["parent_default_both_epochs_equal"] = True
    receipt["first_epoch_matched_pairs_all_seeds"] = True
    write(study / "matrix.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "candidate", "parent"):
        parser.add_argument(arg, type=lambda s: Path(s).resolve())
    parser.add_argument("--name")
    parser.add_argument("--arm", choices=("PP","PT","TT","TP"))
    parser.add_argument("--phase", choices=("full","interrupt","resume"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    (child if args.name else run)(args)
