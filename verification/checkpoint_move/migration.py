"""Exercise native, single-process trainer CLIs before and after a checkpoint move."""
import argparse
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")
if os.name == "nt":
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

import datasets  # Load pyarrow before torch on Windows.
import torch

HERE = Path(__file__).resolve().parent
NAMES = ("pretrain", "full_sft", "distillation", "lora")
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def state_digest(value):
    """Include names, types, dtype, dimensions and every tensor byte."""
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            h.update(f"tensor:{t.dtype}:{tuple(t.shape)}:".encode())
            h.update(t.numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b"dict{")
            for key in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                add(key)
                add(x[key])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for item in x:
                add(item)
        else:
            h.update(f"{type(x).__name__}={x!r};".encode())

    add(value)
    return h.hexdigest()


def compact(checkpoint):
    opt = checkpoint["optimizer"]
    epochs = {int(item["step"]) for item in opt["state"].values() if "step" in item}
    return dict(model=state_digest(checkpoint["model"]), optimizer=state_digest(opt),
                scaler=state_digest(checkpoint["scaler"]), epoch=checkpoint["epoch"],
                step=checkpoint["step"], optimizer_steps=sorted(epochs),
                param_entries=len(checkpoint["model"]), sampler=checkpoint.get("sampler_state"))


def fixtures(root, config, model):
    for name, seed, moe in (("pretrain", 349, False), ("full_sft", 404, False), ("full_sft", 415, True)):
        torch.manual_seed(seed)
        net = model(config(hidden_size=64, num_hidden_layers=1, use_moe=moe))
        weights = {key: v.half().cpu() for key, v in net.state_dict().items()}
        torch.save(weights, root / f"{name}_64{'_moe' if moe else ''}.pth")
    qa, docs = [], []
    for i in range(8):
        text = f"资料第{i+1}条的取件号为{31+2*i}。"
        docs.append({"text": text * 3})
        qa.append({"conversations": [
            {"role": "system", "content": "根据资料回答。"},
            {"role": "user", "content": text + "取件号是多少？"},
            {"role": "assistant", "reasoning_content": "读取资料中的号码。",
             "content": f"取件号是{31+2*i}。"}]})
    for name, rows in (("sft", qa), ("docs", docs)):
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")


def run_suite(repo, root, label, export_mid=None, import_mid=None):
    sys.path.insert(0, str(repo))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer import trainer_utils as utils

    fixtures(root, MiniMindConfig, MiniMindForCausalLM)
    native_load, native_check = torch.load, utils.lm_checkpoint
    suites = {}
    for task in NAMES:
        warm = "pretrain" if task in ("pretrain", "full_sft") else "full_sft"
        init_file = f"{warm}_64.pth"
        teacher = "full_sft_64_moe.pth"
        middle_path = root / f"{task}-step-2.pth"

        def invoke(name, source_ckp=None, include_base=True, include_teacher=True):
            work = root / (task + "-" + name)
            for sub in ("trainer", "out", "checkpoints", "model"):
                (work / sub).mkdir(parents=True, exist_ok=True)
            for tok in ("tokenizer.json", "tokenizer_config.json"):
                shutil.copyfile(repo / "model" / tok, work / "model" / tok)
            if include_base:
                shutil.copyfile(root / init_file, work / "out" / init_file)
            if task == "distillation" and include_teacher:
                shutil.copyfile(root / teacher, work / "out" / teacher)
            target = work / "checkpoints" / "trial_64_resume.pth"
            if source_ckp:
                shutil.copyfile(source_ckp, target)
            trace = []
            saves = []
            native_file = repo / "trainer" / f"train_{task}.py"
            args = [str(native_file), "--device", "cpu", "--dtype", "bfloat16",
                    "--from_resume", "1", "--num_workers", "0", "--epochs", "1",
                    "--accumulation_steps", "1", "--batch_size", "2", "--max_seq_len", "96",
                    "--learning_rate", "0.0005", "--log_interval", "100", "--save_interval", "2",
                    "--data_path", str(root / ("docs.jsonl" if task == "pretrain" else "sft.jsonl"))]
            if task == "distillation":
                args += ["--student_hidden_size", "64", "--teacher_hidden_size", "64",
                         "--student_num_layers", "1", "--teacher_num_layers", "1", "--save_weight", "trial"]
            else:
                args += ["--hidden_size", "64", "--num_hidden_layers", "1"]
                if task == "pretrain":
                    args += ["--from_weight", "none" if name == "scratch" else "pretrain"]
                args += ["--lora_name" if task == "lora" else "--save_weight", "trial"]

            def traced_load(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)):
                    f = Path(file)
                    trace.append(dict(name=f.name, exists=f.is_file(), bytes=f.stat().st_size if f.is_file() else 0))
                return native_load(file, *args, **kwargs)

            def checkpoint(*args, **kwargs):
                value = native_check(*args, **kwargs)
                if kwargs.get("model") is not None:
                    step = kwargs["step"]
                    saves.append(step)
                    if step == 2 and name == "uninterrupted":
                        shutil.copyfile(target, middle_path)
                return value

            cwd = Path.cwd()
            os.chdir(work / "trainer")
            log = StringIO()
            try:
                with patch.object(sys, "argv", args), patch.object(torch, "load", traced_load), \
                        patch.object(utils, "lm_checkpoint", checkpoint), redirect_stdout(log):
                    runpy.run_path(str(native_file), run_name="__main__")
                saved = compact(native_load(target, map_location="cpu", weights_only=True))
                result = dict(ok=True, final=saved)
            except (FileNotFoundError, RuntimeError) as exc:
                result = dict(ok=False, error=type(exc).__name__, message=str(exc))
            finally:
                os.chdir(cwd)
            result.update(reads=trace, saved_steps=saves, native_log=log.getvalue().splitlines()[-3:])
            return result

        cases = {"uninterrupted": invoke("uninterrupted")}
        assert middle_path.is_file(), (task, cases)
        mid = native_load(middle_path, map_location="cpu", weights_only=True)
        middle = compact(mid)
        if export_mid:
            export_mid.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(middle_path, export_mid / middle_path.name)
        external = None
        if import_mid:
            source = import_mid / middle_path.name
            external = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            state=compact(native_load(source,map_location="cpu",weights_only=True)))
            assert external["state"]["step"] == 2 and external["state"]["sampler"] is None
            cases["upstream-with-base"] = invoke("upstream-with-base",source)
            cases["upstream-moved"] = invoke("upstream-moved",source,include_base=False)
        cases["with-base"] = invoke("with-base", middle_path)
        cases["moved"] = invoke("moved", middle_path, include_base=False)
        cases["fresh-missing"] = invoke("fresh-missing", include_base=False)
        if task == "pretrain":
            cases["scratch"] = invoke("scratch", include_base=False)
        if task == "distillation":
            cases["missing-teacher"] = invoke("missing-teacher", middle_path, include_teacher=False)
        if task == "lora":
            for variant, select in (
                ("adapters", lambda k: ".lora." in k),
                ("legacy-scale", lambda k: not k.endswith(".lora.scaling")),
            ):
                altered = root / f"{task}-{variant}.pth"
                subset = {k: v for k, v in mid["model"].items() if select(k)}
                assert 0 < len(subset) < len(mid["model"])
                torch.save(dict(mid, model=subset), altered)
                cases[variant] = invoke(variant, altered)
                cases[variant + "-moved"] = invoke(variant + "-moved", altered, include_base=False)
        if task == "full_sft":
            broken = dict(mid["model"])
            del broken["model.norm.weight"]
            altered = root / "invalid-sft.pth"
            torch.save(dict(mid, model=broken), altered)
            cases["invalid"] = invoke("invalid", altered)
        suites[task] = dict(initial_file=init_file, middle=middle, cases=cases, imported=external)
        print(label, task, {k: "ok" if v["ok"] else v["error"] for k, v in cases.items()}, flush=True)
    return suites


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("label", choices=("main", "pr980", "candidate"))
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--export-mid", type=Path)
    parser.add_argument("--import-mid", type=Path)
    args = parser.parse_args()
    repo = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="minimind-move-", dir=out) as temp:
        root = Path(temp).resolve()
        assert root.parent == out and not root.is_symlink()
        suites = run_suite(repo, root, args.label,
                           args.export_mid.resolve() if args.export_mid else None,
                           args.import_mid.resolve() if args.import_mid else None)
    report = dict(label=args.label, torch=torch.__version__, python=sys.version.split()[0],
                  platform=sys.platform, threads=torch.get_num_threads(), gpu=torch.cuda.is_available(), suites=suites)
    (out / (args.label + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                             encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
