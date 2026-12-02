"""Measure the unmodified and proposed native training steps in separate CUDA processes."""
import hashlib
import inspect
import json
from contextlib import nullcontext
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def child(root, sha, variant, shape, mode, outfile):
    tree = root/"trees"/("baseline" if variant == "before" else "projection-"+sha[:8])
    out = root/"results"/"distill-projection"
    sys.path.insert(0, str(tree))
    from trainer import train_distillation as tr
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    import torch
    tr.setup_seed(42)
    torch.set_num_threads(2)
    index = read(out/"layout.json")["bench_inputs"][shape]
    x, y = torch.load(out/(shape+".pt"), map_location="cpu", weights_only=True)
    assert hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest() == index["tensor_sha256"]
    def model(moe):
        m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=moe))
        file = root/"weights"/("full_sft_768"+("_moe" if moe else "")+".pth")
        m.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"), strict=True)
        return m.cuda()
    student = model(False).train()
    teacher = model(True).eval()
    tr.model = student
    tr.args = SimpleNamespace(device="cuda", epochs=1, learning_rate=0.0, warmup_ratio=0.0, grad_clip=1e9 if mode.startswith("gradient") else 1.0,
                              accumulation_steps=1, log_interval=1000, save_interval=1000)
    tr.optimizer = torch.optim.AdamW(student.parameters(), lr=0.0)
    tr.scaler = torch.amp.GradScaler(enabled=False)
    tr.autocast_ctx = nullcontext() if mode == "gradient_fp32" else torch.autocast("cuda", dtype=torch.bfloat16)
    tr.is_main_process = lambda: False
    tr.Logger = lambda msg: None
    logged = []
    selected = {"supervised_logits": True} if variant == "after" and "supervised_logits" in inspect.signature(tr.train_epoch).parameters else {}
    def steps(n):
        tr.train_epoch(0, [(x,y)]*n, n, teacher, student.config, wandb=SimpleNamespace(log=logged.append), alpha=0.5, temperature=1.5, **selected)
    shapes = []
    def head(module, args):
        shapes.append(list(args[0].shape[:-1]))
    hooks = [m.lm_head.register_forward_pre_hook(head) for m in (student,teacher)]
    if mode.startswith("gradient"):
        def collect(optim, args, kwargs):
            grads = {k:p.grad.detach().cpu() for k,p in student.named_parameters() if p.grad is not None}
            torch.save(grads, outfile.with_suffix(".pt"))
        tr.optimizer.register_step_pre_hook(collect)
        steps(1)
        write(outfile, {"loss":logged[-1], "lm_head_inputs":shapes})
        return
    steps(1)
    for handle in hooks:
        handle.remove()
    assert len(shapes)==2
    steps(2)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps(5)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    write(outfile, {"elapsed_per_step_seconds":elapsed/5, "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"device":torch.cuda.get_device_name(),
                    "lm_head_inputs":shapes,"metrics":logged[-1],"supervised":index["active"],
                    "shape":list(x.shape),"tensor_sha256":index["tensor_sha256"]})


def main(root, sha):
    import datasets
    import torch
    torch.set_num_threads(2)
    out = root/"results"/"distill-projection"
    options = ("native-340-b32-median","native-768-b8-median","native-340-b8-median","retrieval-160-b5-median")
    result = {"candidate":sha,"source":"native train_epoch, official full_sft dense student and full_sft MoE teacher",
              "settings":"bfloat16 autocast student, fp32 teacher, AdamW, fixed weights at lr=0; one position capture and two warmups, then five measured complete steps per process; two rounds in reversed variant order",
              "performance":{}, "gradients":{}}
    official = read(root/"results"/"retrieval-checkpoints"/"native-trial.json")["official_weight_sha256"]
    for name in ("full_sft_768.pth","full_sft_768_moe.pth"):
        with (root/"weights"/name).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==official[name]
    def execute(variant, shape, mode, path):
        cmd = [sys.executable,"-u",__file__,"child",str(root),sha,variant,shape,mode,str(path)]
        with (out/(path.stem+".log")).open("w",encoding="utf-8") as stream:
            code = subprocess.run(cmd, env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),
                                  stdout=stream,stderr=subprocess.STDOUT).returncode
        if code:
            log = (out/(path.stem+".log")).read_text(encoding="utf-8",errors="replace")
            if mode == "time" and "out of memory" in log.lower():
                return {"oom":True}
            raise RuntimeError(path.stem+"\n"+log[-2200:])
        return read(path)
    for which, order in enumerate((("before","after"),("after","before")),1):
        for shape in options if which==1 else reversed(options):
            logs = result["performance"].setdefault(shape, {"before":[],"after":[]})
            for variant in order:
                label = f"time-{shape}-{which}-{variant}-{sha[:8]}"
                values = execute(variant,shape,"time",out/(label+".json"))
                logs[variant].append(values)
                write(out/("benchmark-"+sha[:8]+".json"),result)
                print(label,values.get("peak_allocated_bytes"),values.get("elapsed_per_step_seconds"),flush=True)
    for shape in ("native-340-b8-median","retrieval-160-b5-median"):
        with TemporaryDirectory(dir=out) as tmp:
            tmp = Path(tmp)
            info = {v:execute(v,shape,"gradient",tmp/(v+".json")) for v in ("before","after")}
            a,b = [torch.load(tmp/(v+".pt"),weights_only=True,map_location="cpu") for v in ("before","after")]
            assert a.keys()==b.keys()
            err, denom, max_abs, count = 0.0,0.0,0.0,0
            for k in a:
                delta = a[k].double()-b[k].double()
                err += delta.square().sum().item()
                denom += a[k].double().square().sum().item()
                max_abs = max(max_abs,delta.abs().max().item())
                count += a[k].numel()
            info.update(relative_l2_error=(err/denom)**0.5,max_abs=max_abs,gradient_values=count,tensors=len(a))
            assert info["relative_l2_error"] < .02,info["relative_l2_error"]
            result["gradients"][shape] = info
        write(out/("benchmark-"+sha[:8]+".json"),result)
        print(shape,"gradient error",info["relative_l2_error"],flush=True)
    for shape,v in result["performance"].items():
        if all(not x.get("oom") for k in ("before","after") for x in v[k]):
            med = {k:statistics.median(i["elapsed_per_step_seconds"] for i in v[k]) for k in ("before","after")}
            peak = {k:max(i["peak_allocated_bytes"] for i in v[k]) for k in ("before","after")}
            v["peak_reduction_fraction"] = 1-peak["after"]/peak["before"]
            v["elapsed_reduction_fraction"] = 1-med["after"]/med["before"]
    write(out/("benchmark-"+sha[:8]+".json"),result)


if __name__=="__main__":
    if sys.argv[1]=="child":
        _,_,root,sha,variant,shape,mode,file = sys.argv
        child(Path(root).resolve(),sha,variant,shape,mode,Path(file))
    else:
        main(Path(sys.argv[1]).resolve(),sys.argv[2])
