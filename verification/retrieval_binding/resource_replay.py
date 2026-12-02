"""Replay one aligned run and measure the Python worker behind the Windows venv launcher."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from binding_train import read, save, digest, native_weights_match, step_child


def main(root, tree, study):
    import psutil
    import torch
    torch.set_num_threads(2)
    inputs=study/"inputs"; out=study/"resources"; out.mkdir(exist_ok=True)
    tag="aligned-42"
    rec=read(study/"training.json")["runs"][tag]
    nativepath=study/"weights"/tag/"trial_768.pth"
    assert digest(nativepath)==rec["weight"]
    argv=["--device","cuda","--dtype","bfloat16","--from_student_weight","full_sft","--from_teacher_weight","full_sft",
          "--student_use_moe","0","--teacher_use_moe","1","--epochs","1","--batch_size","5","--accumulation_steps","1",
          "--learning_rate","0.00002","--max_seq_len","192","--alpha","0.5","--temperature","1.5","--num_workers","0",
          "--log_interval","8","--save_interval","1000","--from_resume","0","--save_weight","trial","--save_dir",str(out),"--data_path",str(inputs/"train.jsonl")]
    trace,layout=out/"teacher.jsonl",out/"layout.jsonl"
    trace.write_bytes(b"");layout.write_bytes(b"")
    env=dict(os.environ,PYTHONPATH=str(tree),BIND_ARM="aligned",BIND_TRACE=str(trace),BIND_LAYOUT=str(layout),OMP_NUM_THREADS="2",
             MKL_NUM_THREADS="2",CUBLAS_WORKSPACE_CONFIG=":4096:8",TOKENIZERS_PARALLELISM="false")
    peak=largest=0
    started=time.monotonic()
    with (out/"train.log").open("w",encoding="utf8") as log:
        worker=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve()),"child",str(tree),str(inputs),str(out),*argv],
                    cwd=study/"native/trainer",env=env,stdout=log,stderr=subprocess.STDOUT)
        proc=psutil.Process(worker.pid)
        while worker.poll() is None:
            try:
                mem=[]
                for q in [proc,*proc.children(recursive=True)]:
                    try: mem.append(q.memory_info().rss)
                    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                if mem: largest=max(largest,max(mem));peak=max(peak,sum(mem))
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            time.sleep(.2)
    log=(out/"train.log").read_text("utf8",errors="replace")
    if worker.returncode or "(40/40), loss:" not in log: raise RuntimeError(log[-2400:])
    n=native_weights_match(nativepath,out/"trial_768.pth")
    assert digest(trace)==rec["trace_sha256"] and digest(layout)==rec["layout_sha256"]
    assert largest>0.5*2**30 and peak>=largest
    result=dict(read(out/"device.json"),largest_python_working_set_bytes=largest,process_tree_working_set_bytes=peak,
                run=tag,updates=40,identical_parameter_tensors=n,teacher_trace_and_layout_identical=True,
                weight_sha256=digest(out/"trial_768.pth"),study_weight_sha256=rec["weight"],wall_seconds=round(time.monotonic()-started,2),
                note="The training-matrix peak_rss_bytes measures the polled launcher on Windows. This measurement includes its descendant that performed the fit.")
    save(study/"training-resource-replay.json",result)
    print(result,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="child":
        import torch
        torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        target=Path(sys.argv[4])/"device.json"
        step_child(Path(sys.argv[2]),Path(sys.argv[3]),42,True,sys.argv[5:])
        torch.cuda.synchronize()
        save(target,dict(device=torch.cuda.get_device_name(0),torch_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                                                   torch_reserved_peak_bytes=torch.cuda.max_memory_reserved()))
    else: main(*(Path(v).resolve() for v in sys.argv[1:4]))
