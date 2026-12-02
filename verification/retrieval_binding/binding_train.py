"""Run the native distillation CLI with a controlled change to one teacher position."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    temp.replace(path)


def annotated(base, metas):
    class WithFoil(base):
        def __getitem__(self, index):
            import torch
            inputs, labels = super().__getitem__(index)
            meta = metas[index]
            suffix = self.tokenizer.encode(meta["gold"], add_special_tokens=False) + [self.tokenizer.eos_token_id]
            actual = labels.tolist()
            starts = [j for j in range(1, len(actual)-len(suffix)+1) if actual[j:j+len(suffix)] == suffix]
            assert len(starts) == 1
            marker = torch.full_like(labels, -1)
            if meta["foil"] is not None:
                other = self.tokenizer.encode(meta["foil"], add_special_tokens=False) + [self.tokenizer.eos_token_id]
                first = next(i for i, (a,b) in enumerate(zip(suffix,other)) if a != b)
                position = starts[0] + first
                assert int(labels[position]) == suffix[first] and torch.equal(inputs[position:position+1],labels[position:position+1])
                marker[position] = other[first]
            return inputs, labels, marker, index
    return WithFoil


def teacher_treatment(native, student, teacher, gold, foil, example, temperature):
    import torch
    mode = os.environ["BIND_ARM"]
    pick = (foil >= 0).nonzero(as_tuple=True)[0]
    rows = []
    changed = teacher
    if len(pick):
        g, f = gold[pick], foil[pick]
        assert torch.all(g != f)
        with torch.no_grad():
            original = teacher[pick].float()
            prob = (original / temperature).softmax(-1)
            student_prob = (student[pick].detach().float() / temperature).softmax(-1)
            i = torch.arange(len(pick), device=g.device)
            high, low = torch.maximum(original[i,g], original[i,f]), torch.minimum(original[i,g], original[i,f])
            if mode in ("aligned","reversed","reference","wrong_reference"):
                changed = teacher.clone()
                if mode in ("aligned","reversed"):
                    values=(high,low) if mode == "aligned" else (low,high)
                    changed[pick,g], changed[pick,f] = values
                    # A permutation preserves every order statistic and the full teacher entropy.
                    assert torch.equal(changed[pick].sort(dim=1).values, teacher[pick].sort(dim=1).values)
                else:
                    changed[pick] = -torch.inf
                    high, low = temperature*math.log(.9), temperature*math.log(.1)
                    values = (high,low) if mode == "reference" else (low,high)
                    changed[pick,g], changed[pick,f] = values
            after = (changed[pick].float()/temperature).softmax(-1)
            expected = torch.stack([prob[i,g],prob[i,f]],1)
            if mode in ("aligned","reversed"):
                expected = expected.sort(dim=1,descending=(mode=="aligned")).values
            elif mode in ("reference","wrong_reference"):
                expected = torch.tensor([.9,.1] if mode=="reference" else [.1,.9],device=g.device).expand(len(g),2)
            torch.testing.assert_close(torch.stack([after[i,g],after[i,f]],1),expected,rtol=2e-5,atol=2e-7)
            numbers = torch.stack([prob[i,g],prob[i,f],student_prob[i,g],student_prob[i,f],after[i,g],after[i,f]],1).tolist()
            rows = [dict(index=int(ix),gold_id=int(y),foil_id=int(z),teacher_gold=v[0],teacher_foil=v[1],student_gold=v[2],
                         student_foil=v[3],used_gold=v[4],used_foil=v[5]) for ix,y,z,v in
                    zip(example[pick].tolist(),g.tolist(),f.tolist(),numbers)]
    loss = native(student, changed, temperature=temperature)
    assert torch.isfinite(loss)
    with open(os.environ["BIND_TRACE"],"a",encoding="utf8") as f:
        f.write(json.dumps({"active_labels":len(gold),"choices":rows})+"\n")
    return loss


def step_child(tree, src, seed, instrument, argv):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from trainer import trainer_utils
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original_seed=trainer_utils.setup_seed
    trainer_utils.setup_seed=lambda n: original_seed(n+seed-42)
    path=tree/"trainer/train_distillation.py"
    code=path.read_text(encoding="utf8")
    env={"__name__":"__main__","__file__":str(path)}
    if instrument:
        metas=[json.loads(s) for s in (src/"train-meta.jsonl").read_text("utf8").splitlines()]
        env.update(annotated=annotated, metas=metas, teacher_treatment=teacher_treatment)
        def patch(needle, replacement):
            nonlocal code
            assert code.count(needle)==1, needle
            code=code.replace(needle,replacement)
        patch("from dataset.lm_dataset import SFTDataset","from dataset.lm_dataset import SFTDataset\nSFTDataset = annotated(SFTDataset, metas)")
        patch("for step, (input_ids, labels) in enumerate", "for step, (input_ids, labels, foil, example) in enumerate")
        patch("        input_ids = input_ids.to(args.device)", """        assert not supervised_logits
        with open(os.environ["BIND_LAYOUT"],"a",encoding="utf8") as proof:
            import hashlib,json
            h=hashlib.sha256(input_ids.numpy().tobytes()+labels.numpy().tobytes()+foil.numpy().tobytes()).hexdigest()
            proof.write(json.dumps([example.tolist(),h])+"\\n")
        foil = foil[:,1:].reshape(-1).to(args.device)
        example = example[:,None].expand(-1,labels.shape[1]-1).reshape(-1).to(args.device)
        input_ids = input_ids.to(args.device)""")
        patch("distill_loss = distillation_loss(student_logits[active], teacher_logits[active], temperature=temperature)",
              "distill_loss = teacher_treatment(distillation_loss, student_logits[active], teacher_logits[active], targets[active], foil[active], example[active], temperature)")
    sys.argv=[str(path),*argv]
    exec(compile(code,str(path),"exec"),env)


def native_weights_match(a,b):
    import torch
    left=torch.load(a,map_location="cpu",weights_only=True)
    right=torch.load(b,map_location="cpu",weights_only=True)
    assert set(left)==set(right)
    assert all(torch.equal(left[k],right[k]) for k in left), (a,b)
    return len(left)


def run(root, tree, study):
    import psutil
    import time
    import torch
    torch.set_num_threads(2)
    inputs=study/"inputs"
    plan=read(inputs/"plan.json")
    for n,sha in plan["inputs"].items():
        assert digest(inputs/n)==sha
    candidate=tree/"trainer/train_distillation.py"
    raw=candidate.read_bytes().replace(b"\r\n",b"\n")
    source_hash=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if (tree/".git").exists():
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],text=True).strip()==plan["trainer"]
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD:trainer/train_distillation.py"],text=True).strip()==source_hash
    else:
        import zipfile
        with zipfile.ZipFile(root/"sources"/("projection-"+plan["trainer"][:8]+".zip")) as archive:
            assert archive.comment.decode()==plan["trainer"] and archive.read("trainer/train_distillation.py").replace(b"\r\n",b"\n")==raw
    common=study/"native"
    for dest in (common/"out",common/"trainer",common/"model",study/"logs",study/"weights",study/"traces"): dest.mkdir(exist_ok=True,parents=True)
    for file in (tree/"model").glob("*.json"): shutil.copyfile(file,common/"model"/file.name)
    for name,expected in plan["official_weights"].items():
        file=root/"weights"/name
        assert digest(file)==expected
        dst=common/"out"/name
        if not dst.exists(): os.link(file,dst)
        assert dst.samefile(file)
    matrixfile=study/"training.json"
    signature={"plan_sha256":digest(inputs/"plan.json"),"script_sha256":digest(Path(__file__)),"native_trainer_blob":source_hash,
               "torch":str(torch.__version__),"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)}
    matrix=read(matrixfile) if matrixfile.exists() else {"signature":signature,"runs":{},"references":{}}
    assert signature==matrix["signature"]
    meta=[json.loads(s) for s in (inputs/"train-meta.jsonl").read_text("utf8").splitlines()]
    def execute(arm, seed, direct=False):
        tag=f"{arm}-{seed}"+("-direct" if direct else "")
        out=study/"weights"/tag
        out.mkdir(exist_ok=True)
        logs=study/"logs"
        trace,layout=(study/"traces"/(tag+ext) for ext in ("-teacher.jsonl","-layout.jsonl"))
        trace.write_bytes(b""); layout.write_bytes(b"")
        argv=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"child",str(tree),str(inputs),str(seed),str(int(not direct)),
              "--device","cuda","--dtype","bfloat16","--from_student_weight","full_sft","--from_teacher_weight","full_sft",
              "--student_use_moe","0","--teacher_use_moe","1","--epochs","1","--batch_size","5","--accumulation_steps","1",
              "--learning_rate","0.00002","--max_seq_len","192","--alpha","1" if arm=="ce" else "0.5","--temperature","1.5",
              "--num_workers","0","--log_interval","8","--save_interval","1000","--from_resume","0","--save_weight","trial",
              "--save_dir",str(out),"--data_path",str(inputs/"train.jsonl")]
        peak=0
        started=time.monotonic()
        with (logs/(tag+".log")).open("w",encoding="utf8") as f:
            child=subprocess.Popen(argv,cwd=common/"trainer",stdout=f,stderr=subprocess.STDOUT,
                env={**os.environ,"PYTHONPATH":str(tree),"BIND_ARM":arm,"BIND_TRACE":str(trace),"BIND_LAYOUT":str(layout),
                     "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","CUBLAS_WORKSPACE_CONFIG":":4096:8","TOKENIZERS_PARALLELISM":"false"})
            process=psutil.Process(child.pid)
            while child.poll() is None:
                try: peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess: pass
                time.sleep(.3)
        log=(logs/(tag+".log")).read_text("utf8",errors="replace")
        if child.returncode or "(40/40), loss:" not in log: raise RuntimeError(tag+"\n"+log[-3900:])
        weight=out/"trial_768.pth"
        rec={"weight":digest(weight),"updates":40,"logged_losses":[float(x) for x in re.findall(r"\), loss: ([0-9.]+)",log)],
             "seconds":round(time.monotonic()-started,2),"peak_rss_bytes":peak}
        if not direct:
            batches=[json.loads(l) for l in trace.read_text("utf8").splitlines()]
            layouts=[json.loads(l) for l in layout.read_text("utf8").splitlines()]
            choices=[r for b in batches for r in b["choices"]]
            assert len(batches)==len(layouts)==40 and sorted(r["index"] for r in choices)==[i for i,m in enumerate(meta) if m["foil"] is not None]
            assert sorted(i for ids,h in layouts for i in ids)==list(range(200))
            rec.update(active_labels=sum(b["active_labels"] for b in batches),choice_rows=len(choices),layout_sha256=digest(layout),trace_sha256=digest(trace))
        return rec
    previous=root/"results/teacher-selection/matrix.json"
    for seed in plan["training"]["seeds"]:
        for arm in plan["training"]["arms"]:
            tag=f"{arm}-{seed}"
            if tag not in matrix["runs"]:
                rec=execute(arm,seed)
                matrix["runs"][tag]=rec
                same=[r for k,r in matrix["runs"].items() if k.endswith("-"+str(seed))]
                assert len({r["layout_sha256"] for r in same})==len({r["active_labels"] for r in same})==1
                save(matrixfile,matrix)
                print("trained",tag,rec["choice_rows"],rec["active_labels"],rec["weight"][:12],flush=True)
            else:
                assert digest(study/"weights"/tag/"trial_768.pth")==matrix["runs"][tag]["weight"]
            if arm in ("ce","native") and tag not in matrix["references"]:
                oldtag=f"ranked-{'ce' if arm=='ce' else 'kd'}-s{seed}"
                if previous.is_file() and oldtag in read(previous)["runs"]:
                    old=root/"results/teacher-selection/weights"/oldtag/"trial_768.pth"
                    assert digest(old)==read(previous)["runs"][oldtag]["weight_sha256"]
                    source="previous official native training"
                else:
                    execute(arm,seed,True)
                    old=study/"weights"/(tag+"-direct")/"trial_768.pth"
                    source="direct native trainer"
                count=native_weights_match(study/"weights"/tag/"trial_768.pth",old)
                matrix["references"][tag]=dict(tensors_identical=count,reference_sha256=digest(old),source=source)
                save(matrixfile,matrix)
    assert len(matrix["runs"])==18 and len(matrix["references"])==6
    print("ALL TRAINING COMPLETE",len(matrix["runs"]),len(matrix["references"]),flush=True)


if __name__ == "__main__":
    if sys.argv[1]=="child":
        step_child(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),bool(int(sys.argv[5])),sys.argv[6:])
    else:
        run(*(Path(arg).resolve() for arg in sys.argv[1:4]))
