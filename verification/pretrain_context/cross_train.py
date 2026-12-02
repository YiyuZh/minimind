"""Native optimizer and trainer CLI replay with equal-budget paired windows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

from cross_plan import REFERENCE, WEIGHT, dump

PLAN_SHA = "8d806e0df044d4098886ce9252950eff647f437551188014603a4902cd474246"


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.cpu().contiguous().numpy().astype("<i8",copy=False).tobytes()).hexdigest()


def combine(items):
    return hashlib.sha256(json.dumps(items,separators=(",",":")).encode()).hexdigest()


def train(args, study, plan):
    import datasets
    import torch
    import torch.utils.data
    import psutil
    sys.path.insert(0, str(args.tree))
    from dataset import lm_dataset
    native_ds = lm_dataset.PretrainDataset
    native_loader = torch.utils.data.DataLoader
    records = []
    native_widths = args.arm in ("fixed","mixed")
    trace = []

    class PairedDataset(torch.utils.data.Dataset):
        def __init__(self, data_path, tokenizer, max_length, rotate_windows):
            assert max_length == 400 and not rotate_windows
            self.tok = tokenizer
            self.epoch = 0
            self.native = {w:native_ds(data_path,tokenizer,w) for w in (296,340,384)} if native_widths else {}
            self.body = []
            sources = Path(data_path).read_text("utf-8").splitlines()
            for row, line in zip(plan["train"], sources, strict=True):
                text = json.loads(line)["text"]
                assert hashlib.sha256(text.encode()).hexdigest() == row["sha256"]
                ids = tokenizer.encode(text, add_special_tokens=False)
                assert len(ids)==row["length"] and set(ids).isdisjoint(tokenizer.all_special_ids)
                self.body.append(ids)

        def __len__(self):
            return len(self.body)//2

        def set_epoch(self, epoch):
            self.epoch = epoch

        def one(self, idx):
            meta, body = plan["train"][idx], self.body[idx]
            seq = [self.tok.bos_token_id,*body,self.tok.eos_token_id]
            long = meta["band"] in ("long","extended")
            if native_widths:
                width = 340
                if args.arm == "mixed" and long:
                    width = (296,384)[(idx + self.epoch) % 2]
                x,y = self.native[width][idx]
                real = seq[:width]
                assert x.tolist()==real+[self.tok.pad_token_id]*(width-len(real))
                assert y.tolist()==real+[-100]*(width-len(real))
                xs,ys = x.tolist(),y.tolist()
                reference = list(range(1,len(real)))
            elif meta["band"] == "short":
                xs,ys = list(seq),list(seq)
                reference = list(range(1,len(seq)))
            else:
                width = (376,384,400)[int(meta["sha256"],16)%3] if long else len(seq)
                core = seq[:width]
                reference = list(range(66,width))
                oldest = core[1:65]
                if args.arm == "donor_context":
                    oldest = self.body[idx^1][:64]
                if args.arm == "short_context":
                    oldest = []
                xs = [seq[0],*oldest,*core[65:]]
                ys = [-100]*(len(xs)-len(reference)) + core[66:]
            samples = torch.tensor(xs + [self.tok.pad_token_id]*(400-len(xs)), dtype=torch.long)
            labels = torch.tensor(ys + [-100]*(400-len(ys)), dtype=torch.long)
            selected = labels[1:][labels[1:]!=-100]
            assert selected.tolist()==[seq[j] for j in reference] and samples.shape==labels.shape==(400,)
            records.append({"index":idx,"qualified":combine([idx,reference,selected.tolist()]),"input":tensor_sha(samples),
                "labels":tensor_sha(labels),"gold":tensor_sha(selected),"n":len(reference),
                "true_eos":int(len(seq)-1 in reference),"at350":int(labels[349].item()!=-100),
                "eos_at350":int(labels[349].item()==self.tok.eos_token_id)})
            return samples,labels

        def __getitem__(self, pair):
            a,b = self.one(2*pair),self.one(2*pair+1)
            return torch.stack((a[0],b[0])),torch.stack((a[1],b[1]))

    def flatten(batch):
        xs,ys=zip(*batch)
        return torch.cat(xs),torch.cat(ys)

    def pair_loader(*params, **kw):
        assert kw["num_workers"]==0
        return native_loader(*params,collate_fn=flatten,**kw)

    official = args.root / "weights/pretrain_768.pth"
    assert file_sha(official) == WEIGHT
    dest = study / "trials" / (args.arm+"-"+str(args.seed))
    dest.mkdir(parents=True,exist_ok=True)
    initial = Path.cwd()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lm_dataset.PretrainDataset = PairedDataset
    torch.utils.data.DataLoader = pair_loader
    begun = time.monotonic()
    scratch = study/"scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as name:
        tmp=Path(name)
        for d in ("model","out","trainer"):
            (tmp/d).mkdir()
        for f in (args.tree/"model").glob("*.json"):
            shutil.copyfile(f,tmp/"model"/f.name)
        try:
            os.link(official,tmp/"out/pretrain_768.pth")
        except OSError:
            shutil.copyfile(official,tmp/"out/pretrain_768.pth")
        os.chdir(tmp/"trainer")
        script = args.tree/"trainer/train_pretrain.py"
        sys.argv=[str(script),"--save_weight","step","--save_dir",str(dest),"--from_weight","pretrain",
                  "--from_resume","0","--data_path",str(study/"inputs/train.jsonl"),"--seed",str(args.seed),
                  "--epochs","2","--batch_size","4","--accumulation_steps","1","--max_seq_len","400",
                  "--learning_rate","1e-5","--num_workers","0","--dtype","bfloat16","--device","cuda",
                  "--save_interval","100000","--log_interval","8"]
        try:
            runpy.run_path(str(script),run_name="__main__")
        finally:
            os.chdir(initial)
    assert len(records)==384
    for offset in (0,192):
        assert sorted(r["index"] for r in records[offset:offset+192])==list(range(192))
    for i in range(0,384,8):
        batch=records[i:i+8]
        trace.append({"order":combine([r["index"] for r in batch]), "qualified":combine([r["qualified"] for r in batch]),
                      "gold":combine([r["gold"] for r in batch]),"input_and_labels":combine([[r["input"],r["labels"]] for r in batch]),
                      **{k:sum(r[k] for r in batch) for k in ("n","true_eos","at350","eos_at350")}})
    result={"arm":args.arm,"seed":args.seed,"sha256":file_sha(dest/"step_768.pth"),"batches":trace,
            "duration_seconds":round(time.monotonic()-begun,3),"peak_cuda_allocated":torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved":torch.cuda.max_memory_reserved(),"peak_process_rss":getattr(psutil.Process().memory_info(),"peak_wset",None)}
    dump(dest/"result.json",result)
    print(args.arm,args.seed,result["duration_seconds"], flush=True)


def main(args):
    study=args.root/"results/pretrain-context-study"
    pf=study/"inputs/plan.json"
    assert file_sha(pf)==PLAN_SHA
    plan=json.loads(pf.read_bytes())
    assert plan["reference"]==REFERENCE
    assert all(file_sha(study/"inputs"/(k+".jsonl"))==v for k,v in plan["files"].items())
    if args.arm:
        train(args,study,plan)
        return
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",HF_HUB_OFFLINE="1",
             TOKENIZERS_PARALLELISM="false",PYTHONIOENCODING="utf-8")
    metadata={"plan_sha256":PLAN_SHA,"runner_sha256":file_sha(Path(__file__)),"reference":REFERENCE,"official":WEIGHT}
    stamp=study/"training-config.json"
    if stamp.exists():
        assert json.loads(stamp.read_bytes())==metadata
    else:
        dump(stamp,metadata)
    trials={}
    for seed in plan["seeds"]:
        block={}
        for arm in plan["arms"]:
            name=arm+"-"+str(seed)
            work=study/"trials"/name
            work.mkdir(parents=True,exist_ok=True)
            if not (work/"result.json").is_file():
                with (work/"train.log").open("w",encoding="utf8") as f:
                    p=subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(args.root),str(args.tree),
                                      "--arm",arm,"--seed",str(seed)],stdout=f,stderr=subprocess.STDOUT,env=env)
                if p.returncode:
                    raise RuntimeError((work/"train.log").read_text("utf8",errors="replace")[-2600:])
            result=json.loads((work/"result.json").read_bytes())
            assert result["sha256"]==file_sha(work/"step_768.pth")
            block[arm]=result["batches"]
            trials[name]=result
            print(name,"verified",result["duration_seconds"],flush=True)
        for i in range(48):
            assert len({a[i]["order"] for a in block.values()})==1
            assert block["fixed"][i]["n"]==block["mixed"][i]["n"]
            assert block["fixed"][i]["true_eos"]==block["mixed"][i]["true_eos"]
            for key in ("n","qualified","gold","true_eos"):
                assert len({block[a][i][key] for a in ("short_context","long_context","donor_context")})==1
        assert sum(b["at350"] for b in block["fixed"])==sum(b["at350"] for b in block["short_context"])==0
        assert sum(b["at350"] for b in block["mixed"])==96
    dump(study/"matrix.json",{**metadata,"each_batch_budget_and_order_verified":True,
                               "matched_source_positions_and_gold_ids_verified":True,"trials":trials})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=lambda x:Path(x).resolve())
    p.add_argument("tree",type=lambda x:Path(x).resolve())
    p.add_argument("--arm")
    p.add_argument("--seed",type=int)
    main(p.parse_args())
