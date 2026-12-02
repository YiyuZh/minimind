"""Replay the MiniMind pretraining CLI with whole matched groups and ordinary text windows."""
import gc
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

from pretrain_plan import ARMS, PRE_SEEDS, PRETRAIN, WEIGHT
from sufficiency_plan import save, sha


def read(p):
    return json.loads(p.read_bytes())


def tdigest(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def setup(tree):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def preflight(root,tree,study,previous):
    setup(tree)
    import torch
    from dataset.lm_dataset import PretrainDataset
    from transformers import AutoTokenizer
    sys.path.insert(0,str(previous))
    from source_train import verify_tree
    verify_tree(tree,PRETRAIN,root/"sources/sufficiency-pretraining-3e158058.zip",
                ["trainer/train_pretrain.py","trainer/trainer_utils.py","dataset/lm_dataset.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"])
    inp=study/"pt-inputs";cfg=read(inp/"pretrain-plan.json");prior=root/"results/pretrain-context-study"
    for n,h in cfg["files"].items():assert sha(inp/n)==h
    assert sha(root/"weights/pretrain_768.pth")==cfg["official"]==WEIGHT
    assert sha(prior/"inputs/train.jsonl")==cfg["replay_sha"] and sha(prior/"confirmation/inputs/held.jsonl")==cfg["guard_sha"]
    ordinary=[hashlib.sha256(json.loads(l)["text"].encode()).hexdigest() for l in (prior/"inputs/train.jsonl").read_bytes().splitlines()]
    held=[hashlib.sha256(json.loads(l)["text"].encode()).hexdigest() for l in (prior/"confirmation/inputs/held.jsonl").read_bytes().splitlines()]
    assert len(set(ordinary))==192 and len(set(held))==144 and set(ordinary).isdisjoint(held)
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True);cfgfit=cfg["fit"]
    hists={};stats={}
    for arm in ARMS:
        data=PretrainDataset(str(inp/(arm+".jsonl")),tok,cfgfit["width"])
        source=[json.loads(l)["text"] for l in (inp/(arm+".jsonl")).read_bytes().splitlines()]
        groups=[];longest=total=0
        for g in range(96):
            ids=[]
            for i in range(g*8,g*8+8):
                x,y=data[i];full=[tok.bos_token_id,*tok.encode(source[i],add_special_tokens=False),tok.eos_token_id]
                assert len(full)<=cfgfit["width"] and x[:len(full)].tolist()==full
                targets=y[1:][y[1:]!=-100];assert targets.tolist()==full[1:]
                longest=max(longest,len(full));total+=len(targets);ids.extend(targets.tolist())
            groups.append(tdigest(torch.bincount(torch.tensor(ids),minlength=len(tok))))
        hists[arm]=groups
        stats[arm]=dict(groups=len(groups),target_tokens=total,longest=longest,group_histograms_sha256=hashlib.sha256("".join(groups).encode()).hexdigest())
    assert hists[ARMS[0]]==hists[ARMS[1]]==hists[ARMS[2]]
    save(study/"pretraining/layout.json",{"native":PRETRAIN,"replay_disjoint":True,"ordinary_train":192,"natural_guard":144,
         "plan":sha(inp/"pretrain-plan.json"),"driver":sha(Path(__file__)),"arms":stats})
    print("pretraining native-token preflight",stats,flush=True)


def one(root,tree,study,arm,seed):
    setup(tree)
    import psutil
    import torch
    from dataset import lm_dataset
    from torch.utils import data
    native_ds=lm_dataset.PretrainDataset;native_loader=data.DataLoader
    cfg=read(study/"pt-inputs/pretrain-plan.json");w=cfg["fit"]["width"]
    natural=root/"results/pretrain-context-study/inputs/train.jsonl"
    dest=study/"pretraining"/"trials"/f"{arm}-{seed}";dest.mkdir(exist_ok=True,parents=True)
    steps=[]
    class MatchedGroups(data.Dataset):
        def __init__(self,data_path,tokenizer,max_length,rotate_windows=False):
            assert max_length==w and not rotate_windows
            self.tok=tokenizer
            self.facts=native_ds(data_path,tokenizer,w)
            self.ordinary=native_ds(str(natural),tokenizer,w,rotate_windows=True)
            assert len(self.facts)==768 and len(self.ordinary)==192
        def set_epoch(self,epoch):
            self.epoch=epoch;self.facts.set_epoch(epoch);self.ordinary.set_epoch(epoch)
        def __len__(self):
            return 96
        def __getitem__(self,g):
            natural_ids=[(2*g+self.epoch*31+j)%192 for j in (0,1)]
            pieces=[self.facts[i] for i in range(8*g,8*g+8)]+[self.ordinary[i] for i in natural_ids]
            x=torch.stack([p[0] for p in pieces]);y=torch.stack([p[1] for p in pieces]);active=y[:,1:];gold=active[active!=-100]
            assert x.shape==y.shape==(10,w)
            steps.append(dict(epoch=self.epoch,group=int(g),ordinary=natural_ids,labels=len(gold),ends=int(gold.eq(self.tok.eos_token_id).sum()),
                              histogram_sha256=tdigest(torch.bincount(gold,minlength=len(self.tok))),input_sha256=tdigest(x)))
            return x,y
    def loader(*a,**kw):
        assert kw["num_workers"]==0
        return native_loader(*a,collate_fn=lambda items:items[0],**kw)
    old_adam=torch.optim.AdamW.__init__
    optimizer_steps=[]
    def track_init(opt,*a,**kw):
        old_adam(opt,*a,**kw)
        def observe(optimizer,_args,_kwargs):
            assert len(steps)==len(optimizer_steps)+1
            rate=optimizer.param_groups[0]["lr"];steps[-1]["lr"]=rate;optimizer_steps.append(rate)
        opt.register_step_post_hook(observe)
    start=time.monotonic();start_dir=Path.cwd();old_argv=sys.argv[:]
    scratch=study/"pretraining/scratch";scratch.mkdir(exist_ok=True)
    lm_dataset.PretrainDataset=MatchedGroups;data.DataLoader=loader;torch.optim.AdamW.__init__=track_init
    torch.cuda.reset_peak_memory_stats()
    try:
        with tempfile.TemporaryDirectory(dir=scratch,prefix="native-") as dirname:
            tmp=Path(dirname).resolve();assert tmp.parent==scratch.resolve()
            for name in ("model","trainer","out"):(tmp/name).mkdir()
            for f in (tree/"model").glob("*.json"):shutil.copyfile(f,tmp/"model"/f.name)
            try:os.link(root/"weights/pretrain_768.pth",tmp/"out/pretrain_768.pth")
            except OSError:shutil.copyfile(root/"weights/pretrain_768.pth",tmp/"out/pretrain_768.pth")
            os.chdir(tmp/"trainer");script=tree/"trainer/train_pretrain.py"
            sys.argv=[str(script),"--save_weight","balanced_study","--save_dir",str(dest),"--from_weight","pretrain",
                      "--from_resume","0","--data_path",str(study/"pt-inputs"/(arm+".jsonl")),"--seed",str(seed),
                      "--epochs","3","--batch_size","1","--max_seq_len",str(w),"--accumulation_steps","1",
                      "--learning_rate",str(cfg["fit"]["learning_rate"]),"--warmup_ratio","0.05","--num_workers","0",
                      "--dtype","bfloat16","--device","cuda","--log_interval","48","--save_interval","100000"]
            try:runpy.run_path(str(script),run_name="__main__")
            finally:os.chdir(start_dir)
    finally:
        lm_dataset.PretrainDataset=native_ds;data.DataLoader=native_loader;torch.optim.AdamW.__init__=old_adam;sys.argv=old_argv
    assert len(optimizer_steps)==len(steps)==288
    for epoch in range(3):
        part=steps[epoch*96:epoch*96+96]
        assert sorted(v["group"] for v in part)==list(range(96))
        assert sorted(i for v in part for i in v["ordinary"])==list(range(192))
    trace=dest/"steps.json";save(trace,steps)
    result=dict(arm=arm,seed=seed,weight=sha(dest/"balanced_study_768.pth"),trace=sha(trace),updates=len(steps),
                labels=sum(v["labels"] for v in steps),seconds=round(time.monotonic()-start,2),
                peak_worker_rss_bytes=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    save(dest/"result.json",result);print("NATIVE FIT",arm,seed,result["labels"],result["seconds"],flush=True)


def main(root,tree,previous,study):
    area=study/"pretraining";area.mkdir(exist_ok=True)
    preflight(root,tree,study,previous)
    sig=dict(plan=sha(study/"pt-inputs/pretrain-plan.json"),driver=sha(Path(__file__)),layout=sha(area/"layout.json"),native=PRETRAIN)
    p=area/"training.json";record=read(p) if p.is_file() else {"signature":sig,"fits":{}}
    assert record["signature"]==sig
    for seed in PRE_SEEDS:
        reference=None
        for arm in ARMS:
            tag=f"{arm}-{seed}";dest=area/"trials"/tag
            if tag not in record["fits"]:
                cmd=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"--one",str(root),str(tree),str(study),arm,str(seed)]
                log=area/(tag+".log")
                with log.open("w",encoding="utf8") as stream:
                    r=subprocess.run(cmd,cwd=study,stdout=stream,stderr=subprocess.STDOUT)
                if r.returncode:raise RuntimeError(log.read_text("utf8",errors="replace")[-3000:])
                record["fits"][tag]=read(dest/"result.json")
            rec=record["fits"][tag];assert rec["weight"]==sha(dest/"balanced_study_768.pth") and rec["trace"]==sha(dest/"steps.json")
            steps=read(dest/"steps.json")
            controls=[(v["epoch"],v["group"],v["ordinary"],v["labels"],v["ends"],v["histogram_sha256"],v["lr"]) for v in steps]
            if reference is None:reference=controls
            else:assert reference==controls,tag
            save(p,record);print("pretrain",tag,rec["updates"],rec["labels"],flush=True)
    assert len(record["fits"])==9
    print("ALL NINE NATIVE PRETRAINING FITS COMPLETE",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--one":one(*(Path(x).resolve() for x in sys.argv[2:5]),sys.argv[5],int(sys.argv[6]))
    else:main(*(Path(x).resolve() for x in sys.argv[1:5]))
