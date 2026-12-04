"""One native update per objective, using authored examples separate from HumanEval."""
from contextlib import nullcontext
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import census as checks
import datasets
import torch
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
from model.model_lora import apply_lora
from trainer import train_full_sft,train_distillation,train_dpo,train_lora

WEIGHTS={"student":("full_sft_768.pth","5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"),
         "teacher":("full_sft_768_moe.pth","a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1")}
CASES=[("def row_count(rows):\n    \"\"\"Return the count of rows.\"\"\"\n","    return len(rows)","    return 0"),
       ("def stock_total(west, east):\n    \"\"\"Add the two inventory counts.\"\"\"\n","    return west + east","    return west - east")]


def model_for(role,root):
    filename,checksum=WEIGHTS[role]
    model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=role=="teacher"))
    model.load_state_dict(torch.load(root/filename,weights_only=True,map_location="cpu",mmap=True),strict=True)
    return model


def load_batches(mod,tok,root):
    sf=checks.rows_file(root/"train.jsonl",[dict(conversations=checks.conv(p,c)) for p,c,_ in CASES])
    dp=checks.rows_file(root/"dpo.jsonl",[dict(chosen=checks.conv(p,c),rejected=checks.conv(p,r)) for p,c,r in CASES])
    sft=checks.sized(mod,sf,tok,"sft",96)
    dpo=checks.sized(mod,dp,tok,"dpo",96)
    collate=torch.utils.data.default_collate
    return collate([checks.sample(sft,i,False) for i in range(2)]),collate([checks.sample(dpo,i,False) for i in range(2)])


@torch.inference_mode()
def held_training_logits(model,batch):
    x,y=batch
    model.eval()
    logits=model(x).logits[:,:-1]
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y[:,1:].reshape(-1)).item()
    model.train()
    return loss


class Recorder:
    def __init__(self):
        self.rows=[]
    def log(self,metrics):
        self.rows.append({k:float(v) if math.isfinite(float(v)) else str(v) for k,v in metrics.items()})


def evaluate(method,arm,data,gold,model_root):
    native={"sft":train_full_sft,"kd":train_distillation,"dpo":train_dpo,"lora":train_lora}[method]
    native.setup_seed(42)
    model=model_for("student",model_root).train()
    if method=="lora":
        apply_lora(model,rank=16)
        for name,param in model.named_parameters():
            param.requires_grad_("lora" in name)
    params=[p for p in model.parameters() if p.requires_grad]
    native.model=model
    native.optimizer=torch.optim.AdamW(params,lr=5e-5)
    native.autocast_ctx=nullcontext()
    native.scaler=torch.amp.GradScaler("cpu",enabled=False)
    native.is_main_process=lambda:False
    native.args=SimpleNamespace(epochs=1,device="cpu",learning_rate=5e-5,warmup_ratio=0,
                                accumulation_steps=1,grad_clip=1.0,log_interval=1,save_interval=1000)
    counts=[]
    def gradient(optimizer,*unused):
        squares=[p.grad.detach().norm().square() for p in model.parameters() if p.grad is not None]
        counts.append(torch.stack(squares).sum().sqrt().item())
    hook=native.optimizer.register_step_pre_hook(gradient)
    log=Recorder()
    nll_before=held_training_logits(model,gold)
    sf,dp=data
    if method=="sft":
        native.train_epoch(0,[sf],1,wandb=log)
    elif method=="lora":
        native.train_epoch(0,[sf],1,params,wandb=log)
    elif method=="kd":
        teacher=model_for("teacher",model_root).eval().requires_grad_(False)
        native.train_epoch(0,[sf],1,teacher,model.config,wandb=log,alpha=0.5,temperature=1.5)
        del teacher
    else:
        ref=model_for("student",model_root).eval().requires_grad_(False)
        native.train_epoch(0,[dp],1,ref,model.config,wandb=log,beta=0.1)
        del ref
    hook.remove()
    nll_after=held_training_logits(model,gold)
    assert len(counts)==len(log.rows)==1
    assert math.isfinite(counts[0]) and (counts[0]==0 if arm=="old" else counts[0]>0)
    event=log.rows[0]
    if method in ("sft","lora"):
        assert (event["loss"]=="nan" if arm=="old" else math.isfinite(event["loss"]))
    if method=="kd":
        assert (event["loss"]==0 if arm=="old" else event["loss"]>0)
    if method=="dpo":
        assert abs(event["loss"]-math.log(2))<1e-5
    result=dict(arm=arm,method=method,gradient_norm_after_clipping=counts[0],native_log=event,
                same_training_bodies_nll=[nll_before,nll_after])
    if method=="dpo":
        result["targets"]=[dp["mask_"+side].sum().item() for side in ("chosen","rejected")]
    else:
        result["targets"]=sf[1][:,1:].ne(-100).sum().item()
    del native.optimizer,native.model,model
    gc.collect()
    print("pass",arm,method,result,flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for filename,digest in WEIGHTS.values():
        with (args.weights/filename).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    tok=AutoTokenizer.from_pretrained(checks.ROOT/"model",local_files_only=True)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        batches={arm:load_batches(mod,tok,root) for arm,mod in (("old",checks.original),("fixed",checks.fixed))}
        results=[evaluate(method,arm,batches[arm],batches["fixed"][0],args.weights) for method in ("sft","kd","dpo","lora") for arm in ("old","fixed")]
    args.output.write_text(json.dumps(dict(upstream=checks.BASE,weights=WEIGHTS,training_cases=CASES,results=results),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
