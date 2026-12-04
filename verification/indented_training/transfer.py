"""Paired native KD with the default thinking augmentation. Score new field names without executing generated code."""
import argparse
import ast
from collections import defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import census
import train
import torch
from transformers import AutoTokenizer
from trainer import train_distillation as trainer

TRAIN_KEYS=("price","stock","rating","weight","width","height","color","region","status","owner","title","author","score","year","month","count")
HELD_KEYS=("tax","rank","volume","unit","currency","origin","vendor","quota")
SYSTEM={"role":"system","content":"Complete the Python function body. Use four spaces to indent it. Return code only."}
WIDTH=160
SEEDS=(42,73,107)


def examples(held_out):
    keys=HELD_KEYS if held_out else TRAIN_KEYS
    for i,key in enumerate(keys):
        for lang in ("en","zh"):
            variable=("record","row","item","entry")[(i+(lang=="zh"))%4]
            if held_out:
                question=(f"Read the {key!r} field from the mapping and return it." if lang=="en"
                          else f"从字典中取出字段 {key!r} 的值并返回。")
            else:
                question=(f"Return the value at key {key!r}." if lang=="en" else f"返回字典里键 {key!r} 的值。")
            prompt=f"def lookup({variable}):\n    \"\"\"{question}\"\"\"\n"
            ans=f'    return {variable}["{key}"]'
            yield {"key":key,"var":variable,"lang":lang,"answer":ans,"messages":[SYSTEM,{"role":"user","content":prompt}]}


def correct_body(text,key,var):
    try:
        tree=ast.parse("def lookup("+var+"):\n"+text.rstrip()+"\n")
    except (ValueError,SyntaxError):
        return False
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or len(tree.body[0].body)!=1:
        return False
    ret=tree.body[0].body[0]
    return (isinstance(ret,ast.Return) and isinstance(ret.value,ast.Subscript) and
            isinstance(ret.value.value,ast.Name) and ret.value.value.id==var and
            isinstance(ret.value.slice,ast.Constant) and ret.value.slice.value==key)


@torch.inference_mode()
def score(model,tok):
    model.eval()
    rows=[]
    questions=list(examples(True))
    groups=defaultdict(list)
    for row in questions:
        closed=tok.apply_chat_template(row["messages"],tokenize=False,add_generation_prompt=True,open_thinking=False)
        for style,prefix in (("native",closed),("bare",census.fixed.post_processing_chat(closed,remove_empty_think=True))):
            context=tok(prefix,add_special_tokens=False).input_ids
            target=tok(row["answer"]+tok.eos_token+"\n",add_special_tokens=False).input_ids
            data=dict(key=row["key"],lang=row["lang"],var=row["var"],style=style)
            groups[len(context)].append((context,target,data))
    for length,group in groups.items():
        for offset in range(0,len(group),4):
            batch=group[offset:offset+4]
            sequences=[c+t for c,t,_ in batch]
            width=max(map(len,sequences))
            x=torch.tensor([s+[tok.pad_token_id]*(width-len(s)) for s in sequences])
            result=model(x).logits
            prompts=torch.tensor([c for c,_,_ in batch])
            generated=model.generate(input_ids=prompts,max_new_tokens=36,do_sample=False,eos_token_id=tok.eos_token_id,logits_to_keep=1)
            for i,(c,t,data) in enumerate(batch):
                logits=result[i,length-1:length+len(t)-1,:].float()
                data["nll_sum"]=float(torch.nn.functional.cross_entropy(logits,torch.tensor(t),reduction="sum"))
                data["target_count"]=len(t)
                predicted=generated[i,length:].tolist()
                ended=tok.eos_token_id in predicted
                if ended:predicted=predicted[:predicted.index(tok.eos_token_id)]
                output=tok.decode(predicted,skip_special_tokens=False)
                data.update(text=output,ended=ended,correct=ended and correct_body(output,data["key"],data["var"]),
                            starts_four=output.startswith("    return "))
                rows.append(data)
    totals={}
    for style in ("native","bare"):
        group=[r for r in rows if r["style"]==style]
        totals[style]=dict(n=len(group),valid_returns=sum(r["correct"] for r in group),
                           four_space_returns=sum(r["starts_four"] for r in group),
                           nll=sum(r["nll_sum"] for r in group)/sum(r["target_count"] for r in group))
    return dict(totals=totals,rows=rows)


def run_arm(arm,seed,path,weights,tok):
    mod=census.original if arm=="old" else census.fixed
    ds=census.sized(mod,path,tok,"sft",WIDTH)
    inputs=[]
    for i in range(len(ds)):
        random.seed(seed*1000+i)
        x,y=ds[i]
        assert x[-1].item()==tok.pad_token_id
        inputs.append((x,y))
    trainer.setup_seed(seed)
    model=train.model_for("student",weights).train()
    teacher=train.model_for("teacher",weights).eval().requires_grad_(False)
    trainer.model=model
    trainer.optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    trainer.autocast_ctx=nullcontext()
    trainer.scaler=torch.amp.GradScaler("cpu",enabled=False)
    trainer.is_main_process=lambda:False
    trainer.args=SimpleNamespace(device="cpu",epochs=1,learning_rate=1e-5,warmup_ratio=0,
                                 accumulation_steps=1,grad_clip=1.0,log_interval=1000,save_interval=1000)
    order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed)).tolist()*2
    batches=[torch.utils.data.default_collate([inputs[i] for i in order[pos:pos+4]]) for pos in range(0,len(order),4)]
    metrics=dict(arm=arm,seed=seed,nonempty_rows=sum(y.ne(-100).any().item() for x,y in inputs),
                 rows=len(ds),labelled_tokens=sum(y[:,1:].ne(-100).sum().item() for x,y in batches),
                 padded_positions=sum(x.numel() for x,y in batches),optimizer_steps=len(batches))
    trainer.train_epoch(0,batches,len(batches),teacher,model.config,alpha=0.5,temperature=1.5)
    del teacher,trainer.optimizer
    metrics["held"]=score(model,tok)
    del trainer.model,model
    gc.collect()
    print(arm,seed,metrics["held"]["totals"],flush=True)
    return metrics


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for fname,digest in train.WEIGHTS.values():
        with (args.weights/fname).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    tok=AutoTokenizer.from_pretrained(census.ROOT/"model",local_files_only=True)
    released=train.model_for("student",args.weights).eval()
    result={"baseline":score(released,tok),"train_keys":TRAIN_KEYS,"held_keys":HELD_KEYS,"arms":[]}
    del released
    gc.collect()
    with tempfile.TemporaryDirectory() as temp:
        ds=census.rows_file(Path(temp)/"train.jsonl",[{"conversations":r["messages"]+[{"role":"assistant","content":r["answer"]}]} for r in examples(False)])
        for seed in SEEDS:
            pair=[run_arm(arm,seed,ds,args.weights,tok) for arm in ("old","fixed")]
            assert pair[0]["padded_positions"]==pair[1]["padded_positions"] and pair[1]["nonempty_rows"]==32
            result["arms"].extend(pair)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
