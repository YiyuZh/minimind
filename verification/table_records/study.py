"""Matched native distillation on public WikiSQL receipts. Evaluate both row orders, changed values and empty results."""
import argparse
import ast
from collections import Counter,defaultdict
from contextlib import nullcontext
from decimal import Decimal
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import datasets
import torch
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset
from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
from trainer import train_distillation as trainer
import examples
import prepare

WEIGHTS={"student":("full_sft_768.pth","5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"),
         "teacher":("full_sft_768_moe.pth","a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1")}
WIDTH=480
RATE=1e-5
BATCH=4
TWO=["original-first","original-second","swapped-first","swapped-second"]


def original_matcher():
    path=ROOT/"trainer/train_agent.py"
    node=next(n for n in ast.parse(path.read_text(encoding="utf8")).body if isinstance(n,ast.FunctionDef) and n.name=="validate_gt_in_text")
    scope={"re":re}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),scope)
    return scope["validate_gt_in_text"]


GT=original_matcher()


def model_for(role,weights):
    name,_=WEIGHTS[role]
    model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=role=="teacher"))
    model.load_state_dict(torch.load(weights/name,map_location="cpu",weights_only=True,mmap=True),strict=True)
    return model


def make_examples(ds,seed):
    result=[]
    for i in range(len(ds)):
        random.seed(seed*1000+i)
        result.append(ds[i])
    return result


def build_data(rows,tok,seed,work):
    data={};baselines={}
    for arm in ("first","balanced"):
        path=work/(arm+".jsonl")
        path.write_text("".join(json.dumps(v,ensure_ascii=False)+"\n" for v in examples.train_examples(rows,arm)),encoding="utf8")
        ds=SFTDataset(str(path),tok,max_length=WIDTH)
        orig=SFTDataset(str(path),tok,max_length=340)
        data[arm]=make_examples(ds,seed)
        baselines[arm]=make_examples(orig,seed)
        complete=0
        for i,(x,y) in enumerate(data[arm]):
            assert x[-1].item()==tok.pad_token_id
            valid=y[y!=-100].tolist()
            assert valid.count(tok.eos_token_id)==2
            target="NONE" if rows[i]["absent"] else str(rows[i]["value"])
            assert tok.decode(valid,skip_special_tokens=False).endswith(target+tok.eos_token+"\n")
            short=baselines[arm][i][1]
            complete+=tok.decode(short[short!=-100].tolist(),skip_special_tokens=False).endswith(target+tok.eos_token+"\n")
        baselines[arm]=complete
    for l,r in zip(data["first"],data["balanced"]):
        assert torch.equal(l[1][l[1]!=-100],r[1][r[1]!=-100])
        assert l[0].ne(tok.pad_token_id).sum()==r[0].ne(tok.pad_token_id).sum()
    changed=sum(not torch.equal(a[0],b[0]) for a,b in zip(data["first"],data["balanced"]))
    assert len(rows)==64 and changed==24
    return data,baselines


def numeric(text):
    s=text.strip()
    if not re.fullmatch(r"(?:0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)(?:\.0+)?",s):return None
    return int(Decimal(s.replace(",","")))


def first_call(text):
    blocks=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.S)
    if len(blocks)!=1:return False
    try:
        call=json.loads(blocks[0])
        if not isinstance(call,dict):return False
        args=call.get("arguments")
        if isinstance(args,str):args=json.loads(args)
        return call.get("name")=="read_rows" and args=={}
    except (ValueError,TypeError):return False


@torch.inference_mode()
def evaluate(model,tok,rows):
    model.eval()
    buckets=defaultdict(list);results={}
    for r in rows:
        results[r["index"]]={}
        for tag,history,want,decoy in examples.test_examples(r):
            prompt=tok.apply_chat_template(history,tools=examples.TOOLS,add_generation_prompt=True,open_thinking=False,tokenize=True)
            buckets[len(prompt)].append((r["index"],tag,prompt,want,decoy))
    for length,group in sorted(buckets.items()):
        for offset in range(0,len(group),4):
            pack=group[offset:offset+4]
            x=torch.tensor([p for _,_,p,_,_ in pack])
            output=model.generate(input_ids=x,max_new_tokens=64,do_sample=False,eos_token_id=tok.eos_token_id,logits_to_keep=1)
            for (index,tag,p,want,decoy),ids in zip(pack,output[:,length:].tolist()):
                ended=tok.eos_token_id in ids
                if ended:ids=ids[:ids.index(tok.eos_token_id)]
                text=tok.decode(ids,skip_special_tokens=False)
                row=dict(wanted=want,decoy=decoy,text=text,ended=ended)
                if tag=="first-call":
                    row["right"]=ended and first_call(text)
                elif want is None:
                    row["right"]=ended and text.strip().casefold()=="none"
                else:
                    value=numeric(text)
                    row.update(right=ended and value==want,other_row=ended and value==decoy,
                               gt_component=bool(GT(text,[str(want)])),
                               both_values=bool(GT(text,[str(want)]) and GT(text,[str(decoy)])))
                results[index][tag]=row
    counts=Counter()
    for by_tag in results.values():
        for tag,row in by_tag.items():
            counts[tag]+=row["right"]
        counts["both_original_orders"]+=all(by_tag[k]["right"] for k in TWO[:2])
        counts["both_swapped_orders"]+=all(by_tag[k]["right"] for k in TWO[2:])
        counts["all_four"]+=all(by_tag[k]["right"] for k in TWO)
        counts["both_filtered"]+=by_tag["filtered-original"]["right"] and by_tag["filtered-swapped"]["right"]
        for tag in TWO:
            for metric in ("right","other_row","gt_component","both_values"):
                counts["two_record_"+metric]+=by_tag[tag][metric]
    return dict(counts=dict(counts),rows=results)


def train_arm(arm,seed,inputs,rows,weights,tok,baseline):
    trainer.setup_seed(seed)
    student=model_for("student",weights).train()
    teacher=model_for("teacher",weights).eval().requires_grad_(False)
    trainer.model=student
    trainer.optimizer=torch.optim.AdamW(student.parameters(),lr=RATE)
    trainer.scaler=torch.amp.GradScaler("cpu",enabled=False)
    trainer.autocast_ctx=nullcontext()
    trainer.is_main_process=lambda:False
    trainer.args=SimpleNamespace(epochs=1,device="cpu",learning_rate=RATE,warmup_ratio=0,
                                 accumulation_steps=1,grad_clip=1.0,log_interval=1000,save_interval=1000)
    order=torch.randperm(len(inputs),generator=torch.Generator().manual_seed(seed)).tolist()*2
    batches=[torch.utils.data.default_collate([inputs[i] for i in order[k:k+BATCH]]) for k in range(0,len(order),BATCH)]
    result=dict(arm=arm,seed=seed,width=WIDTH,steps=len(batches),batch=BATCH,complete_final_labels_with_stock_width=baseline,
                labelled=sum(y[:,1:].ne(-100).sum().item() for x,y in batches),padded=sum(x.numel() for x,y in batches),
                active=sum(x.ne(tok.pad_token_id).sum().item() for x,y in batches))
    trainer.train_epoch(0,batches,len(batches),teacher,student.config,alpha=0.5,temperature=1.5)
    del teacher,trainer.optimizer
    result["held"]=evaluate(student,tok,rows)
    print(arm,seed,result["held"]["counts"],flush=True)
    del trainer.model,student
    gc.collect()
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for name,digest in WEIGHTS.values():
        with (args.weights/name).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    storage=args.weights/"wikisql-public"
    prepare.fetch(storage)
    selected=prepare.select(storage)
    manifest=prepare.manifest(selected)
    assert manifest==json.loads((HERE/"manifest.json").read_text(encoding="utf8"))
    result=dict(manifest_hash=manifest["selected_sha256"],seed=args.seed,arms=[])
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True)
    if args.seed==42:
        released=model_for("student",args.weights).eval()
        result["released"]=evaluate(released,tok,selected["test"])
        del released
        gc.collect()
    with tempfile.TemporaryDirectory() as td:
        data,short_counts=build_data(selected["train"],tok,args.seed,Path(td))
        for arm in ("first","balanced"):
            result["arms"].append(train_arm(arm,args.seed,data[arm],selected["test"],args.weights,tok,short_counts[arm]))
    assert all(result["arms"][0][k]==result["arms"][1][k] for k in ("labelled","padded","active"))
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
