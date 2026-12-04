"""Test first-call retention against the held public multi-turn examples and isolate final-answer supervision."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import Request,urlopen

import torch
from transformers import AutoTokenizer
import field_training as train
import replay

HERE=Path(__file__).resolve().parent
MANIFEST=json.loads((HERE/"official_first_calls.json").read_text(encoding="utf8"))


def fetch_holdout(cache):
    cache.mkdir(exist_ok=True)
    rows={}
    wanted=set(MANIFEST["ids"])
    for w in MANIFEST["ranges"]:
        dest=cache/f"{w['start']}.bin"
        for attempt in range(3):
            if dest.is_file():
                raw=dest.read_bytes()
                if hashlib.sha256(raw).hexdigest()==w["sha256"]:break
            req=Request(MANIFEST["data"]+f"?download=true&mm_first_call={w['start']}&attempt={attempt}",
                        headers={"Range":f"bytes={w['start']}-{w['end']}","User-Agent":"MiniMind public training-data evaluation"})
            try:
                with urlopen(req,timeout=50) as resp:
                    assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {w['start']}-{w['end']}/{MANIFEST['size']}"
                    raw=resp.read(w["end"]-w["start"]+2)
                assert hashlib.sha256(raw).hexdigest()==w["sha256"]
                dest.write_bytes(raw)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(1+attempt)
        for ln in raw.split(b"\n")[1:-1]:
            digest=hashlib.sha256(ln).hexdigest()
            if digest in wanted:rows[digest]=json.loads(ln)["conversations"]
    assert set(rows)==wanted and len(rows)==32
    return [(i,rows[i]) for i in MANIFEST["ids"]]


def call(value):
    f=value.get("function") or value
    args=f.get("arguments")
    if isinstance(args,str):args=json.loads(args)
    return f.get("name"),args


def normal(s):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",str(s)).casefold())


def eq(actual,expected):
    if actual is None:return False
    if actual[0]!=expected[0] or not isinstance(actual[1],dict):return False
    if expected[0]=="random_number":return actual[1]==expected[1]
    a,b=actual[1],expected[1]
    return (normal(a.get("location",""))==normal(b.get("location",""))
            and str(a.get("unit","celsius")).lower()==str(b.get("unit","celsius")).lower())


@torch.inference_mode()
def check_official(model,tok,rows):
    prompts=[]
    buckets=defaultdict(list)
    for uid,ms in rows:
        tools=json.loads(ms[0]["tools"]) if isinstance(ms[0]["tools"],str) else ms[0]["tools"]
        ops=json.loads(ms[2]["tool_calls"]) if isinstance(ms[2]["tool_calls"],str) else ms[2]["tool_calls"]
        assert len(ops)==1
        expected=call(ops[0])
        ids=tok.apply_chat_template(ms[:2],tools=tools,tokenize=True,add_generation_prompt=True,open_thinking=False)
        prompts.append(dict(id=uid,expected=expected))
        buckets[len(ids)].append((len(prompts)-1,ids))
    for length,group in sorted(buckets.items()):
        for start in range(0,len(group),4):
            batch=group[start:start+4]
            x=torch.tensor([ids for _,ids in batch])
            y=model.generate(input_ids=x,max_new_tokens=96,do_sample=False,eos_token_id=tok.eos_token_id,logits_to_keep=1)
            for (i,_),tokens in zip(batch,y[:,length:].tolist()):
                ended=tok.eos_token_id in tokens
                if ended:tokens=tokens[:tokens.index(tok.eos_token_id)]
                text=tok.decode(tokens,skip_special_tokens=False)
                blocks=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.S)
                actual=None
                if blocks:
                    try:actual=call(json.loads(blocks[0]))
                    except (ValueError,TypeError,AttributeError):pass
                row=prompts[i]
                row.update(actual=actual,ended=ended,block_count=len(blocks),answer=text,correct=eq(actual,row["expected"]))
    totals=Counter()
    for row in prompts:
        totals[row["expected"][0]+"_n"]+=1
        totals[row["expected"][0]+"_correct"]+=row["correct"]
    print("official first-call score",dict(totals),flush=True)
    return dict(totals=totals,rows=prompts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("released","balanced","final_only"))
    parser.add_argument("seed",type=int)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    held=fetch_holdout(args.weights/"official-call-holdout")
    native_evaluate=train.evaluate
    def evaluate(model,tok):
        result=native_evaluate(model,tok)
        result["official_first"]=check_official(model,tok,held)
        return result
    train.evaluate=evaluate
    if args.arm=="released":
        tok=AutoTokenizer.from_pretrained(replay.ROOT/"model",local_files_only=True)
        obj=dict(arm=args.arm,evaluation=evaluate(train.model_for("student",args.weights).eval(),tok))
    else:
        obj=train.train(args.arm,args.seed,args.weights)
    args.output.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
