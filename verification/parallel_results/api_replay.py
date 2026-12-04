"""Send out-of-order results through MiniMind's loopback OpenAI API and inspect the model inputs."""
import argparse
import asyncio
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

import httpx
from openai import OpenAI
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
import uvicorn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
from verify_order import check

TOOL={"type":"function","function":{"name":"get_inventory","description":"Look up stock in a warehouse.",
      "parameters":{"type":"object","properties":{"warehouse":{"type":"string"}},"required":["warehouse"]}}}
IDS=("ref_e3","ref_a8")
KEYS=("West","East")
SHA="5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"


def get_api(label,path):
    spec=importlib.util.spec_from_file_location("native_service_"+label,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.device="cpu"
    return m


@contextmanager
def serving(app):
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="error",access_log=False))
    thr=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    thr.start()
    try:
        for _ in range(500):
            if server.started:break
            if not thr.is_alive():raise RuntimeError("loopback server exited")
            time.sleep(.01)
        assert server.started
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit=True
        thr.join(10)
        sock.close()
        assert not thr.is_alive()


async def history(lang,assignment,reverse):
    stock=dict(zip(KEYS,(41,23) if assignment else (23,41)))
    calls=[{"id":ident,"type":"function","function":{"name":"get_inventory","arguments":json.dumps({"warehouse":wh})}} for wh,ident in zip(KEYS,IDS)]
    gate=asyncio.Event()
    first="East" if reverse else "West"
    async def run_clocked(wh,ident):
        if wh!=first:
            await gate.wait()
        return {"role":"tool","tool_call_id":ident,"content":json.dumps({"available":stock[wh]})}
    tasks=[asyncio.create_task(run_clocked(wh,i)) for wh,i in zip(KEYS,IDS)]
    actual=[]
    for f in asyncio.as_completed(tasks):
        actual.append(await f)
        gate.set()
    assert [r["tool_call_id"] for r in actual]==list(IDS[::-1] if reverse else IDS)
    q=("请查询 West 和 East 的可用件数。最后只报 West 的数值。" if lang=="zh" else
       "Look up the available stock for both West and East. Report only the number for West.")
    return [{"role":"user","content":q},{"role":"assistant","content":"","tool_calls":calls},*actual],stock["West"]


def read_answer(client,messages,stream,max_tokens):
    result=client.chat.completions.create(model="minimind",messages=messages,tools=[TOOL],temperature=0,
                                          top_p=1,max_tokens=max_tokens,stream=stream)
    if not stream:
        item=result.choices[0]
        return item.message.content,item.finish_reason
    text=[]
    finish=None
    for chunk in result:
        for item in chunk.choices:
            if item.delta.content:text.append(item.delta.content)
            if item.finish_reason:finish=item.finish_reason
    return "".join(text),finish


def token_sha(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def exercise(label,path,model,tok,scratch,foreign=False):
    api=get_api(label,path)
    api.model=model
    api.tokenizer=tok
    original=model.generate
    recorded=[]
    def generate(*args,**kwargs):
        tokens=kwargs.get("input_ids",kwargs.get("inputs"))
        if tokens is None:tokens=args[0]
        recorded.append(token_sha(tokens[0].tolist()))
        return original(*args,**kwargs)
    model.generate=generate
    try:
        tests=[]
        with serving(api.app) as base, OpenAI(api_key="loopback",base_url=base,max_retries=0,timeout=90,
                                               http_client=httpx.Client(trust_env=False)) as client:
            from itertools import product
            for lang,assignment,reverse,stream in product(("zh","en"),(0,1),(0,1),(False,True)):
                if foreign and (lang,assignment)!=("zh",0):continue
                msgs,wanted=asyncio.run(history(lang,assignment,reverse))
                if reverse:
                    ordered=msgs[:2]+[msgs[3],msgs[2]]
                else:
                    ordered=list(msgs)
                def expected(ms):
                    return token_sha(tok.apply_chat_template(ms,tools=[TOOL],tokenize=True,add_generation_prompt=True,open_thinking=False))
                before=len(recorded)
                answer,finish=read_answer(client,msgs,stream,1 if foreign else 72)
                assert len(recorded)==before+1
                raw_sha=expected(msgs)
                correct_sha=expected(ordered)
                assert recorded[-1]==(correct_sha if label=="candidate" and not foreign else raw_sha)
                # Exact statements verified by a narrow field-and-warehouse pattern.
                recognized=re.search(r"(?:West 的可用件数是\s*|available stock for West is\s*)([0-9]+)",answer,re.I)
                actual=int(recognized[1]) if recognized else None
                tests.append(dict(language=lang,assignment=assignment,reverse=reverse,stream=stream,wanted=wanted,
                                  observed=actual,correct=actual==wanted,answer=answer,finish=finish,
                                  actual_input_sha=recorded[-1],arrival_order_input_sha=raw_sha,call_order_input_sha=correct_sha))
        return tests
    finally:
        model.generate=original


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weight",type=Path)
    ap.add_argument("baseline",type=Path)
    ap.add_argument("original_pr",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.weight.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==SHA
    model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8)).eval()
    model.load_state_dict(torch.load(args.weight,map_location="cpu",weights_only=True),strict=True)
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True)
    current=ROOT/"scripts/serve_openai_api.py"
    out={}
    for label,path in [("master",args.baseline),("prior981",args.original_pr),("candidate",current)]:
        out[label]=exercise(label,path,model,tok,args.out.parent)
        n=sum(r["correct"] for r in out[label])
        print(label,n,"of",len(out[label]),flush=True)
        assert len(out[label])==16
        assert n==(16 if label=="candidate" else 8)
        assert all(r["finish"]=="stop" for r in out[label])
    for a,b,c in zip(out["master"],out["prior981"],out["candidate"]):
        assert a["answer"]==b["answer"] and a["actual_input_sha"]==b["actual_input_sha"]
        if not a["reverse"]:assert a["answer"]==c["answer"]
    # A real foreign HF model gets its own renderer and its incoming chronology.
    foreign=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
                            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
                            head_dim=8,max_position_embeddings=1024)).eval()
    other=copy.deepcopy(tok)
    other.chat_template="{% for m in messages %}{{m.role}}:{{m.tool_call_id|default('')}}:{{m.content|default('',true)}}\\n{% endfor %}assistant:"
    out["foreign"]=exercise("candidate",current,foreign,other,args.out.parent,True)
    assert len(out["foreign"])==4
    assert len({r["actual_input_sha"] for r in out["foreign"]})==2
    out["permutation_histories"]=check(get_api("checks",current).order_tool_results)
    print("foreign",len(out["foreign"]),"history matrix",out["permutation_histories"])
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
