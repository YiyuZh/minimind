"""Compare native rewards for identical weather lookups and for correctly/incorrectly paired arithmetic answers."""
import argparse
import ast
from collections import Counter
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
from urllib.request import Request,urlopen

DATA="913a714cf00e7a36f6e71a807dadce034eafdf84"
FILES={"agent_rl.jsonl":"cb96bcc8096aecc5eccaab858f75d5ace1dc22da2302c2230457e29744a761ab",
       "agent_rl_math.jsonl":"5f2f6f8e90d8d5c698561b7540ec8b4bc8cb0a568e329cd4e7fc4d378ccd60cb"}


def obtain(root,name):
    p=root/name
    if not p.exists():
        url=f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{DATA}/{name}?download=true"
        with urlopen(Request(url,headers={"User-Agent":"MiniMind public agent reward check"}),timeout=90) as response:
            p.write_bytes(response.read())
    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==FILES[name]
    return p


def call_text(name,arguments):
    return "<tool_call>\n"+json.dumps(dict(name=name,arguments=arguments),ensure_ascii=False)+"\n</tool_call>"


def native_scores(agent,tools,gt,scenarios):
    # Each tuple holds the genuinely executed calls, their outcomes and the chosen final wording.
    turns=[calls+[final] for calls,outcomes,final in scenarios]
    kwargs=dict(device="cpu",turn_outputs_batch=turns,unfinished_batch=[False]*len(turns))
    if "tool_outcomes_batch" in inspect.signature(agent.calculate_rewards).parameters:
        kwargs["tool_outcomes_batch"]=[outcomes for _,outcomes,_ in scenarios]
    return agent.calculate_rewards([""],[x[-1] for x in turns],[gt],[tools],len(turns),**kwargs).tolist()


def weather(agent,dataset,standard):
    cities=ast.literal_eval(next(n.value for n in ast.parse(standard.read_text(encoding="utf8")).body
        if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id=="WEATHER_DATA" for k in n.targets)))
    bins=Counter();examples=[]
    for i in range(len(dataset)):
        sample=dataset[i];tools=sample["tools"] or [];gt=sample["gt"];q=sample["messages"][-1]["content"]
        names={t["function"]["name"] for t in tools}
        if "get_current_weather" not in names or len(gt)!=2:continue
        match=next(((city,vals) for city,vals in cities.items() if city.casefold() in q.casefold() and set(vals)==set(gt)),None)
        if match is None:continue
        city,(temp,condition)=match
        args={"location":city}
        one=agent.execute_tool("get_current_weather",args,names)
        two=agent.execute_tool("get_current_weather",args,names)
        assert one==two and temp in one.values() and condition in one.values(),(i,one)
        call=call_text("get_current_weather",args)
        answer=f"{city}的气温是{temp}，天气状况是{condition}。"
        a,b=native_scores(agent,tools,gt,[([call],[True],answer),([call,call],[True,True],answer)])
        bins[f"{a:.6f} -> {b:.6f}"]+=1
        if len(examples)<4:examples.append(dict(index=i,city=city,gt=gt,receipt=one,answer=answer,one_call=a,duplicate=b))
    return dict(count=sum(bins.values()),score_hist=dict(bins),examples=examples)


def expressions(agent,question):
    result=[]
    for s in re.findall(r"[0-9()（）+*/%^\-×÷− \t]+",question):
        expr=s.strip()
        if not expr or not re.search(r"[+\-*/%^×÷−]",expr):continue
        try:value=float(agent.safe_math_eval(expr))
        except (ValueError,TypeError,ZeroDivisionError,OverflowError,ArithmeticError):continue
        result.append((expr,value))
    return result


def arithmetic(agent,dataset):
    counts=Counter();examples=[];by_tasks=Counter()
    for i in range(len(dataset)):
        sample=dataset[i];gt=sample["gt"];tools=sample["tools"] or []
        if len(gt) not in (2,3):continue
        counts["public_multiple_targets"]+=1
        q=sample["messages"][-1]["content"];names={t["function"]["name"] for t in tools}
        if "calculate_math" not in names:continue
        pairs=expressions(agent,q)
        if len(pairs)!=len(gt):continue
        vals=[float(g) for g in gt]
        if len(set(vals))!=len(vals):continue
        if not all(math.isclose(v,n,rel_tol=0,abs_tol=1e-7) for (_,v),n in zip(pairs,vals)):continue
        count=len(gt);by_tasks[str(count)]+=1;counts["verified_native_pairs"]+=1
        calls=[call_text("calculate_math",{"expression":expr}) for expr,_ in pairs]
        receipts=[agent.execute_tool("calculate_math",{"expression":expr},names) for expr,_ in pairs]
        assert all("result" in r and math.isclose(float(r["result"]),n,rel_tol=0,abs_tol=1e-7) for r,n in zip(receipts,vals))
        lines=[f"{expr} = {g}" for (expr,_),g in zip(pairs,gt)]
        wrong=[f"{expr} = {g}" for (expr,_),g in zip(pairs,gt[1:]+gt[:1])]
        texts=["\n".join(lines),"\n".join(wrong),"\n".join(lines[::-1])]
        for label,text in zip(("right","wrong_binding","reordered_right"),texts):
            counts[label+"_all_targets_hit"]+=len(agent.validate_gt_in_text(text,gt))==count
        a,b,c=native_scores(agent,tools,gt,[(calls,[True]*count,text) for text in texts])
        counts["rotated_equal_score"]+=abs(a-b)<1e-6
        counts["rotated_score_higher"]+=b>a+1e-6
        counts["rotated_score_lower"]+=b<a-1e-6
        counts["reordered_equal_score"]+=abs(a-c)<1e-6
        if len(examples)<4:
            examples.append(dict(index=i,question=q,receipts=receipts,correct=texts[0],wrong_binding=texts[1],correct_reordered=texts[2],scores=[a,b,c]))
    return dict(counts=dict(counts),task_counts=dict(by_tasks),examples=examples)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("module_root",type=Path)
    parser.add_argument("original",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.module_root.resolve()))
    import datasets
    import torch
    from dataset.lm_dataset import AgentRLDataset
    from trainer import train_agent as agent
    torch.set_num_threads(1)
    args.cache.mkdir(parents=True,exist_ok=True)
    main=AgentRLDataset(str(obtain(args.cache,"agent_rl.jsonl")),None)
    w=weather(agent,main,args.original.resolve()/"trainer/train_agent.py")
    assert w["count"]==1465
    del main
    math_ds=AgentRLDataset(str(obtain(args.cache,"agent_rl_math.jsonl")),None)
    m=arithmetic(agent,math_ds)
    assert m["counts"]["public_multiple_targets"]==14922 and m["counts"]["verified_native_pairs"]>0
    print(w["count"],w["score_hist"],m["counts"],flush=True)
    result=dict(revision=DATA,file_hashes=FILES,weather=w,arithmetic=m)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
