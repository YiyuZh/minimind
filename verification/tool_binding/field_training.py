"""Compare fixed schema order with balanced field order at equal native distillation budgets."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import tempfile
from types import SimpleNamespace

import datasets
import torch
from transformers import AutoTokenizer

import replay
from dataset.lm_dataset import SFTDataset
import trainer.train_distillation as native

WEATHER = [("Lyon",11,43),("Perth",13,49),("Rome",18,52),("Oslo",21,56),("Lima",24,61),
           ("Seoul",26,66),("Bern",31,72),("Pune",33,77)]
PHRASES = ["Birds sing every morning","Our train leaves at noon today","The children played outside before dinner yesterday",
           "We keep fresh apples","The busy market opens early every Saturday","Please leave this note on the front desk",
           "Two small birds perched on my window","A blue truck carried the garden supplies home"]
WIDTH, BATCH, UPDATES = 352, 4, 32
RATE = 5e-6
EXACT = re.compile(r"\s*(?:\*\*)?([-+]?[0-9]+(?:\.[0-9]+)?)(?:\*\*)?[。.!]?\s*")


def training_examples(arm):
    for domain, i, target, lang in itertools.product(("weather","length"),range(8),(0,1),("zh","en")):
        f1,f2,_,_,name1,name2 = replay.FIELD_DOMAINS[domain]
        if domain == "weather":
            arg,a,b=WEATHER[i]
            spec=replay.DOMAINS[domain]
            question=(f"请从 {arg} 的天气记录取出{(name1,name2)[target][1]}，仅写一个数字。"
                      if lang=="zh" else f"For {arg}, give just the numeric {(name1,name2)[target][0]} in the weather report.")
        else:
            arg=PHRASES[i]
            a,b=len(arg),len(arg.split())
            spec=dict(name="text_length",arg="text",description="Count characters and whitespace-separated words in text.")
            question=(f"统计这个短语的{(name1,name2)[target][1]}，只写数字。原文为“{arg}”。"
                      if lang=="zh" else f"Return just the {(name1,name2)[target][0]} in this phrase: \"{arg}\".")
        tool=replay.schema(spec["name"],spec["arg"],spec["description"])
        calls=[replay.call(spec["name"],spec["arg"],arg,"train_call")]
        pairs=[(f1,a),(f2,b)]
        reverse=bool((i+target+(lang=="en"))%2) and arm=="balanced"
        result=dict(reversed(pairs)) if reverse else dict(pairs)
        msgs=[dict(role="system",content="",tools=json.dumps([tool],ensure_ascii=False)),
              dict(role="user",content=question),dict(role="assistant",content="",tool_calls=json.dumps(calls,ensure_ascii=False)),
              dict(role="tool",content=json.dumps(result,ensure_ascii=False)),
              dict(role="assistant",content=str((a,b)[target]))]
        yield dict(id=f"{domain}/{i}/{target}/{lang}",value=(a,b)[target],reverse=reverse,conversations=msgs)


def encode_train(tok,root):
    held=list(replay.field_examples())
    label_sets={r["wanted"] for r in held}
    data={}
    signatures={}
    for arm in ("fixed","balanced"):
        rows=list(training_examples(arm))
        assert len(rows)==64 and not ({r["value"] for r in rows}&label_sets)
        fname=root/(arm+".jsonl")
        fname.write_text("".join(json.dumps({"conversations":r["conversations"]},ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
        ds=SFTDataset(str(fname),tok,max_length=WIDTH)
        examples=[]
        for i,row in enumerate(rows):
            random.seed(9101+i)
            x,y=ds[i]
            valid=y[y!=-100]
            assert x[-1].item()==tok.pad_token_id and int((valid==tok.eos_token_id).sum())==2, row["id"]
            tail=tok.decode(valid.tolist(),skip_special_tokens=False)
            assert tail.rstrip().endswith(str(row["value"])+tok.eos_token)
            examples.append((x,y))
        signatures[arm]=[tuple(y[y!=-100].tolist()) for _,y in examples]
        data[arm]=examples
    assert signatures["fixed"]==signatures["balanced"]
    assert sum(not torch.equal(a[0],b[0]) for a,b in zip(data["fixed"],data["balanced"]))==32
    return data


def controls():
    for i,lang in itertools.product(range(4),("zh","en")):
        low,high=10+i,90+i
        val=(34,39,57,81)[i]
        tool={"type":"function","function":{"name":"random_number","description":"Draw an integer in the requested range.",
              "parameters":{"type":"object","properties":{"min":{"type":"integer"},"max":{"type":"integer"}},"required":["min","max"]}}}
        q=(f"请在 {low} 到 {high} 之间抽一个整数，用完整的一句话告诉我抽到的数，并说明这是随机数。"
           if lang=="zh" else f"Draw one integer between {low} and {high}. Tell me what you drew in a complete sentence that says it is random.")
        call={"id":"draw1","type":"function","function":{"name":"random_number","arguments":json.dumps({"min":low,"max":high})}}
        yield dict(id=f"{lang}/{i}",wanted=val,lang=lang,min=low,max=high,tools=[tool],
                   request=replay.history(q,[call],[replay.response("draw1",{"result":val})]))


def exact(out, value):
    m=EXACT.fullmatch(out["text"])
    return bool(out["ended"] and m and float(m[1])==value)


@torch.inference_mode()
def evaluate(model,tok):
    model.eval()
    fields=list(replay.field_examples())
    check=list(controls())
    requests=[]
    for i,row in enumerate(fields):
        requests.append((("field",i),row["request"],row["tools"]))
    for i,row in enumerate(check):
        requests.extend([(("control",i),row["request"],row["tools"]),(("first",i),row["request"][:1],row["tools"])])
    buckets=defaultdict(list)
    for key,messages,tool in requests:
        ids=tok.apply_chat_template(messages,tools=tool,tokenize=True,add_generation_prompt=True,open_thinking=False)
        buckets[len(ids)].append((key,ids))
    outputs={}
    for n,group in sorted(buckets.items()):
        for start in range(0,len(group),4):
            subset=group[start:start+4]
            inp=torch.tensor([ids for _,ids in subset])
            generated=model.generate(input_ids=inp,max_new_tokens=replay.TOKENS,do_sample=False,
                                     eos_token_id=tok.eos_token_id,logits_to_keep=1,repetition_penalty=1)
            for (key,_),values in zip(subset,generated[:,n:].tolist()):
                ended=tok.eos_token_id in values
                if ended: values=values[:values.index(tok.eos_token_id)]
                outputs[key]=dict(text=tok.decode(values,skip_special_tokens=False),ended=ended)
    for i,row in enumerate(fields):
        out=outputs["field",i]
        row.update(output=out,number_only=exact(out,row["wanted"]),only_target_number=replay.numbers_ok(out,row["wanted"]))
    for i,row in enumerate(check):
        out=outputs["control",i]
        row["output"]=out
        row["number_and_sentence"]=bool(replay.numbers_ok(out,row["wanted"]) and re.search(r"随机|random",out["text"],re.I))
        first=outputs["first",i]
        row["first"]=first
        calls=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",first["text"],re.S)
        parsed=None
        if len(calls)==1:
            try: parsed=json.loads(calls[0])
            except ValueError: pass
        good=bool(isinstance(parsed,dict) and parsed.get("name")=="random_number")
        args=parsed.get("arguments") if good else None
        if isinstance(args,str):
            try: args=json.loads(args)
            except ValueError: args=None
        row["call_correct"]=good and args=={"min":row["min"],"max":row["max"]}
    by_group={}
    for g in sorted({r["group"] for r in fields}):
        group=[r for r in fields if r["group"]==g]
        by_group[g]={"number_only":sum(r["number_only"] for r in group),"only_target_number":sum(r["only_target_number"] for r in group),"n":len(group)}
    return dict(groups=by_group,fields=fields,control=check,
                control_calls=sum(r["call_correct"] for r in check),control_sentences=sum(r["number_and_sentence"] for r in check))


def model_for(role,root):
    name,sha=replay.WEIGHTS[role]
    path=root/name
    with path.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    model=replay.MiniMindForCausalLM(replay.MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=role=="teacher"))
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return model


def parameter_sha(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(arm,seed,root):
    tok=AutoTokenizer.from_pretrained(replay.ROOT/"model",local_files_only=True)
    with tempfile.TemporaryDirectory() as scratch:
        data=encode_train(tok,Path(scratch))
    if arm=="final_only":
        masked=[]
        for inputs,labels in data["balanced"]:
            active=labels.ne(-100)
            previous=torch.cat((active.new_zeros(1),active[:-1]))
            starts=(active & ~previous).nonzero().flatten().tolist()
            assert len(starts)==2
            final=labels.clone()
            final[:starts[-1]]=-100
            assert torch.equal(final[starts[-1]:],labels[starts[-1]:])
            masked.append((inputs,final))
        data[arm]=masked
    native.setup_seed(seed)
    model=model_for("student",root).train()
    teacher=model_for("teacher",root).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=RATE)
    native.model=model
    native.optimizer=optimizer
    native.scaler=torch.amp.GradScaler("cpu",enabled=False)
    native.autocast_ctx=nullcontext()
    native.is_main_process=lambda:False
    native.args=SimpleNamespace(device="cpu",epochs=1,learning_rate=RATE,warmup_ratio=0,
                                accumulation_steps=1,grad_clip=1.0,log_interval=1000,save_interval=1000)
    order=torch.randperm(64,generator=torch.Generator().manual_seed(seed)).tolist()*2
    rates=[]
    hook=optimizer.register_step_post_hook(lambda o,*_:rates.append(o.param_groups[0]["lr"]))
    def batches():
        for start in range(0,len(order),BATCH):
            pairs=[data[arm][j] for j in order[start:start+BATCH]]
            yield tuple(torch.stack(tensors) for tensors in zip(*pairs))
    native.train_epoch(0,batches(),UPDATES,teacher,model.config,alpha=0.5,temperature=1.5)
    hook.remove()
    assert len(rates)==UPDATES and all(torch.isfinite(p).all() for p in model.parameters())
    print("trained",arm,seed,flush=True)
    return dict(seed=seed,arm=arm,weight_sha=replay.WEIGHTS,parameter_sha=parameter_sha(model),updates=len(rates),rates=rates,order=order,
                padded_positions=len(order)*WIDTH,supervised_labels=sum(int(data[arm][j][1][1:].ne(-100).sum()) for j in order),
                training_values=sorted({row["value"] for row in training_examples(arm)}),
                evaluation=evaluate(model,tok))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("fixed","balanced","released"))
    parser.add_argument("seed",type=int)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","2")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.arm=="released":
        tok=AutoTokenizer.from_pretrained(replay.ROOT/"model",local_files_only=True)
        obj=dict(arm="released",weight_sha=replay.WEIGHTS["student"][1],evaluation=evaluate(model_for("student",args.weights),tok))
    else:
        obj=train(args.arm,args.seed,args.weights)
    print(obj["arm"],obj["evaluation"]["groups"],"controls",obj["evaluation"]["control_calls"],obj["evaluation"]["control_sentences"])
    args.output.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
