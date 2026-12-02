"""Evaluate every trained checkpoint on identical prompts, then audit scalar native decoding."""
from collections import defaultdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import unicodedata

from source_plan import ARMS, CITED, PLAIN, save, sha
from source_train import read, verify_tree

HEAD="6a399fe97d5d0d02f79601d1f429d954226d35e4"
MODES=("ranked","reversed","without_support")


def write_gz(path,payload):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw,filename="",mode="wb",mtime=0,compresslevel=6) as gz:gz.write(payload)
    tmp.replace(path)


def read_report(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def args_for(root,study,tree,tag):
    starts={"official-teacher":1,"official-student":0}
    moe=starts.get(tag,int(tag=="adapted-teacher"))
    folder=root/"weights" if tag in starts else study/"weights"/tag
    weight="full_sft" if tag in starts else "trial"
    args=SimpleNamespace(load_from=str(tree/"model"),save_dir=str(folder),weight=weight,hidden_size=768,
                         num_hidden_layers=8,use_moe=moe,inference_rope_scaling=False,device="cuda",lora_weight="None",
                         open_thinking=0,max_new_tokens=48)
    return args,folder/(weight+"_768"+("_moe" if moe else "")+".pth")


def visible(tok,prompt,ids):
    if tok.eos_token_id in ids:
        ids=ids[:ids.index(tok.eos_token_id)+1];finish="eos";body=ids[:-1]
    else:finish="length";body=ids
    text=tok.decode(body,skip_special_tokens=False);answer=text.strip()
    if prompt.rstrip().endswith("<think>") or answer.startswith("<think>"):
        _,end,tail=answer.partition("</think>");answer=tail.strip() if end else ""
    return {"prompt":prompt,"raw":text,"answer":unicodedata.normalize("NFC",answer),"finish":finish,"output_tokens":len(ids)}


def prompts_for(cases,api,tk,instruction):
    prompts={};choices={}
    for case in cases:
        docs=case["passages"][:3]
        filtered=[v for v in docs if v["id"] not in case["support_ids"]]
        for mode,shown in zip(MODES,(docs,docs[::-1],filtered),strict=True):
            msg=api.make_messages(case,shown,instruction)
            pref=tk.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,open_thinking=False)
            prompts[pref]=msg;choices[case["id"],mode]=pref
    return prompts,choices


def batched(model,tok,prompts,cap):
    import torch
    buckets=defaultdict(list)
    for prefix in prompts:
        ids=tok.encode(prefix,add_special_tokens=False)
        assert len(ids)+cap<=min(model.config.max_position_embeddings,tok.model_max_length)
        buckets[len(ids)].append((prefix,ids))
    responses={}
    for length,rows in sorted(buckets.items()):
        for j in range(0,len(rows),12):
            group=rows[j:j+12]
            x=torch.tensor([ids for _,ids in group],device="cuda")
            tokens=model.generate(inputs=x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=cap,
                 repetition_penalty=1.0,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
            for (prefix,_),output in zip(group,tokens[:,length:].tolist(),strict=True):
                result=visible(tok,prefix,output);result["input_tokens"]=length;responses[prefix]=result
    return responses


def audit_prompts(cases,prompts,choices):
    # Stratify without reference to model or correctness. Test every field, full and partial evidence, and all three modes.
    strata=defaultdict(list)
    for c in cases:
        kind=c["id"].split("-")[1];full="pair_id" in c
        for mode in MODES:strata[kind,full,mode].append(choices[c["id"],mode])
    picked={min(set(vals),key=lambda p:hashlib.sha256(p.encode()).digest()) for vals in strata.values()}
    return sorted(picked)


def evaluate(tag,api,model,tok,args,cases,case_hash,study,panel):
    citations=not tag.startswith("short-")
    ins=CITED if citations else PLAIN
    assert ins==(api.CITATION_INSTRUCTION if citations else api.DEFAULT_INSTRUCTION)
    prompts,lookup=prompts_for(cases,api,tok,ins)
    all_replies=batched(model,tok,prompts,args.max_new_tokens)
    assert len(all_replies)==len(prompts)
    audits=[]
    for pref in audit_prompts(cases,prompts,lookup):
        single=api.generate_answer(model,tok,args,prompts[pref],"chat")
        batch=all_replies[pref];same=single==batch
        audits.append({"prompt_sha256":hashlib.sha256(pref.encode()).hexdigest(),"same":same,
                       "single":{k:single[k] for k in ("raw","finish","output_tokens")},
                       "batch":{k:batch[k] for k in ("raw","finish","output_tokens")}})
    def respond(m):
        return all_replies[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,open_thinking=False)]
    report=api.evaluate(cases,3,respond,ins,citations=citations)
    api.score_changed_answers(report,lambda p,choices:api.score_continuations(model,tok,"cuda",p,choices))
    assert report["summary"]["retrieval"]["complete_cases"]==120 and report["summary"]["missing_in_top_k"]["cases"]==60
    report["experiment"]={"tag":tag,"panel":panel,"source_sha256":case_hash,"native_evaluator":HEAD,
                          "max_new_tokens":48,"batched_native_max":12,"unique_prompts":len(prompts),"scalar_audit":audits}
    file=study/"reports"/(tag+"-"+panel+".json.gz")
    write_gz(file,(json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
    q=report["summary"]["changed_queries"]["paired_orders"];f=report["summary"]["paired_orders"]
    print(tag,panel,"query",q["generated_exact"],q.get("answer_and_sources_exact"),"fact",f["generated_exact"],
          "partial",report["summary"]["missing_in_top_k"]["ranked_abstained"],"scalar",sum(r["same"] for r in audits),len(audits),flush=True)
    return {"report":sha(file),"summary":report["summary"],"audited":len(audits),"matched":sum(r["same"] for r in audits),
            "unique_prompts":len(prompts)}


def main(root,tree,study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from eval_llm import init_model
    from scripts import eval_retrieval as api
    torch.set_num_threads(2)
    verify_tree(tree,HEAD,root/"sources/retrieval-citations-6a399fe9.zip",["eval_llm.py","scripts/eval_retrieval.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"])
    plan=read(study/"inputs/plan.json");train=read(study/"training.json")
    assert len(train["runs"])==25
    sig={"plan":sha(study/"inputs/plan.json"),"training":sha(study/"training.json"),"evaluator":HEAD,"runner":sha(Path(__file__))}
    dest=study/"evaluation.json";progress=read(dest) if dest.exists() else {"signature":sig,"reports":{}}
    assert sig==progress["signature"]
    (study/"reports").mkdir(exist_ok=True)
    panels={p:api.read_cases(study/"inputs"/name) for p,name in (("main","held.jsonl"),("renamed","held-renamed.jsonl"))}
    assert panels["main"][1]==plan["files"]["held.jsonl"] and panels["renamed"][1]==plan["files"]["held-renamed.jsonl"]
    tags=["official-teacher","official-student",*train["runs"]]
    for tag in tags:
        todo=["main","renamed"] if tag=="adapted-teacher" or tag.endswith("-73") else ["main"]
        args,file=args_for(root,study,tree,tag)
        expected=plan["official_weights"][file.name] if tag.startswith("official-") else train["runs"][tag]["weight"]
        assert sha(file)==expected
        model=tok=None
        for panel in todo:
            key=f"{tag}/{panel}"
            if key in progress["reports"]:
                assert sha(study/"reports"/(tag+"-"+panel+".json.gz"))==progress["reports"][key]["report"]
                continue
            if model is None:model,tok=init_model(args)
            cases,h=panels[panel]
            entry=evaluate(tag,api,model,tok,args,cases,h,study,panel)
            progress["reports"][key]=dict(entry,weight_sha256=expected)
            save(dest,progress)
        del model,tok;gc.collect();torch.cuda.empty_cache()
    assert len(progress["reports"])==36
    print("ALL PANELS COMPLETE",len(progress["reports"]),flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
