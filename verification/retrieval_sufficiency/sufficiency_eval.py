"""Generate from each final weight. Use native scalar decoding for every one-document endpoint."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from sufficiency_plan import CITED, VARIANTS, save, sha
from sufficiency_train import read

HEAD="377e4d55e5d9526219d21fa3aa4ed72be7bee9dc"
PREVIOUS_DECODER="6a399fe97d5d0d02f79601d1f429d954226d35e4"


def args_for(root,tree,study,tag):
    released=tag.startswith("released-")
    moe=int(tag=="released-moe" or tag.startswith("teacher-"))
    folder=root/"weights" if released else study/"weights"/tag
    prefix="full_sft" if released else "trial"
    args=SimpleNamespace(load_from=str(tree/"model"),save_dir=str(folder),weight=prefix,hidden_size=768,
                         num_hidden_layers=8,use_moe=moe,inference_rope_scaling=False,device="cuda",
                         lora_weight="None",open_thinking=0,max_new_tokens=48)
    return args,folder/(prefix+"_768"+("_moe" if moe else "")+".pth")


def panel_eval(cases,digest,tag,panel,model,tok,args,api,fast,study):
    msgs,keys=fast.prompts_for(cases,api,tok,CITED)
    responses=fast.batched(model,tok,msgs,48)
    assert len(responses)==len(msgs)
    primary={keys[c["id"],"ranked"] for c in cases if len(c["passages"])==1}
    assert all(keys[c["id"],"ranked"]==keys[c["id"],"reversed"] for c in cases if len(c["passages"])==1)
    other=sorted((p for p in msgs if p not in primary),key=lambda p:hashlib.sha256(p.encode()).digest())[:8]
    changes={};agreements=0
    for p in sorted(primary | set(other)):
        single=api.generate_answer(model,tok,args,msgs[p],"chat")
        assert single["prompt"]==p
        if responses[p]==single:agreements+=1
        else:
            changes[hashlib.sha256(p.encode()).hexdigest()]={"batch":{k:responses[p][k] for k in ("raw","finish","output_tokens")},
                "scalar":{k:single[k] for k in ("raw","finish","output_tokens")}}
        if p in primary:responses[p]=single
    def answer(messages):
        prefix=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,open_thinking=False)
        return responses[prefix]
    report=api.evaluate(cases,3,answer,CITED,citations=True)
    def unexpected(*_):
        raise AssertionError("structured pairs must not score plain candidate strings")
    api.score_changed_answers(report, unexpected)
    group=report["summary"]["sufficiency_pairs"]
    assert group["eligible_pairs"]==120 and [group["by_passage_count"][k]["pairs"] for k in (1,2,3)]==[48,60,12]
    assert len(primary)==96
    report["study"]={"model":tag,"panel":panel,"cases":digest,"evaluator":HEAD,"native_one_document_prompts":len(primary),
                     "native_prompt_digests":sorted(hashlib.sha256(p.encode()).hexdigest() for p in primary),
                     "other_scalar_checks":len(other),"identical_scalar_batch":agreements,"differences":changes,"unique":len(responses)}
    out=study/"reports"/(tag+"-"+panel+".json.gz")
    fast.write_gz(out,(json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
    stat=group["by_passage_count"][1]
    print(tag,panel,"one-doc",stat["grounded_answer_and_empty_refusal"],stat["insufficient_refused"],
          "strict-query",report["summary"]["changed_queries"]["paired_orders"]["generated_exact"],"scalar-match",agreements,flush=True)
    return dict(sha256=sha(out),one=stat,summary=report["summary"],scalar_checked=len(primary)+len(other),scalar_agreed=agreements)


def direct(tag,tree,study,args,fast,primary):
    path=study/"direct"/(tag+".json")
    cmd=[sys.executable,"-B","-u","eval_llm.py","--load_from",args.load_from,"--save_dir",args.save_dir,
         "--weight",args.weight,"--use_moe",str(args.use_moe),"--device","cuda","--retrieval_eval",str(study/"inputs/held-main.jsonl"),str(path),
         "--retrieval_prompt","chat","--retrieval_citations","--retrieval_k","3","--max_new_tokens","48"]
    log=path.with_suffix(".log")
    with log.open("w",encoding="utf8") as output:
        q=subprocess.run(cmd,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree)),stdout=output,stderr=subprocess.STDOUT)
    if q.returncode:raise RuntimeError(log.read_text("utf8",errors="replace")[-2000:])
    native=read(path)
    comparisons={m:0 for m in fast.MODES}
    for c,b in zip(native["cases"],primary["cases"],strict=True):
        assert c["id"]==b["id"]
        for mode in fast.MODES:
            equal=all(c["runs"][mode][key]==b["runs"][mode][key] for key in ("raw","finish"))
            comparisons[mode]+=equal
            if len(c["passages"])==1 and mode!="without_support":assert equal
    assert native["summary"]["sufficiency_pairs"]["by_passage_count"]["1"]==primary["summary"]["sufficiency_pairs"]["by_passage_count"]["1"]
    del native["settings"]["load_from"],native["settings"]["save_dir"]
    public=path.with_suffix(".json.gz")
    fast.write_gz(public,(json.dumps(native,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
    return {"public_sha256":sha(public),"original_sha256":sha(path),"rows":len(native["cases"]),"matching":comparisons,
            "sufficiency":native["summary"]["sufficiency_pairs"]}


def main(root,tree,previous,study):
    sys.path.insert(0,str(tree));sys.path.insert(0,str(previous))
    import datasets
    import torch
    import source_eval as fast
    from source_train import verify_tree
    from scripts import eval_retrieval as api
    from eval_llm import init_model
    torch.set_num_threads(2)
    verify_tree(tree,HEAD,root/"sources/sufficiency-377e4d55.zip",["eval_llm.py","scripts/eval_retrieval.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"])
    assert fast.HEAD==PREVIOUS_DECODER and api.CITATION_INSTRUCTION==CITED
    cfg=read(study/"inputs/plan.json");train=read(study/"training.json");assert len(train["runs"])==23
    panels={panel:api.read_cases(study/"inputs"/("held-"+panel+".jsonl")) for panel in ("main","cycle","new_ids")}
    assert all(digest==cfg["held"]["held-"+k+".jsonl"] for k,(_,digest) in panels.items())
    p=study/"evaluation.json"
    sig=dict(source=sha(Path(__file__)),training=sha(study/"training.json"),native=HEAD,prior_helper=sha(Path(fast.__file__)))
    progress=read(p) if p.is_file() else {"signature":sig,"panels":{},"direct":{}}
    assert progress["signature"]==sig
    (study/"reports").mkdir(exist_ok=True);(study/"direct").mkdir(exist_ok=True)
    for tag in ["released-moe","released-dense",*train["runs"]]:
        args,weight=args_for(root,tree,study,tag)
        ref=cfg["official_weights"][weight.name] if tag.startswith("released-") else train["runs"][tag]["weight"]
        assert sha(weight)==ref
        model=tok=None
        for panel in panels if tag.startswith("teacher-") or tag.endswith("-73") else ("main",):
            k=tag+"/"+panel
            if k in progress["panels"]:
                assert sha(study/"reports"/(tag+"-"+panel+".json.gz"))==progress["panels"][k]["sha256"]
                continue
            if model is None:model,tok=init_model(args)
            cases,digest=panels[panel]
            rec=panel_eval(cases,digest,tag,panel,model,tok,args,api,fast,study)
            progress["panels"][k]=dict(rec,weight=ref);save(p,progress)
        del model,tok;gc.collect();torch.cuda.empty_cache()
    assert len(progress["panels"])==43
    for tag in ("shortcut_rekey-73","balanced_rekey-73"):
        if tag in progress["direct"]:
            assert sha(study/"direct"/(tag+".json.gz"))==progress["direct"][tag]["public_sha256"];continue
        args,_=args_for(root,tree,study,tag);batch=fast.read_report(study/"reports"/(tag+"-main.json.gz"))
        progress["direct"][tag]=direct(tag,tree,study,args,fast,batch);save(p,progress);print("direct CLI",tag,flush=True)
    print("ALL 43 PANELS AND DIRECT REPLAYS COMPLETE",flush=True)


if __name__=="__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:5]))
