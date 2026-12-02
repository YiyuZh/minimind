"""Certify strict pair endpoints with scalar native decoding and explicit counterexamples."""
from collections import defaultdict
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

from source_eval import HEAD, MODES, args_for, read_report, write_gz
from source_plan import CITED, PLAIN, save, sha
from source_train import read


def direct_cli(root,tree,study,tag):
    args,_=args_for(root,study,tree,tag)
    folder=study/"scalar";out=folder/(tag+"-direct.json")
    argv=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(tree/"model"),"--save_dir",args.save_dir,
          "--weight",args.weight,"--use_moe",str(args.use_moe),"--device","cuda","--retrieval_eval",str(study/"inputs/held.jsonl"),str(out),
          "--retrieval_prompt","chat","--retrieval_k","3","--max_new_tokens","48"]
    if not tag.startswith("short-"):argv.append("--retrieval_citations")
    log=folder/(tag+"-direct.log")
    with log.open("w",encoding="utf8") as f:
        r=subprocess.run(argv,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(log.read_text("utf8",errors="replace")[-2400:])
    return read(out)


def proof(root,tree,study,tag,api,rows,model,tok,args,direct=None):
    batch=read_report(study/"reports"/(tag+"-main.json.gz"))
    bat={c["id"]:c for c in batch["cases"]};byid={c["id"]:c for c in rows}
    orig={c["id"]:c for c in direct["cases"]} if direct else {}
    cache={};simple={}
    cited=not tag.startswith("short-");ins=CITED if cited else PLAIN
    def get(rid,mode):
        key=rid+"/"+mode
        if key in simple:return simple[key]
        case=byid[rid];docs=case["passages"][:3]
        if mode=="reversed":docs=docs[::-1]
        if mode=="without_support":docs=[p for p in docs if p["id"] not in case["support_ids"]]
        ids=[p["id"] for p in docs]
        msg=api.make_messages(case,docs,ins)
        prompt=bat[rid]["runs"][mode]["prompt"]
        if direct:
            value=orig[rid]["runs"][mode]
        else:
            if prompt not in cache:
                reply=api.generate_answer(model,tok,args,msg,"chat");assert reply["prompt"]==prompt
                cache[prompt]=reply
            value=cache[prompt]
            if cited:value=api._citation_reply(value,api._support_sets(case),ids)
        good=value["finish"]!="length" and value["answer"] in case["answers"]
        stopped=value["finish"]!="length" and value["answer"]==case["abstain"]
        result=dict(id=rid,mode=mode,finish=value["finish"],answer=value["answer"],raw=value["raw"],exact=good,
                    joint=good and bool(value.get("citations_exact")),abstained=stopped,
                    empty_abstained=stopped and cited and not value["cited_source_ids"],source_ids=ids,
                    cited_ids=value.get("cited_source_ids"),citation_status=value.get("citation_status"),
                    batch_same=(value["raw"],value["finish"])==(bat[rid]["runs"][mode]["raw"],bat[rid]["runs"][mode]["finish"]))
        simple[key]=result;return result
    metrics={};witnesses={}
    for axis,key in (("query","query_pair_id"),("facts","pair_id")):
        groups=defaultdict(list)
        for c in rows:
            if key in c:groups[c[key]].append(c["id"])
        assert len(groups)==60
        proofs={}
        for name,group in groups.items():
            candidates=[(rid,o) for rid in group for o in ("ranked","reversed")]
            # A single false answer proves failure of the four-way conjunction. The batched output only orders checks.
            candidates.sort(key=lambda p:(bat[p[0]]["runs"][p[1]]["exact_answer"],p))
            checked=[]
            for rid,o in candidates:
                val=get(rid,o);checked.append(rid+"/"+o)
                if not val["exact"]:break
            exact=len(checked)==4 and all(simple[k]["exact"] for k in checked)
            joint=exact and all(simple[k]["joint"] for k in checked)
            assert exact or any(not simple[k]["exact"] for k in checked)
            proofs[name]={"exact":exact,"joint":joint,"checked":checked}
        metrics[axis]=dict(pairs=len(proofs),answer_exact=sum(x["exact"] for x in proofs.values()),
                           answer_and_sources_exact=sum(x["joint"] for x in proofs.values()) if cited else None)
        witnesses[axis]=proofs
    partial=[get(c["id"],"ranked") for c in rows if "query_pair_id" not in c]
    assert len(partial)==60
    metrics["partial"]={"cases":len(partial),"refused":sum(p["abstained"] for p in partial),
                        "empty_source_refusals":sum(p["empty_abstained"] for p in partial) if cited else None}
    if direct:
        summary=direct["summary"]
        assert summary["changed_queries"]["paired_orders"]["generated_exact"]==metrics["query"]["answer_exact"]
        assert summary["paired_orders"]["generated_exact"]==metrics["facts"]["answer_exact"]
        if cited:
            assert summary["changed_queries"]["paired_orders"]["answer_and_sources_exact"]==metrics["query"]["answer_and_sources_exact"]
            assert summary["citations"]["ranked"]["abstained_with_empty_sources"]==metrics["partial"]["empty_source_refusals"]
    return {"tag":tag,"main_cases_sha256":batch["experiment"]["source_sha256"],"actual_scalar_checks":len(simple),
            "scalar_equal_to_batch":sum(v["batch_same"] for v in simple.values()),"direct_cli":direct is not None,
            "metrics":metrics,"pair_proof":witnesses,"runs":simple}


def main(root,tree,study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from scripts import eval_retrieval as api
    from eval_llm import init_model
    torch.set_num_threads(2)
    (study/"scalar").mkdir(exist_ok=True);end=study/"scalar.json"
    train=read(study/"training.json");ev=read(study/"evaluation.json")
    assert len(ev["reports"])==36 and ev["signature"]["evaluator"]==HEAD
    sig={"evaluator":HEAD,"training":sha(study/"training.json"),"evaluation":sha(study/"evaluation.json"),"script":sha(Path(__file__))}
    progress=read(end) if end.exists() else {"signature":sig,"checkpoints":{},"full_cli":{}}
    assert progress["signature"]==sig
    plan=read(study/"inputs/plan.json");cases,_=api.read_cases(study/"inputs/held.jsonl")
    for tag in ("cited-73","short-73"):
        if tag in progress["full_cli"]:
            assert sha(study/"scalar"/(tag+"-direct.json"))==progress["full_cli"][tag]["report"]
            continue
        full=direct_cli(root,tree,study,tag)
        assert full["settings"]["cases_sha256"]==plan["files"]["held.jsonl"] and len(full["cases"])==180
        batch=read_report(study/"reports"/(tag+"-main.json.gz"))
        same=sum(a["runs"][o]["raw"]==b["runs"][o]["raw"] and a["runs"][o]["finish"]==b["runs"][o]["finish"] for a,b in zip(full["cases"],batch["cases"],strict=True) for o in MODES)
        progress["full_cli"][tag]={"report":sha(study/"scalar"/(tag+"-direct.json")),"summary":full["summary"],"mode_outputs":540,"batch_equal":same}
        save(end,progress);print("direct CLI",tag,same,"/ 540",flush=True)
    tags=["adapted-teacher","short-73","value_first-73",*[f"{a}-{s}" for s in plan["seeds"] for a in ("cited","wrong_source","critical_ce","contrast","kd_official","kd_adapted")]]
    for tag in tags:
        path=study/"scalar"/(tag+"-proof.json.gz")
        if tag in progress["checkpoints"]:
            assert sha(path)==progress["checkpoints"][tag]["sha256"];continue
        args,wt=args_for(root,study,tree,tag)
        assert sha(wt)==train["runs"][tag]["weight"]
        model=tok=direct=None
        if tag in progress["full_cli"]:direct=read(study/"scalar"/(tag+"-direct.json"))
        else:model,tok=init_model(args)
        result=proof(root,tree,study,tag,api,cases,model,tok,args,direct)
        write_gz(path,(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n").encode())
        progress["checkpoints"][tag]={"sha256":sha(path),"metrics":result["metrics"],"actual_scalar_checks":result["actual_scalar_checks"],
                                      "scalar_equal_to_batch":result["scalar_equal_to_batch"]}
        save(end,progress)
        print("scalar",tag,result["metrics"],flush=True)
        del model,tok,direct;gc.collect();torch.cuda.empty_cache()
    assert len(progress["checkpoints"])==21
    print("ALL SCALAR ENDPOINTS COMPLETE",flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
