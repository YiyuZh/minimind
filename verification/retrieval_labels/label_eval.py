"""Decode native student checkpoints on fresh records with raw or local references."""
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from label_plan import PANELS, SEEDS, digest, prior

ORDERS = ("ranked","reversed","without_support")


def read(path):
    return json.loads(path.read_bytes())


def snapshots(api,tok,cases,local):
    prompts = {}
    def observe(messages):
        pref = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,open_thinking=False)
        prompts[pref] = messages
        return {"raw":"","answer":"","finish":"eos","prompt":pref,"input_tokens":0,"output_tokens":0}
    sample = api.evaluate(cases,3,observe,citations=True,local_labels=local)
    lookup = {(r["id"],m):r["runs"][m]["prompt"] for r in sample["cases"] for m in ORDERS}
    return prompts,lookup


def token_probe(model,tok,cases,lookup,local):
    import torch
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    token_ids = [tok.convert_tokens_to_ids(c) for c in letters]
    assert len(set(token_ids)) == 26
    jobs = defaultdict(list)
    for c in cases:
        if len(c["passages"]) != 1 or c["passages"][0]["id"] not in c["support_ids"]:
            continue
        gold = "A" if local else c["passages"][0]["id"]
        if gold not in list(letters):
            continue
        pref = lookup[c["id"],"ranked"]+'{"sources":["'
        ids = tok.encode(pref,add_special_tokens=False)
        for letter,tid in zip(letters,token_ids,strict=True):
            assert tok.encode(pref+letter,add_special_tokens=False) == [*ids,tid]
        jobs[len(ids)].append((c["id"],gold,ids,digest(pref.encode())))
    rows = {}
    with torch.inference_mode():
        for length,items in sorted(jobs.items()):
            for i in range(0,len(items),12):
                group=items[i:i+12]
                x=torch.tensor([v[2] for v in group],device=model.device)
                logits=model(x,logits_to_keep=1).logits[:,-1].float()
                lp=logits.log_softmax(-1)
                values=lp[:,token_ids].tolist()
                for v,tops,probs in zip(group,lp.argmax(-1).tolist(),values,strict=True):
                    rows[v[0]]={"gold":v[1],"prefix_sha256":v[3],"top_token":int(tops),"letter_logp":probs}
    return {"alphabet":letters,"token_ids":token_ids,"rows":rows}


def eval_panel(api,fast,model,tok,args,cases,name,tag,local,folder,source_hash):
    prompts,keys = snapshots(api,tok,cases,local)
    unique = fast.batched(model,tok,prompts,48)
    primary = {keys[c["id"],"ranked"] for c in cases if len(c["passages"])==1}
    assert len(primary)==96
    secondary = sorted(set(prompts)-primary,key=lambda p:hashlib.sha256(p.encode()).digest())[:4]
    changed = {}
    for p in sorted(primary | set(secondary)):
        single = api.generate_answer(model,tok,args,prompts[p],"chat")
        if unique[p]!=single:
            changed[digest(p.encode())] = {k:unique[p][k] for k in ("raw","finish","output_tokens")}
        if p in primary:unique[p]=single
    def respond(messages):
        key=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,open_thinking=False)
        return unique[key]
    result = api.evaluate(cases,3,respond,citations=True,local_labels=local)
    def no_candidates(*_):
        raise AssertionError("A JSON reply cannot be scored as a bare candidate string.")
    api.score_changed_answers(result,no_candidates)
    pairs = result["summary"]["sufficiency_pairs"]
    assert pairs["eligible_pairs"] == len(cases)//2
    result["probe"] = token_probe(model,tok,cases,keys,local)
    result["study"] = dict(model=tag,panel=name,source_cases_sha256=source_hash,unique=len(prompts),
                           scalar_primary=sorted(digest(p.encode()) for p in primary),secondary_scalar_checks=len(secondary),
                           batch_differences=changed)
    path = folder/(tag+"-"+name+".json.gz")
    fast.write_gz(path,(json.dumps(result,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
    stats = pairs["by_passage_count"][1]
    print(tag,name,stats["grounded_answer_and_empty_refusal"],stats["insufficient_refused"],len(changed),flush=True)
    return dict(sha256=prior.sha(path),cases=len(cases),one=stats,source=source_hash)


def direct(tree,study,rec,fast,tag,panel,local,args):
    stem=tag+"-"+panel
    fixture="cli-"+("opaque" if local else panel)+".jsonl"
    path=study/"direct"/(stem+".json")
    argv=[sys.executable,"-X","utf8","-B","-u","eval_llm.py","--load_from",args.load_from,"--save_dir",args.save_dir,
          "--weight",args.weight,"--device","cuda","--max_new_tokens","48","--retrieval_k","3","--retrieval_prompt","chat",
          "--retrieval_eval",str(study/"inputs"/fixture),str(path),"--retrieval_citations"]
    if local:argv.append("local")
    with path.with_suffix(".log").open("w",encoding="utf8") as log:
        out=subprocess.run(argv,cwd=tree,stdout=log,stderr=subprocess.STDOUT)
    if out.returncode:raise RuntimeError(path.with_suffix(".log").read_text("utf8",errors="replace")[-2000:])
    full=fast.read_report(study/"reports"/(tag+"-"+panel+".json.gz"))
    samples={row["id"]:row for row in full["cases"]}
    raw=read(path);match={m:0 for m in ORDERS}
    assert len(raw["cases"])==80 and raw["settings"]["cases_sha256"]==prior.sha(study/"inputs"/fixture)
    assert bool(raw["settings"].get("retrieval_citation_labels")=="local")==local
    for row in raw["cases"]:
        for m in ORDERS:
            a,b=row["runs"][m],samples[row["id"]]["runs"][m]
            same=(a["raw"],a["finish"])==(b["raw"],b["finish"])
            match[m]+=same
            if len(row["passages"])==1 and m!="without_support":assert same
    for k in ("load_from","save_dir"):del raw["settings"][k]
    gz=path.with_suffix(".json.gz")
    fast.write_gz(gz,(json.dumps(raw,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
    return {"sha256":prior.sha(gz),"unsanitized_sha256":prior.sha(path),"fixture":fixture,"matching":match,"batch_report":rec["sha256"]}


def main(root,tree,oldstudy,helpers,study,native):
    sys.path[:0]=[str(tree),str(helpers),str(oldstudy)]
    import datasets
    import torch
    import source_eval as fast
    import sufficiency_eval as previous
    from source_train import verify_tree
    from scripts import eval_retrieval as api
    from eval_llm import init_model
    torch.set_num_threads(2)
    verify_tree(tree,native,root/"sources"/("labels-"+native[:8]+".zip"),
                ["eval_llm.py","scripts/eval_retrieval.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"])
    cfg=read(study/"inputs/plan.json");fits=read(study/"training.json");base=read(oldstudy/"training.json")
    assert len(fits["fits"])==7 and cfg["generator"]==prior.sha(Path(__file__).with_name("label_plan.py"))
    panels={p:api.read_cases(study/"inputs"/("held-"+p+".jsonl")) for p in PANELS}
    assert all(sha==cfg["files"]["held-"+p+".jsonl"] for p,(_,sha) in panels.items())
    sign=dict(driver=prior.sha(Path(__file__)),plan=prior.sha(study/"inputs/plan.json"),training=prior.sha(study/"training.json"),
              native=native,helper=prior.sha(Path(fast.__file__)))
    file=study/"evaluation.json"
    out=read(file) if file.exists() else {"signature":sign,"panels":{},"direct":{}}
    assert out["signature"]==sign
    reports=study/"reports";reports.mkdir(exist_ok=True);(study/"direct").mkdir(exist_ok=True)
    args_cache={}
    for seed in SEEDS:
        for source in ("original","wide"):
            for objective,oldarm in (("ce","balanced_rekey"),("kd","kd_balanced")):
                tag=f"{source}-{objective}-{seed}";orig=f"{oldarm}-{seed}"
                args,wp=previous.args_for(root,tree,oldstudy,orig)
                expected=base["runs"][orig]["weight"]
                if source=="wide":
                    wp=study/"weights"/tag/"trial_768.pth"
                    args.save_dir=str(wp.parent);expected=fits["fits"][tag]["weight"]
                assert prior.sha(wp)==expected
                args_cache[tag]=args
                model=tok=None
                for name in (("standard","expanded","novel","opaque","local") if objective=="kd" else ("standard","expanded","novel")):
                    key=tag+"/"+name
                    local=name=="local";panel="opaque" if local else name
                    if key in out["panels"]:
                        assert prior.sha(reports/(tag+"-"+name+".json.gz"))==out["panels"][key]["sha256"]
                        continue
                    if model is None:model,tok=init_model(args)
                    if "local_prompt_sha256" not in out:
                        # Hash the actual ranked, reversed and withdrawn prompts from each external ID presentation.
                        hashes={}
                        for n,(rows,_) in panels.items():
                            _,lk=snapshots(api,tok,rows,True)
                            hashes[n]=digest(b"".join(prior.encode([*k,v]) for k,v in sorted(lk.items())))
                        assert len(set(hashes.values()))==1
                        out["local_prompt_sha256"]=hashes
                    rows,source_hash=panels[panel]
                    if name in ("standard","expanded"):rows=[c for c in rows if len(c["passages"])==1]
                    out["panels"][key]=dict(eval_panel(api,fast,model,tok,args,rows,name,tag,local,reports,source_hash),weight=expected)
                    prior.save(file,out)
                del model,tok
                gc.collect();torch.cuda.empty_cache()
    assert len(out["panels"])==48
    for tag,panel in (("original-kd-73","opaque"),("original-kd-73","local"),("wide-kd-73","novel")):
        key=tag+"/"+panel
        if key not in out["direct"]:
            out["direct"][key]=direct(tree,study,out["panels"][key],fast,tag,panel,panel=="local",args_cache[tag])
            prior.save(file,out)
        print("native CLI",key,out["direct"][key]["matching"],flush=True)
    print("ALL 48 PANELS AND THREE NATIVE COMMANDS COMPLETE",flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:6]),sys.argv[6])
