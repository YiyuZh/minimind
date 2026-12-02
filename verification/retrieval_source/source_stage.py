"""Cross-stage cloze probe on unseen record families, without a chat template or JSON targets."""
from collections import Counter, defaultdict
import gc
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

from source_eval import HEAD, args_for, write_gz
from source_plan import HELD, TRAIN, save, sha
from source_train import read

SITES = "岚坪 雁谷 芦岑 云陂 麦丘 锦泽 青滩 石垣".split()
FIELDS = {
    "locker": ("取件柜号", ("12", "19", "34", "38")),
    "colour": ("凭条颜色", ("蓝色", "黄色", "白色", "绿色")),
    "time": ("开门时间", ("08:40", "17:30", "10:15", "13:50")),
    "letter": ("登记组别", ("A", "G", "N", "R")),
}
PRE_SEEDS = (19, 47, 83)
STUDENT_SEEDS = (42, 73, 107)
OFFICIAL_PT = "0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"


def cases():
    assert not set(SITES) & set(HELD + TRAIN)
    result = []
    for i, site in enumerate(SITES):
        for j, (kind, (field, options)) in enumerate(FIELDS.items()):
            names = [site+"东馆", site+"西馆"]
            values = [options[(i+j)%4], options[(i+j+1+i%2)%4]]
            for style, side, world in itertools.product(("register", "ledger"), range(2), range(2)):
                vals = [values[world], values[1-world]]
                if style == "register":
                    docs = [f"{name}的{field}是{v}。" for name,v in zip(names,vals,strict=True)]
                    question = f"按上述登记，{names[side]}的{field}是"
                else:
                    docs = [f"分馆：{name}；{field}：{v}。" for name,v in zip(names,vals,strict=True)]
                    question = f"复核\n分馆：{names[side]}；{field}："
                if (i//2+j)%2:
                    docs.reverse()
                key = f"{style}-{kind}-{i:02d}"
                result.append(dict(id=f"{key}-q{side}-w{world}", style=style, kind=kind, passages=docs, cue=question,
                                   gold=vals[side], foil=vals[1-side], query_pair=key+f"-w{world}", fact_pair=key+f"-q{side}"))
    assert len(result)==256
    return result


def plan(folder, previous):
    first=read(previous/"matrix.json")
    base, add=first["trials"],read(previous/"confirmation-matrix.json")["trials"]
    assert first["official"]==OFFICIAL_PT
    weights={"pretrain":OFFICIAL_PT}
    for seed in PRE_SEEDS:
        weights[f"fixed-{seed}"]=base[f"fixed-{seed}"]["sha256"]
        weights[f"restore_double-{seed}"]=add[f"restore_double-{seed}"]["sha256"]
    rows=cases()
    file=folder/"cloze.jsonl"
    file.write_bytes("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode())
    trained=["adapted-teacher","kd_official-73","kd_adapted-73",
             *[f"{arm}-{s}" for s in STUDENT_SEEDS for arm in ("critical_ce","contrast")]]
    value={"sha256":sha(file),"code":sha(Path(__file__)),"native":HEAD,"pretrain_weights":weights,
           "additional_models":["official-student","official-teacher",*trained],
           "design":"Secondary probe added after the first two contrast fits diverged on the original panel. Eight new stems. The same two sites, values, swaps and rankings are rendered as a natural register and a tabular ledger. All conditions use BOS, two records, a query naming the target, and no chat template. Score the full gold and foil strings including their common final punctuation. The two-way decision uses total conditional log-probability after the tokenized full continuations first diverge; ties fail. An additional first-token decision and gold-vs-foil pair mass are reported independently. For each style, 64 object swaps and 64 fact swaps each require four strict positive preferences (both versions in both ranks).",
           "limit":"Oracle-supplied candidate values and complete evidence, four single-hop fields, two wording styles. No free generation, refusals, corpus retriever or pretraining improvement is implied. The learned-boundary weights are from the previous frozen 48-update study. Comparisons across official training stages also change optimization and data."}
    save(folder/"cloze-plan.json",value)


def make_jobs(rows,tok):
    tasks=defaultdict(list)
    for c in rows:
        for mode,docs in (("ranked",c["passages"]),("reversed",c["passages"][::-1])):
            prefix=tok.bos_token+"\n".join(docs+[c["cue"]])
            ids=[tok.encode(prefix+candidate+"。",add_special_tokens=False) for candidate in (c["gold"],c["foil"])]
            assert all(seq[0]==tok.bos_token_id for seq in ids)
            at=next(i for i,(a,b) in enumerate(zip(*ids)) if a!=b)
            assert at>=len(tok.encode(prefix,add_special_tokens=False))-1 and at>1
            for side in (0,1):
                seq=ids[side]
                tasks[len(seq)-1,len(seq)-at].append((c["id"]+"/"+mode,side,seq,ids[1-side][at],at))
    return tasks


def score(tasks,model):
    import torch
    results=defaultdict(dict)
    with torch.inference_mode():
        for (length,tail),jobs in sorted(tasks.items()):
            for st in range(0,len(jobs),12):
                block=jobs[st:st+12]
                ids=torch.tensor([v[2] for v in block],device="cuda")
                logits=model(ids[:,:-1],logits_to_keep=tail).logits.float()
                assert logits.shape[:2]==(len(block),tail)
                logp=logits.log_softmax(-1)
                targets=ids[:,-tail:]
                ll=logp.gather(2,targets.unsqueeze(-1)).squeeze(-1)
                foil=torch.tensor([v[3] for v in block],device="cuda")
                foil_first=logp[:,0].gather(1,foil.unsqueeze(-1)).squeeze(-1)
                for v,total,first,other in zip(block,ll.sum(-1).tolist(),ll[:,0].tolist(),foil_first.tolist(),strict=True):
                    results[v[0]][("gold","foil")[v[1]]]={"logp":total,"first":first,"other_first":other,"tokens":tail}
    return dict(results)


def measures(rows,values):
    from math import exp
    ret={}
    for style in ("register","ledger"):
        cases_here=[c for c in rows if c["style"]==style]
        all_keys=[c["id"]+"/"+m for c in cases_here for m in ("ranked","reversed")]
        v=[values[key] for key in all_keys]
        # Full teacher-forcing may round identical prefixes differently in different length batches.
        # The first-token diagnostic always gathers both candidates from the same prefix and same logit tensor.
        first=[x["gold"]["first"]-x["gold"]["other_first"] for x in v]
        full=[x["gold"]["logp"]-x["foil"]["logp"] for x in v]
        margin=dict(zip(all_keys,full,strict=True))
        result={"conditions":len(full),"full_preferred":sum(z>0 for z in full),"full_tied":sum(z==0 for z in full),
                "first_preferred":sum(z>0 for z in first),"median_full_margin":statistics.median(full),
                "median_first_pair_mass":statistics.median(exp(x["gold"]["first"])+exp(x["gold"]["other_first"]) for x in v)}
        for metric in ("query_pair","fact_pair"):
            pairs=defaultdict(list)
            for c in cases_here:
                pairs[c[metric]].extend(margin[c["id"]+"/"+m] for m in ("ranked","reversed"))
            assert len(pairs)==64 and set(map(len,pairs.values()))=={4}
            result[metric+"_strict"]=sum(all(x>0 for x in group) for group in pairs.values())
        ret[style]=result
    return ret


def main(root,tree,study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from eval_llm import init_model
    torch.set_num_threads(2)
    cfg=read(study/"cloze-plan.json");training=read(study/"training.json")
    rows=[json.loads(line) for line in (study/"cloze.jsonl").read_bytes().splitlines()]
    assert rows==cases() and cfg["code"]==sha(Path(__file__)) and cfg["sha256"]==sha(study/"cloze.jsonl")
    dest=study/"cloze-results.json";folder=study/"cloze";folder.mkdir(exist_ok=True)
    sig=dict(plan=sha(study/"cloze-plan.json"),training=sha(study/"training.json"))
    progress=read(dest) if dest.exists() else {"signature":sig,"models":{}}
    assert progress["signature"]==sig
    native=read(study/"inputs/plan.json")
    for tag in [*cfg["pretrain_weights"],*cfg["additional_models"]]:
        path=folder/(tag+".json.gz")
        if tag in progress["models"]:
            assert sha(path)==progress["models"][tag]["sha256"]
            continue
        if tag in cfg["pretrain_weights"]:
            args,_=args_for(root,study,tree,"official-student")
            prior=root/"results/pretrain-context-study"
            if tag=="pretrain":weight=root/"weights/pretrain_768.pth"
            elif tag.startswith("fixed"):weight=prior/"trials"/tag/"step_768.pth"
            else:weight=prior/"confirmation/fit/arms/restore_double/trials"/("mixed-"+tag.split("-")[-1])/"step_768.pth"
            args.save_dir=str(weight.parent);args.weight=weight.name.removesuffix("_768.pth")
            expected=cfg["pretrain_weights"][tag]
        else:
            args,weight=args_for(root,study,tree,tag)
            expected=native["official_weights"][weight.name] if tag.startswith("official-") else training["runs"][tag]["weight"]
        assert sha(weight)==expected
        model,tok=init_model(args)
        values=score(make_jobs(rows,tok),model)
        result=measures(rows,values)
        write_gz(path,(json.dumps(values,separators=(",",":"))+"\n").encode())
        progress["models"][tag]=dict(weights=expected,sha256=sha(path),styles=result)
        save(dest,progress)
        print(tag,[(k,v["query_pair_strict"],v["fact_pair_strict"]) for k,v in result.items()],flush=True)
        del model,tok
        gc.collect()
        torch.cuda.empty_cache()
    assert len(progress["models"])==18


if __name__=="__main__":
    if sys.argv[1]=="--freeze":plan(Path(sys.argv[2]),Path(sys.argv[3]))
    else:main(*(Path(v).resolve() for v in sys.argv[1:4]))
