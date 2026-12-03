"""Verify raw cloze generations, their contrastive likelihoods, and held natural text losses."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import tempfile
from zipfile import ZipFile

from pretrain_plan import ARMS, PRE_SEEDS, WEIGHT, freeze
from recount_retrieval import ORDERS, PRIOR, archived, get
from sufficiency_plan import sha


def cloze(cases, raw, ref):
    assert len(raw["forced"]) == len(raw["free"]) == 1024
    observed = {}
    primary = set()
    for vocab in ("seen","novel"):
        for style in ("register","ledger"):
            free = {}
            margins = {}
            first = 0
            by_kind = defaultdict(Counter)
            groups = {f:defaultdict(list) for f in ("query_pair","fact_pair")}
            for c in cases:
                if (vocab,style) != (c["vocab"],c["style"]):
                    continue
                for order in ORDERS:
                    key = c["id"]+"/"+order
                    a = raw["free"][key]
                    assert a["finish"] in ("eos","length") and 1 <= a["tokens"] <= 12
                    f = raw["forced"][key]
                    assert all(f[k]["tokens"]>0 and math.isfinite(f[k]["logp"]) and f[k]["logp"]<=0 for k in ("gold","foil"))
                    assert a["scalar"] == ((vocab,style)==("novel","register"))
                    if a["scalar"]:
                        primary.add(a["prompt_sha256"])
                    exact = a["raw"][:len(c["gold"])+1] == c["gold"]+"。" or (a["finish"]=="eos" and a["raw"]==c["gold"])
                    free[key] = exact
                    margins[key] = f["gold"]["logp"] - f["foil"]["logp"]
                    first += f["gold"]["first"] > f["gold"]["other_first"]
                    for category in groups:
                        groups[category][c[category]].append(key)
                    by_kind[c["kind"]]["conditions"] += 1
                    by_kind[c["kind"]]["exact"] += exact
            free_counts = {"conditions":len(free),"exact":sum(free.values())}
            likelihood = ref["forced"][vocab][style]
            assert len(free) == likelihood["conditions"] == 256
            assert sum(x>0 for x in margins.values()) == likelihood["full_preferred"]
            assert sum(x==0 for x in margins.values()) == likelihood["full_tied"] and first == likelihood["first_preferred"]
            sensitivity = {"within_0.05_nat":sum(abs(v)<=0.05 for v in margins.values())}
            for field,pairs in groups.items():
                assert len(pairs)==64 and all(len(g)==4 for g in pairs.values())
                f = field+"_strict"
                free_counts[f] = sum(all(free[k] for k in g) for g in pairs.values())
                assert likelihood[f] == sum(all(margins[k]>0 for k in g) for g in pairs.values())
                sensitivity[f+"_above_0.05_nat"] = sum(all(margins[k]>.05 for k in g) for g in pairs.values())
            assert free_counts == ref["free"][vocab+"/"+style]
            observed[vocab+"/"+style] = dict(free=free_counts, forced=likelihood, sensitivity=sensitivity, free_by_field=by_kind)
    assert len(primary) == ref["primary_scalar_checks"] == 256
    assert set(raw["primary_batch_replacements"]) <= primary and len(raw["primary_batch_replacements"]) == ref["batch_scalar_differences"]
    return observed


def natural_guard(source, rows, ref):
    assert len(rows) == len(source["held"]) == 144
    for m,r in zip(source["held"],rows,strict=True):
        assert all(r[k]==v for k,v in m.items()) and r["tokens"]==m["length"]+1 and math.isfinite(r["nll_sum"])
    total = sum(r["tokens"] for r in rows)
    all_nll = sum(r["nll_sum"] for r in rows)/total
    assert total == ref["all_tokens"] and math.isclose(all_nll,ref["all_nll"],abs_tol=1e-10)
    for g,item in ref["natural"].items():
        subset = [r for r in rows if r["band"]==g]
        assert len(subset) == item["docs"] and sum(r["end_top1"] for r in subset) == item["eos_top1"]
        assert math.isclose(sum(r["end_nll"] for r in subset)/len(subset),item["eos_nll"],abs_tol=1e-10)
    spans = [r["prefixes"]["339"] for r in rows if r["band"] in ("long","extended")]
    n = ref["prefixes"]["339"]
    assert len(spans) == n["docs"] == 64 and len(spans)*16 == n["gold_tokens"]
    assert [sum(s["eos_step"]==j for s in spans) for j in range(1,17)] == n["first_eos_by_step"]
    assert sum(s["eos_step"] is not None for s in spans) == n["early_eos"]
    assert sum(s["correct_first"] for s in spans) == n["correct_first"] and sum(s["exact_span"] for s in spans) == n["exact_span"]
    return {"all_tokens":total,"all_nll":all_nll,"short_end_nll":ref["natural"]["short"]["eos_nll"],"early_eos_339":n["early_eos"]}


def verify(folder):
    prior = folder.parent/"pretrain_context"
    plan = get(folder/"pretrain-plan.json")
    train = get(folder/"pretrain-training.json")
    layout = get(folder/"pretrain-layout.json")
    ev = get(folder/"pretrain-evaluation.json")
    assert ev["signature"]["plan"] == train["signature"]["plan"] == layout["plan"] == sha(folder/"pretrain-plan.json")
    assert train["signature"]["layout"] == sha(folder/"pretrain-layout.json")
    assert train["signature"]["driver"] == layout["driver"] == sha(folder/"pretrain_matched.py")
    assert ev["signature"]["training"] == sha(folder/"pretrain-training.json")
    assert ev["signature"]["evaluator"] == sha(folder/"pretrain_measure.py")
    assert ev["signature"]["choice_code"] == sha(PRIOR/"source_stage.py") and ev["signature"]["decode_code"] == sha(PRIOR/"source_eval.py")
    assert ev["signature"]["natural_code"] == sha(prior/"cross_eval.py")
    assert train["signature"]["native"] == layout["native"] == plan["native"]
    assert len({v["group_histograms_sha256"] for v in layout["arms"].values()}) == 1 and layout["replay_disjoint"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        freeze(tmp,prior)
        assert (tmp/"pretrain-plan.json").read_bytes() == (folder/"pretrain-plan.json").read_bytes()
        assert sha(tmp/"cloze.jsonl") == sha(folder/"cloze.jsonl") == plan["files"]["cloze.jsonl"]
    cases = [json.loads(line) for line in (folder/"cloze.jsonl").read_bytes().splitlines()]
    guard = get(prior/"confirmation-plan.json")
    assert guard["held_sha256"] == plan["guard_sha"]
    assert set(m["sha256"] for m in guard["held"]).isdisjoint(m["sha256"] for m in get(prior/"plan.json")["train"])
    with ZipFile(folder/"pretraining-traces.zip") as z:
        assert len(z.namelist()) == len(train["fits"]) == 9
        for seed in PRE_SEEDS:
            reference = None
            for arm in ARMS:
                tag = f"{arm}-{seed}"
                rec = train["fits"][tag]
                lines = archived(z,tag+".json",rec["trace"])
                assert (rec["arm"],rec["seed"]) == (arm,seed) and len(lines) == rec["updates"] == 288
                assert sum(l["labels"] for l in lines) == rec["labels"]
                for epoch in range(3):
                    subset = [l for l in lines if l["epoch"]==epoch]
                    assert sorted(l["group"] for l in subset)==list(range(96))
                    assert sorted(i for l in subset for i in l["ordinary"])==list(range(192))
                controls = [[l[k] for k in ("epoch","group","ordinary","labels","ends","histogram_sha256","lr")] for l in lines]
                if reference is None: reference=controls
                else: assert reference==controls,tag
    metrics = {}
    with ZipFile(folder/"pretraining-reports.zip") as z:
        assert len(z.namelist()) == len(ev["models"]) == 10
        for tag,rec in ev["models"].items():
            assert rec["weight"] == (WEIGHT if tag=="released-pretrain" else train["fits"][tag]["weight"])
            raw=archived(z,tag+".json.gz",rec["sha256"])
            vals=cloze(cases,raw,rec)
            natural=natural_guard(guard,raw["natural"],rec["natural"])
            metrics[tag]={"scores":vals,"natural":natural,"scalar_batch_differences":rec["batch_scalar_differences"]}
    official = metrics["released-pretrain"]["natural"]
    ref = get(prior/"confirmation-outcomes.json")["models"]["official"]
    assert abs(official["all_nll"]-ref["all_nll"])<1e-5 and abs(official["short_end_nll"]-ref["natural"]["short"]["eos_nll"])<1e-5
    assert official["early_eos_339"] == ref["prefixes"]["339"]["early_eos"]
    deltas = []
    for seed in PRE_SEEDS:
        a,b = [metrics[f"{arm}-{seed}"] for arm in ("equal_values","competing_values")]
        base,after=[m["scores"]["novel/register"]["free"]["query_pair_strict"] for m in (a,b)]
        deltas.append({"seed":seed,"base":base,"competing":after,"pair_gain":after-base,
                       "whole_delta":b["natural"]["all_nll"]-official["all_nll"],"short_end_delta":b["natural"]["short_end_nll"]-official["short_end_nll"]})
    preferred = sum(d["pair_gain"]>=6 for d in deltas)>=2 and all(d["pair_gain"]>=0 for d in deltas)
    whole_delta = sum(d["whole_delta"] for d in deltas)/3
    end_delta = sum(d["short_end_delta"] for d in deltas)/3
    retained = whole_delta<=.05 and end_delta<=.15
    return {"fits":9,"training_updates":9*288,"models":metrics,"free_conditions":10*1024,"primary_scalar":10*256,
            "natural_documents":144,"seeds":deltas,"quality_gate":preferred,"retention_gate":retained,
            "mean_whole_delta":whole_delta,"mean_short_end_delta":end_delta,"passes_both":preferred and retained}
