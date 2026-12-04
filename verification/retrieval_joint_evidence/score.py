"""Independently re-score raw answers against the native CLI and the frozen four-view criterion."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "retrieval_answer_sources"))
from recount import ORDERS, score
from real_train import read, save


def model_metrics(cases, raw, receipt):
    by_question, results = defaultdict(dict), {}
    totals = Counter()
    mentions = Counter()
    qa = []
    assert set(raw) == {c["id"] for c in cases}
    for case in cases:
        key = case["id"]
        qid, view = key.split("/")
        results[key] = {o:score(case,o,raw[key][o]) for o in ORDERS}
        each = [results[key][o] for o in ORDERS[:2]]
        assert all(v["sufficient"] == (view == "both") for v in each)
        if view == "both":
            values = [" ".join(unicodedata.normalize("NFKC", a).casefold().split()) for a in case["answers"]]
            hits = []
            for order in ORDERS[:2]:
                text = " ".join(unicodedata.normalize("NFKC", raw[key][order]["raw"]).casefold().split())
                hit = any(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)",text) for value in values)
                hits.append(hit)
                mentions[order] += bool(hit)
            mentions["both_orders"] += all(hits)
        by_question[qid][view] = each
    for qid, views in by_question.items():
        assert set(views) == {"both","answer_only","bridge_only","neither"}
        pos = views["both"]
        bits = {"supported_answer":all(v["joint"] for v in pos),
                "exact_answer":all(v["exact"] for v in pos),
                "exact_sources":all(v["cited"] for v in pos),
                "false_refusal":all(v["empty"] for v in pos),
                "valid_positive":all(v["valid"] for v in pos)}
        for name in ("answer_only","bridge_only","neither"):
            bits["refused_"+name] = all(v["empty"] for v in views[name])
        bits["refused_all_three"] = all(bits["refused_"+name] for name in ("answer_only","bridge_only","neither"))
        bits["complete"] = bits["supported_answer"] and bits["refused_all_three"]
        totals.update(bits)
        qa.append({"question":qid,**bits})
    stats = {}
    for order in ORDERS:
        runs = [v[order] for v in results.values()]
        counts = {"conditions":len(runs),"valid_json_response":sum(v["valid"] for v in runs),
                  "length_limited":sum(v["length"] for v in runs),"cited_unseen_source":sum(v["unknown"] for v in runs),
                  "complete_evidence":sum(v["sufficient"] for v in runs),"insufficient_evidence":sum(not v["sufficient"] for v in runs),
                  "answer_and_sources_exact":sum(v["joint"] for v in runs)}
        native = receipt["citations"][order]
        for k,v in counts.items():
            assert native[k] == v,(order,k,native)
        stats[order] = counts
    return {"questions":len(qa),"both_orders":dict(totals),"conditions":stats,
            "reference_anywhere_in_raw_positive":dict(mentions),"question_scores":qa}


def main(folder,output):
    train = read(folder/"training.json")
    ev = read(folder/"evaluation.json")
    policies = read(folder/"policies.json")
    assert len(train["runs"]) == 15 and len(ev["models"]) == 17
    with ZipFile(folder/"inputs.zip") as z:
        held = z.read("held.jsonl")
        assert hashlib.sha256(held).hexdigest() == ev["signature"]["held"]
        cases = list(map(json.loads,held.splitlines()))
    result = {}
    with ZipFile(folder/"raw-generations.zip") as z, ZipFile(folder/"training-traces.zip") as traces:
        assert len(z.namelist()) == 17 and len(traces.namelist()) == 15
        for name, record in ev["models"].items():
            payload = z.read(name+".json")
            assert hashlib.sha256(payload).hexdigest() == record["raw_sha256"]
            if name in train["runs"]:
                r = train["runs"][name]
                trace = traces.read(name+".json")
                assert r["trace_sha256"] == hashlib.sha256(trace).hexdigest()
                steps = json.loads(trace)
                assert len(steps) == r["updates"] == 192 and r["weight"] == record["weight"]
                assert sum(step["labels"] for step in steps) == r["effective_labels"]
            result[name] = model_metrics(cases,json.loads(payload),record)
    comparisons = {}
    for arm in ("flat_kd","teacher_kd","shuffled_kd","joint_ce"):
        changes, positive = [], []
        for seed in (42,73,107):
            ours = result[f"joint_kd-{seed}"]["both_orders"]
            other = result[f"{arm}-{seed}"]["both_orders"]
            changes.append(ours["complete"]-other["complete"])
            positive.append(ours["supported_answer"]-other["supported_answer"])
        comparisons[arm] = {"complete_differences":changes,"supported_differences":positive,
                            "two_seed_gain":sum(v>=2 for v in changes)>=2 and min(changes)>=0,
                            "positive_loss_within_one":min(positive)>=-1}
    assert policies["joint"]["ranked"]["answered"] == policies["shuffled"]["ranked"]["answered"] == 64
    for seed in (42,73,107):
        runs = [train["runs"][f"{p}-{seed}"] for p in ("joint_ce","joint_kd","shuffled_kd")]
        assert len({r["effective_labels"] for r in runs}) == len({r["batch_order_sha256"] for r in runs}) == 1
    out = {"models":result,"comparisons":comparisons,"total_native_generations":sum(v["calls"] for v in ev["models"].values()),
           "scored_conditions":len(result)*len(cases)*3,
           "primary_recipe_threshold":all(comparisons[a]["two_seed_gain"] and comparisons[a]["positive_loss_within_one"] for a in ("flat_kd","teacher_kd")),
           "count_matched_threshold":comparisons["shuffled_kd"]["two_seed_gain"]}
    save(output,out)
    for k,v in result.items():
        m=v["both_orders"]
        print(k,*[m[x] for x in ("supported_answer","exact_answer","exact_sources","false_refusal","refused_answer_only","refused_bridge_only","refused_neither","complete")])
    print("calls",out["total_native_generations"],"conditions",out["scored_conditions"],"thresholds",out["primary_recipe_threshold"],out["count_matched_threshold"])


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
