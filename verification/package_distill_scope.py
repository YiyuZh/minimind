"""Independently recompute exact, abstention and paired scores from the two frozen evaluation sets."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")


def main(raw, transfer, previous, out):
    out.mkdir(parents=True, exist_ok=True)
    matrix = read(raw/"matrix.json")
    plan = matrix["plan"]
    assert digest(transfer) == plan["holdout_sha256"]
    data = {"transfer": transfer, "previous": previous}
    document = {"plan": plan, "datasets":{k:{"rows": len(p.read_bytes().splitlines()), "sha256":digest(p)} for k,p in data.items()},
                "runs":{}, "answer_files":{}, "total_raw_conditions":0, "total_generations":0}
    for order, seed in plan["seeds"]:
        block = f"o{order}_s{seed}"
        file = out/("distill_scope_answers_"+block+".jsonl")
        trace = {}
        with file.open("w", encoding="utf-8", newline="\n") as stream:
            for arm in plan["arms"]:
                key = block+"_"+arm
                rec = matrix["runs"][key]
                steps = rec["trace"]
                assert len(steps) == 32 and sum(r["visible"] for r in steps) == 272
                counts = [(r["all"], r["visible"]) for r in steps]
                if trace:
                    assert counts == trace["counts"]
                trace["counts"] = counts
                for r in steps:
                    ratio = r["visible"]/r["all"]
                    assert abs(r["kl_all"]-ratio*r["kl_visible"]-(1-ratio)*r["kl_structure"]) < .0001
                    wanted = {"ce":r["kl_all"], "all":r["kl_all"], "visible":r["kl_visible"],
                              "visible_sum":r["kl_visible"]*ratio,"all_scaled":r["kl_all"]*ratio}[arm]
                    assert abs(r["kl_used"]-wanted)<.00001
                summary = {"weight_sha256":rec["weight_sha256"],"trace":steps}
                if (order,seed,arm)==(42,42,"all"):
                    assert rec["max_difference_from_native_all_weight"] == 0
                    summary["max_difference_from_unmodified_native_trainer"] = 0
                for ds, path in data.items():
                    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
                    report = read(raw/(key+"-"+ds+".json"))
                    s = report["summary"]
                    assert s == rec[ds] and report["settings"]["cases_sha256"] == digest(path)
                    c = Counter(); by_domain = {}; pair_scores = {}
                    for pair in report["candidate_scores"]:
                        for mode in ("ranked","reversed"):
                            preference = []
                            for i, w in enumerate(pair[mode]):
                                scores = w["scores"]
                                margin = scores[i]["log_probability"] - scores[1-i]["log_probability"]
                                preference.append(margin > 0)
                                pair_scores.setdefault(pair["case_ids"][i], {})[mode] = {
                                    "canonical":pair["candidates"],"logp":[v["log_probability"] for v in scores],
                                    "tokens_with_eos":[v["tokens_including_eos"] for v in scores],"gold_margin":margin}
                            c[mode+"_both_preferred"] += all(preference)
                    for row, orig in zip(report["cases"],cases,strict=True):
                        assert row["id"] == orig["id"] and row["passages"] == orig["passages"][:2]
                        required = set(row["support_ids"])
                        complete = bool(required) and required.issubset(row["found_support_ids"])
                        runs = row["runs"]
                        exact = runs["ranked"]["exact_answer"]
                        abstain = runs["ranked"]["abstained"]
                        withdraw = runs["without_support"]["abstained"]
                        if complete:
                            counters = {"cases":1,"ranked_exact":exact,"reversed_exact":runs["reversed"]["exact_answer"],
                                        "ranked_abstained":abstain,"abstained_after_removal":withdraw,
                                        "ranked_exact_and_abstained_after_removal":exact and withdraw}
                            c.update(counters)
                            domain = row["id"].removeprefix("transfer-").split("-")[0]
                            by_domain.setdefault(domain,Counter()).update(counters)
                        emitted = {m:{k:r[k] for k in ("source_ids","raw","answer","finish","exact_answer","abstained")}
                                   for m,r in runs.items()}
                        stream.write(json.dumps({"arm":arm,"dataset":ds,"id":row["id"],"runs":emitted,
                                                 "pair_scores":pair_scores.get(row["id"])},ensure_ascii=False)+"\n")
                        document["total_raw_conditions"] += len(emitted)
                    for metric in ("cases","ranked_exact","reversed_exact","ranked_abstained","abstained_after_removal","ranked_exact_and_abstained_after_removal"):
                        assert c[metric]==s["answerable"][metric]
                    for mode in ("ranked","reversed"):
                        assert c[mode+"_both_preferred"] == s["candidate_preferences"][mode]["both_preferred"]
                    document["total_generations"] += s["generation"]["calls"]
                    summary[ds] = {"summary":s,"by_domain":by_domain}
                document["runs"][key]=summary
        document["answer_files"][file.name] = digest(file)
    assert len(matrix["runs"]) == len(document["runs"]) == 20
    assert document["total_raw_conditions"] == (48+30)*3*20
    save(out/"distill_scope_observations.json", document)
    print(document["total_raw_conditions"], document["total_generations"], len(document["runs"]))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
