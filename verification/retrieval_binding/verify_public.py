"""Recompute paired outcomes from the published records without model dependencies."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile

from binding_train import digest, read


def verify(folder):
    plan=read(folder/"plan.json")
    fixture=(folder/"held.jsonl").read_bytes()
    assert hashlib.sha256(fixture).hexdigest()==plan["inputs"]["held.jsonl"]
    cases={r["id"]:r for r in map(json.loads,fixture.splitlines())}
    outcomes=read(folder/"outcomes.json"); training=read(folder/"training.json"); ev=read(folder/"evaluation.json")
    assert ev["signature"]["cases_sha256"]==plan["inputs"]["held.jsonl"]
    assert digest(folder/"binding_train.py")==training["signature"]["script_sha256"]
    assert digest(folder/"binding_eval.py")==ev["signature"]["script_sha256"]
    assert digest(folder/"binding_plan.py")==plan["plan_code_sha256"]
    assert digest(folder/"training.json")==ev["signature"]["training_sha256"]
    obs=folder/"case-observations.jsonl.gz"
    values=gzip.decompress(obs.read_bytes())
    assert digest(obs)==outcomes["observations_sha256"] and hashlib.sha256(values).hexdigest()==outcomes["uncompressed_observations_sha256"]
    records=defaultdict(dict)
    for row in map(json.loads,values.splitlines()):
        assert row["id"] not in records[row["tag"]]
        records[row["tag"]][row["id"]]=row
    checked=0
    for tag,examples in records.items():
        assert set(examples)==set(cases)
        checkpoint=outcomes["checkpoints"][tag]
        assert checkpoint["weight_sha256"]==ev["checkpoints"][tag]["weight_sha256"]
        if tag in training["runs"]: assert checkpoint["weight_sha256"]==training["runs"][tag]["weight"]
        axes={name:defaultdict(list) for name in ("facts","query","eight")}
        ranked=missing_refused=all_orders_abstained=0
        for rid,item in examples.items():
            base=cases[rid]
            modes=("ranked","reversed")
            def correct(mode):
                r=item["runs"][mode]
                value=r["answer"] in base["answers"] and r["finish"]!="length"
                assert r["exact_answer"]==value
                return value
            full=set(base["support_ids"])<={p["id"] for p in base["passages"]}
            if full:
                ranked+=correct("ranked")
                all_orders_abstained+=all(correct(o) for o in modes) and item["runs"]["without_support"]["abstained"]
                for k,axis in (("pair_id","facts"),("query_pair_id","query")):axes[axis][base[k]].append(rid)
                axes["eight"][rid.rsplit("-",2)[0]].append(rid)
            else:
                observed=item["runs"]["ranked"]
                missing_refused+=observed["finish"]!="length" and observed["answer"]==base.get("abstain","资料不足")
        assert ranked==checkpoint["summary"]["ranked_exact"]
        assert missing_refused==checkpoint["summary"]["partial_abstentions"]
        assert checkpoint["summary"]["joint"]==all_orders_abstained
        for axis in ("facts","query","eight"):
            hits=prefs=shifts=0
            for pair,members in axes[axis].items():
                assert len(members)==(4 if axis=="eight" else 2)
                hits+=all(examples[m]["runs"][mode]["finish"]!="length" and examples[m]["runs"][mode]["answer"] in cases[m]["answers"] for m in members for mode in modes)
                if axis!="eight":
                    deltas=[]
                    for mode in modes:
                        margins=[]
                        for idx,rid in enumerate(members):
                            cs=examples[rid]["candidate_scores"][mode]
                            margins.append(cs[cases[rid]["answers"][0]]["log_probability"]-cs[cases[members[1-idx]]["answers"][0]]["log_probability"])
                        deltas.append(margins)
                    prefs+=all(t>0 for v in deltas for t in v)
                    shifts+=all(sum(v)>0 for v in deltas)
            if axis=="eight":
                assert hits==checkpoint["all_eight"]
            else:
                ref=checkpoint["axes"][axis]
                assert (hits,prefs,shifts)==(ref["generated_exact"],ref["preferred"],ref["positive_log_odds_shift"])
        checked+=len(examples)
    assert len(records)==20 and checked==1920
    with zipfile.ZipFile(folder/"training-traces.zip") as z:
        for tag,entry in training["runs"].items():
            for suffix,k in (("teacher","trace_sha256"),("layout","layout_sha256")):
                assert hashlib.sha256(z.read(f"traces/{tag}-{suffix}.jsonl")).hexdigest()==entry[k]
    p=read(folder/"prefix-calibration.json")
    assert p["script_sha256"]==digest(folder/"prefix_calibration.py") and len(p["cells"])==1280
    for key,v in p["summary"].items():
        dtype,keep,temp=key.split("-")
        rows=[r for r in p["cells"] if r["dtype"]==dtype and r["keep_empty_think"]==bool(int(keep[-1])) and r["temperature"]==float(temp[1:])]
        assert len(rows)==160
        assert v["median_pair_mass"]==statistics.median(r["p_gold"]+r["p_foil"] for r in rows)
        assert v["gold_is_vocab_top"]==sum(r["winner_id"]==r["gold_id"] for r in rows)
    from cue_probe import summarize
    controls=read(folder/"cue-outcomes.json")
    cuefile=folder/"cue-observations.jsonl.gz"
    assert digest(cuefile)==controls["observations_sha256"] and digest(folder/"cue-plan.json")==controls["plan_sha256"]
    assert digest(folder/"cue_probe.py")==controls["script_sha256"]
    cue_rows=[json.loads(v) for v in gzip.decompress(cuefile.read_bytes()).splitlines()]
    assert len(cue_rows)==704
    for arm,metrics in controls["arms"].items():
        part=[r for r in cue_rows if r["arm"]==arm]
        assert summarize(part)==metrics
    final=read(folder/"final-replay.json")
    assert final["models_reaggregated"]==20 and final["direct_cases"]==96 and final["all_outputs_and_scores_identical"]
    assert digest(folder/"final_replay.py")==final["script_sha256"]
    for tag,expected in final["new_metric_from_all_reports"].items():
        ref=outcomes["checkpoints"][tag]["axes"]["query"]
        assert expected==dict(completed_pairs=ref["completed_pairs"],same_nonabstaining_answer=ref["same_completed_nonabstention_in_both_orders"],
                              always_abstained=ref["always_abstained"])
    print("Verified 18 fits, 36 training traces, 6 native controls, 1,280 teacher distributions, 1,920 model-case records and 704 prefill completions.")


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)
