"""Rebuild case, query, fact and eight-generation counts from native CLI outputs."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys
from binding_train import read, save, digest

MODES=("ranked","reversed")


def encode(value):
    return (json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()


def compress(path, lines):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw,filename="",mode="wb",compresslevel=9,mtime=0) as f:
            for v in lines: f.write(encode(v))


def package(study, out):
    out.mkdir(parents=True,exist_ok=True)
    plan=read(study/"inputs/plan.json");ev=read(study/"evaluation.json");trained=read(study/"training.json")
    inputrows=[json.loads(l) for l in (study/"inputs/held.jsonl").read_text("utf8").splitlines()]
    assert len(ev["checkpoints"])==20 and ev["signature"]["training_sha256"]==digest(study/"training.json")
    results={}; observations=[]
    for tag,entry in ev["checkpoints"].items():
        report=study/"reports"/(tag+".json")
        assert digest(report)==entry["report_sha256"]
        r=read(report)
        assert r["summary"]==entry["summary"] and r["settings"]["cases_sha256"]==plan["inputs"]["held.jsonl"]
        scoremap=defaultdict(dict)
        for axis,src in (("facts","candidate_scores"),("query","query_candidate_scores")):
            for pair in r[src]:
                for mode in MODES:
                    for i,(rid,world) in enumerate(zip(pair["case_ids"],pair[mode],strict=True)):
                        scores=dict(zip(pair["candidates"],world["scores"],strict=True))
                        if axis=="facts": scoremap[rid][mode]=scores
                        else: assert scoremap[rid][mode]==scores
        generated={}; cases={}; counts=Counter(); fields=defaultdict(Counter); ids=defaultdict(list)
        for case,measured in zip(inputrows,r["cases"],strict=True):
            rid=case["id"]
            assert rid==measured["id"] and case["passages"]==measured["passages"]
            chosen={p["id"] for p in case["passages"][:2]}
            found=chosen.intersection(case["support_ids"])
            assert found==set(measured["found_support_ids"])
            full=set(case["support_ids"]).issubset(chosen)
            counts["source_annotations"]+=len(case["support_ids"]);counts["source_annotations_found"]+=len(found)
            counts["complete" if full else "missing"]+=1
            got={}
            for mode,run in measured["runs"].items():
                exact=run["finish"]!="length" and run["answer"] in case["answers"]
                abstain=run["finish"]!="length" and run["answer"]==measured["abstain"]
                assert exact==run["exact_answer"] and abstain==run["abstained"]
                got[mode]={k:run[k] for k in ("raw","answer","finish","input_tokens","output_tokens","source_ids","exact_answer","abstained")}
            casekey=rid.split("-")[1]
            if full:
                for key in ("query_pair_id","pair_id"):ids[key,case[key]].append(rid)
                is_rank=got["ranked"]["exact_answer"]
                both=all(got[m]["exact_answer"] for m in MODES)
                counts["ranked_exact"]+=is_rank;counts["both_orders_exact"]+=both
                counts["joint"]+=both and got["without_support"]["abstained"]
                fields[casekey]["ranked_correct"]+=is_rank
                counts["false_abstentions"]+=got["ranked"]["abstained"]
            else:
                counts["partial_abstentions"]+=got["ranked"]["abstained"]
            generated[rid]=got; cases[rid]=case
            observations.append(dict(tag=tag,id=rid,runs=got,candidate_scores=scoremap.get(rid,{})))
        assert (counts["complete"],counts["missing"])==(80,16)
        assert counts["ranked_exact"]==r["summary"]["answerable"]["ranked_exact"]
        assert counts["partial_abstentions"]==r["summary"]["missing_in_top_k"]["ranked_abstained"]
        axes={}
        for key,axis in (("query_pair_id","query"),("pair_id","facts")):
            exact=preferred=shift=same=completed=all_abstained=0
            deltas=[]; hits=[]
            for (attr,groupid),members in ids.items():
                if attr!=key: continue
                assert len(members)==2
                gold=[cases[m]["answers"][0] for m in members]
                assert gold[0]!=gold[1]
                correct=all(generated[m][mode]["exact_answer"] for m in members for mode in MODES)
                margins={}
                for mode in MODES:
                    margins[mode]=[scoremap[m][mode][gold[i]]["log_probability"]-scoremap[m][mode][gold[1-i]]["log_probability"] for i,m in enumerate(members)]
                shifts=[sum(v) for v in margins.values()]
                positive=all(t>0 for t in shifts)
                preference=all(v>0 for values in margins.values() for v in values)
                exact+=correct; preferred+=preference; shift+=positive; deltas.extend(shifts)
                complete=all(generated[m][mode]["finish"]!="length" for m in members for mode in MODES)
                completed+=complete
                all_abstained+=complete and all(generated[m][mode]["abstained"] for m in members for mode in MODES)
                same+=complete and all(all(generated[m][mode]["answer"] and not generated[m][mode]["abstained"] for m in members) and
                                      generated[members[0]][mode]["answer"]==generated[members[1]][mode]["answer"] for mode in MODES)
                if correct:hits.append(groupid)
                fields[members[0].split("-")[1]][axis+"_four_exact"]+=correct
            expected=r["summary"]["changed_queries"]["paired_orders"] if axis=="query" else r["summary"]["paired_orders"]
            assert expected==dict(eligible_pairs=40,generated_exact=exact,scored_pairs=40,preferred=preferred,positive_log_odds_shift=shift)
            axes[axis]=dict(expected,completed_pairs=completed,always_abstained=all_abstained,same_completed_nonabstention_in_both_orders=same,
                            median_differential_gold_log_odds=statistics.median(deltas),correct_pair_ids=hits)
        groups=defaultdict(list)
        for rid,case in cases.items():
            if "pair_id" in case: groups[rid.rsplit("-",2)[0]].append(rid)
        assert len(groups)==20 and all(len(v)==4 for v in groups.values())
        eight=sum(all(generated[r][mode]["exact_answer"] for r in members for mode in MODES) for members in groups.values())
        results[tag]={"weight_sha256":entry["weight_sha256"],"summary":dict(counts),"axes":axes,"all_eight":eight,"fields":fields,
                      "generation":r["summary"]["generation"]}
    contrasts={}
    for seed in plan["training"]["seeds"]:
        n,al,rev,ref,bad=[results[f"{mode}-{seed}"] for mode in ("native","aligned","reversed","reference","wrong_reference")]
        def diff(a,b):
            return {"query_pairs":a["axes"]["query"]["generated_exact"]-b["axes"]["query"]["generated_exact"],
                    "fact_pairs":a["axes"]["facts"]["generated_exact"]-b["axes"]["facts"]["generated_exact"],
                    "partial_refusals":a["summary"]["partial_abstentions"]-b["summary"]["partial_abstentions"],
                    "ranked_exact":a["summary"]["ranked_exact"]-b["summary"]["ranked_exact"]}
        contrasts[str(seed)]={"aligned_minus_native":diff(al,n),"aligned_minus_reverse":diff(al,rev),"reference_minus_wrong":diff(ref,bad)}
    rows=[r["aligned_minus_native"] for r in contrasts.values()]
    passes=(sum(r["query_pairs"]>=2 for r in rows)>=2 and min(r["query_pairs"] for r in rows)>=0 and
            min(r["fact_pairs"] for r in rows)>=-2 and min(r["partial_refusals"] for r in rows)>=-2)
    assert len(observations)==1920
    compress(out/"case-observations.jsonl.gz",observations)
    save(out/"outcomes.json",{"plan_sha256":digest(study/"inputs/plan.json"),"native_evaluator":ev["signature"]["evaluator"],
         "cases":96,"models":20,"model_case_observations":len(observations),"observations_sha256":digest(out/"case-observations.jsonl.gz"),
         "uncompressed_observations_sha256":hashlib.sha256(b"".join(encode(x) for x in observations)).hexdigest(),
         "preregistered_comparison_passed":passes,"contrasts":contrasts,"checkpoints":results,
         "training_parameter_controls":trained["references"]})
    print("checked 20 models and 1920 case records; primary",passes,contrasts,flush=True)


if __name__=="__main__":
    package(*(Path(v).resolve() for v in sys.argv[1:3]))
