"""Recount 16 real BM25 outputs on the native CLI from compact generated strings or full reports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from corpus_retrieval import STRATA, measure
from label_plan import digest, prior
from score_labels import MODES, observe, raw_read

HERE = Path(__file__).resolve().parent
TAGS = ("released-source","released-local","student-local")


def collect(directory, fixture, results):
    cases = [json.loads(t) for t in fixture.read_bytes().splitlines()]
    compact = {}
    published = json.loads((HERE/"corpus-receipts.json").read_bytes())
    assert set(published) == set(TAGS)
    for tag in TAGS:
        local = tag.endswith("local")
        path = directory/(tag+".json")
        assert published[tag]["report_sha256"] == prior.sha(path)
        report = json.loads(path.read_bytes())
        settings = report["settings"]
        assert settings["cases_sha256"] == results["native_fixture_sha256"] == prior.sha(fixture)
        assert (settings.get("retrieval_citation_labels") == "local") == local
        assert settings["retrieval_citations"] and settings["retrieval_k"]==3 and settings["max_new_tokens"]==48
        assert settings["weight"] == ("trial" if tag.startswith("student") else "full_sft")
        outputs = compact[tag] = {}
        assert len(cases) == len(report["cases"]) == 16
        for c,r in zip(cases,report["cases"],strict=True):
            assert all(c[k] == r[k] for k in c)
            rows = outputs[c["id"]] = {}
            for m in MODES:
                hit = observe(c,r,m,local)
                g = r["runs"][m]
                rows[m] = {"raw":hit["raw"],"finish":hit["finish"],"input_tokens":g["input_tokens"],
                           "output_tokens":g["output_tokens"],"prompt_sha256":digest(g["prompt"].encode())}
    return compact


def recount(fixture, manifest, compact):
    cases = [json.loads(x) for x in fixture.read_bytes().splitlines()]
    assert prior.sha(fixture) == manifest["native_fixture_sha256"]
    strata = {qid:g for g,ids in manifest["native_sample"].items() for qid in ids}
    assert len(strata) == len(cases) == 16 and set(compact) == set(TAGS)
    out = {}
    for tag,outputs in compact.items():
        assert set(outputs) == set(strata)
        by_group = {s:{m:Counter() for m in MODES} for s in STRATA}
        for c in cases:
            docs = c["passages"]
            labels = {p["id"]:chr(65+i) for i,p in enumerate(docs)}
            named = c
            if tag.endswith("local"):
                named = dict(c,passages=[dict(p,id=labels[p["id"]]) for p in docs],
                             support_ids=[labels.get(k,"absent/"+k) for k in c["support_ids"]])
            for mode in MODES:
                item = outputs[c["id"]][mode]
                v = raw_read(named,mode,item["raw"],item["finish"],True)
                counts = by_group[strata[c["id"]]][mode]
                counts.update({"conditions":1, "valid":v["status"]=="valid","length":item["finish"]=="length",
                               "exact_value":v["exact"], "grounded_value":v["joint"],"empty_refusal":v["empty"],
                               "accepted_span_in_raw":any(ans in item["raw"] for ans in c["answers"]),
                               "unknown_source":not set(v["ids"])<=set(v["shown"])})
        out[tag] = by_group
    return out



def review_results(fixture, overlaps, compact):
    labels = json.loads((HERE/"corpus-relevance.json").read_bytes())["cases"]
    assert set(labels) == set(overlaps) and len(labels) == 12
    alternatives = {}
    for qid,item in labels.items():
        c = overlaps[qid]
        sources = {p["id"]:p["text"] for p in c["passages"]}
        mapping = item["supports_by_passage"]
        assert set(mapping) <= set(sources)
        for pid,answers in mapping.items():
            assert answers and all(v in c["answers"] and v in sources[pid] for v in answers)
        alternatives[qid] = mapping
    corrections = sum(bool(m) for m in alternatives.values())
    totals = {}
    for tag, outputs in compact.items():
        counts = {m:Counter() for m in ("ranked","reversed")}
        for c in (json.loads(b) for b in fixture.read_bytes().splitlines()):
            docs = c["passages"]
            all_ids = {p["id"] for p in docs}
            extra = alternatives.get(c["id"],{})
            valid = {pid:set(c["answers"]) for pid in c["support_ids"]}
            valid.update({pid:set(a) for pid,a in extra.items()})
            enough = bool(all_ids.intersection(valid))
            local = tag.endswith("local")
            names = {chr(65+i):p["id"] for i,p in enumerate(docs)}
            for mode in counts:
                item = outputs[c["id"]][mode]
                readout = raw_read(c,mode,item["raw"],item["finish"],True)
                emitted = [names.get(s) for s in readout["ids"]] if local else readout["ids"]
                joint = (readout["status"] == "valid" and len(emitted)==1 and emitted[0] in all_ids
                         and readout["answer"] in valid.get(emitted[0],set()))
                counts[mode].update({"conditions":1,"reviewed_evidence_visible":enough,
                                     "joint_with_reviewed_evidence":joint,"no_reviewed_evidence":not enough,
                                     "empty_refusal_without_reviewed_evidence":not enough and readout["empty"]})
        totals[tag] = counts
    return {"screened":len(overlaps),"additional_supported_questions":corrections,
            "additional_supporting_passages":sum(map(len,alternatives.values())),
            "overlap_without_confirmed_alternative":len(overlaps)-corrections,"native_sample":totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--collect",type=Path,help="directory with the three full native CLI reports")
    opts = parser.parse_args()
    registered = json.loads((HERE/"corpus-results.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/"fixture.jsonl"
        overlaps = {}
        assert measure(opts.dataset,f,overlaps) == registered
        path = HERE/"corpus-generations.json"
        if opts.collect:
            compact = collect(opts.collect,f,registered)
            prior.save(path,compact)
        else:
            compact = json.loads(path.read_bytes())
        values = recount(f,registered,compact)
        reviewed = review_results(f,overlaps,compact)
        if opts.collect:prior.save(HERE/"corpus-reviewed-scores.json",reviewed)
        else:assert json.loads((HERE/"corpus-reviewed-scores.json").read_bytes()) == reviewed
    if opts.collect:prior.save(HERE/"corpus-native-scores.json",values)
    else:assert values == json.loads((HERE/"corpus-native-scores.json").read_bytes())
    print(json.dumps({tag:{s:c["ranked"] for s,c in g.items()} for tag,g in values.items()},ensure_ascii=False))
