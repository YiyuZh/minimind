"""Replay the DRCD river question against its shared and answer-linked reference annotations."""
import importlib.util
import json
from pathlib import Path
import sys

from real_train import EVALUATOR, save

PARENT = "8067583d60f1e1a8fb82a2a1b4755e30f2238eb8"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem,path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def compare(full, parent, candidate):
    case = next(c for line in full.read_bytes().splitlines() if (c:=json.loads(line))["id"]=="3206-6-1")
    mapping = case["answer_support_sets"]
    source = "drcd/6509-3"
    assert [source] in mapping["烏蘇里江"] and [source] not in mapping["牡丹江"]
    union = sorted({tuple(g) for groups in mapping.values() for g in groups})
    shared = dict(case,answers=list(mapping),support_sets=[list(g) for g in union])
    del shared["answer_support_sets"]
    shown = [p["id"] for p in case["passages"]]
    assert source in shown and "drcd/3206-6" not in shown
    before,after = module(parent),module(candidate)
    trials = []
    for value in mapping:
        for ids in ([],*([p] for p in shown),["drcd/3206-6"],shown[:2]):
            raw = json.dumps({"sources":ids,"answer":value},ensure_ascii=False,separators=(",",":"))
            def respond(messages):
                return dict(prompt=messages[-1]["content"],raw=raw,answer=raw,finish="eos",input_tokens=0,output_tokens=0)
            old = before.evaluate([shared],3,respond,citations=True)
            new = after.evaluate([case],3,respond,citations=True)
            exact = set(ids).issubset(shown) and set(ids) in [set(g) for g in mapping[value]]
            joined = {}
            for order in ("ranked","reversed"):
                a,b = (report["cases"][0]["runs"][order] for report in (old,new))
                assert a["exact_answer"] == b["exact_answer"] and a["citations_exact"] == b["citations_exact"]
                assert a["prompt"] == b["prompt"] and b["answer_and_sources_exact"] == exact
                assert new["summary"]["citations"][order]["crossed_answer_and_sources"] == int(a["answer_and_sources_exact"] and not exact)
                joined[order] = [a["answer_and_sources_exact"],b["answer_and_sources_exact"]]
            trials.append(dict(answer=value,cited=ids,old_joint=joined["ranked"][0],new_joint=joined["ranked"][1]))
    removed = [t for t in trials if t["old_joint"] and not t["new_joint"]]
    assert len(removed)==1 and (removed[0]["answer"],removed[0]["cited"]) == ("牡丹江",[source])
    return dict(case=case["id"],parent=PARENT,candidate=EVALUATOR,ranked_sources=shown,answer_support_sets=mapping,
                supplied_replies=len(trials),orders=["ranked","reversed"],replies=trials)


if __name__ == "__main__":
    full,parent,candidate,output = (Path(x) for x in sys.argv[1:5])
    result = compare(full,parent,candidate)
    save(output,result)
    print(result["case"],result["supplied_replies"],"supplied replies per order")
