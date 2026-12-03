"""Replay the same supplied answer and label under document and offset annotations."""
import json
from pathlib import Path
import sys


def load_json(path):
    return json.loads(path.read_bytes())


def replay(scripts, inputs, clauses, output):
    sys.path.insert(0, str(scripts))
    from eval_retrieval import evaluate, read_cases
    labels = load_json(inputs / "labels.json")
    reviewed = load_json(clauses)["questions"]
    results = {}
    for method in ("leading", "query"):
        windows = {r["id"]:r for r in map(json.loads, (inputs/method/"held-spans.jsonl").read_bytes().splitlines())}
        grounded, _ = read_cases(inputs / method / "held-grounded.jsonl")
        document, _ = read_cases(inputs / method / "held.jsonl")
        cases = {}
        for anchored, coarse in zip(grounded, document, strict=True):
            if not anchored["id"].endswith("-yes"):
                continue
            qid = anchored["sufficiency_pair_id"]
            label = labels[method + "/" + anchored["id"]]
            rank = [p["id"] for p in coarse["passages"]].index(label["source"])
            visible = coarse["passages"][rank]["text"]
            answer = label["primary"]
            citation = chr(65 + rank)
            def respond(messages):
                return {"answer":json.dumps({"sources":[citation], "answer":answer}, ensure_ascii=False),
                        "finish":"eos", "prompt":messages}
            counts = []
            prompts = []
            for case in (coarse, anchored):
                positive_view = {k:v for k,v in case.items() if k != "sufficiency_pair_id"}
                one = evaluate([positive_view], 3, respond, local_labels=True)["cases"][0]["runs"]
                counts.append([one[k]["answer_and_sources_exact"] for k in ("ranked", "reversed")])
                prompts.append([one[k]["prompt"] for k in ("ranked","reversed")])
            assert prompts[0] == prompts[1] and counts[0] == [True,True]
            assert counts[1] == [label["primary_anchored"]] * 2
            case = {"rank":rank+1, "document_joint":counts[0], "character_string_in_passage":answer in visible,
                    "annotated_occurrence_joint":counts[1]}
            if qid in reviewed:
                quote = reviewed[qid]["quote"]
                found = False
                for chunk in windows[anchored["id"]]["passages"]:
                    offset = quote["start"] - chunk["start"]
                    if chunk["source_id"] == quote["source_id"] and offset >= 0:
                        found |= chunk["text"][offset:offset + len(quote["text"])] == quote["text"]
                assert found == reviewed[qid]["covers"][method]
                case["reviewed_clause_covered"] = found
            cases[qid] = case
        results[method] = {"cases":cases, "positive_questions":len(cases),
            "document_id":sum(v["document_joint"][0] for v in cases.values()),
            "answer_string":sum(v["character_string_in_passage"] for v in cases.values()),
            "annotated_occurrence":sum(v["annotated_occurrence_joint"][0] for v in cases.values()),
            "reviewed_clause":sum(v.get("reviewed_clause_covered",False) for v in cases.values()),
            "reviewed_questions":len(reviewed)}
    output.write_bytes((json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    replay(*(Path(v).resolve() for v in sys.argv[1:]))
