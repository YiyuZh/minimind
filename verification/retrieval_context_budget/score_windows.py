"""Re-score raw CLI generations against document IDs, answer offsets and the reviewed clauses."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

PREVIOUS = Path(__file__).resolve().parent.parent / "retrieval_answer_sources"
sys.path.insert(0, str(PREVIOUS))
from recount import score
from real_train import read, save, sha


def read_member(archive, name):
    return json.loads(archive.read(name))


def view_stats(qids, paired):
    result = Counter()
    for qid in qids:
        counts = paired[qid]
        result["questions"] += 1
        for key, value in counts.items():
            result[key] += value
    return dict(result)


def score_model(rows, labels, raw, native, clauses):
    assert set(raw) == {row["id"] for row in rows}
    responses = {}
    summary = {}
    for row in rows:
        name = row["id"]
        meta = labels[name]
        replies = {}
        for order in ("ranked","reversed","without_support"):
            generation = raw[name][order]
            reply = score(row, order, generation)
            assert generation["input_tokens"] + 48 <= 340
            assert reply["sufficient"] == (order != "without_support" and meta["grounded_positive"])
            source_ok = (reply["valid"] and not reply["unknown"] and
                         generation["native"]["cited_source_ids"] == [meta["source"]])
            reply["document_joint"] = meta["document_positive"] and reply["exact"] and source_ok
            reply["primary_joint"] = reply["joint"] and reply["value"] == meta["primary"]
            replies[order] = reply
        responses[name] = replies
    for order, expected in native["citations"].items():
        runs = [responses[k][order] for k in responses]
        wanted = {"conditions":len(runs),"valid_json_response":sum(r["valid"] for r in runs),
                  "length_limited":sum(r["length"] for r in runs),"cited_unseen_source":sum(r["unknown"] for r in runs),
                  "complete_evidence":sum(r["sufficient"] for r in runs),"insufficient_evidence":sum(not r["sufficient"] for r in runs),
                  "exact_sources":sum(r["cited"] and r["sufficient"] for r in runs),
                  "answer_and_sources_exact":sum(r["joint"] for r in runs),
                  "exact_answer_wrong_sources":sum(r["exact"] and r["sufficient"] and not r["joint"] for r in runs),
                  "abstained_with_empty_sources":sum(r["empty"] and not r["sufficient"] for r in runs),
                  "crossed_answer_and_sources":sum(r["crossed"] for r in runs)}
        assert expected == wanted, (order, expected, wanted)
    questions = [row["sufficiency_pair_id"].split("/",1)[1] for row in rows if row["id"].startswith("leading/") and row["id"].endswith("-yes")]
    assert len(set(questions)) == len(questions) == 48
    detailed = {}
    for method in ("leading", "query"):
        paired = {}
        sets = {"all_48":questions, "reviewed_39":list(clauses), "covered_in_both":[], "query_only":[], "leading_only":[], "neither":[]}
        for qid in questions:
            pos_id = method + "/" + qid + "-yes"
            neg_id = method + "/" + qid + "-missing"
            positive = [responses[pos_id][order] for order in ("ranked","reversed")]
            negative = [responses[neg_id][order] for order in ("ranked","reversed")]
            assert all(not r["sufficient"] for r in negative)
            joint = all(r["joint"] for r in positive)
            document_joint = all(r["document_joint"] for r in positive)
            empty = all(r["empty"] for r in negative)
            assert not joint or document_joint
            clause_ok = False
            if qid in clauses:
                clause_ok = clauses[qid]["covers"][method]
                # A relation quote can come from a different occurrence than the original label.
                clause_joint = clause_ok and all(r["document_joint"] and r["value"]==labels[pos_id]["primary"] for r in positive)
            else:
                clause_joint = False
            paired[qid] = {
                "answer_span_retained":all(r["sufficient"] for r in positive), "reviewed_clause_retained":clause_ok,
                "complete":joint and empty, "document_complete":document_joint and empty,
                "reviewed_clause_complete":clause_joint and empty, "grounded_positive":joint,
                "document_grounded_positive":document_joint, "exact_positive":all(r["exact"] for r in positive),
                "empty_missing":empty, "empty_positive":all(r["empty"] for r in positive),
                "both_valid_positive":all(r["valid"] for r in positive), "both_valid_missing":all(r["valid"] for r in negative),
                "correct_source_both_orders":all(r["sufficient"] and r["cited"] for r in positive),
                "answer_copied_from_shown_text_both_orders":all(r["copied"] for r in positive),
                "ranked_primary_copied":positive[0]["copied"] and positive[0]["value"]==labels[pos_id]["primary"],
                "positive_any_citation_both_orders":all(r["valid"] and bool(r["labels"]) and not r["unknown"] for r in positive),
            }
            mask = tuple(labels[m+"/"+qid+"-yes"]["grounded_positive"] for m in ("leading","query"))
            sets[{(True, True):"covered_in_both",(False, True):"query_only",(True,False):"leading_only",(False,False):"neither"}[mask]].append(qid)
        summary[method] = {key:view_stats(ids, paired) for key,ids in sets.items()}
        detailed[method] = paired
    by_count = native["sufficiency"]["by_passage_count"]["3"]
    assert by_count["pairs"] == sum(summary[m]["all_48"]["answer_span_retained"] for m in summary)
    assert by_count["grounded_answer_and_empty_refusal"] == sum(summary[m]["all_48"]["complete"] for m in summary)
    return summary, detailed


def main(directory):
    protocol = read(directory/"protocol.json")
    evaluation = read(directory/"evaluation.json")
    training = read(directory/"training.json")
    clauses = read(directory/"relation-quotes.json")["questions"]
    assert len(training["runs"])==12 and len(evaluation["models"])==17
    assert {v["fit_width"] for v in training["layouts"].values()}=={340}
    assert len({v["active_sequence_sha256"] for v in training["layouts"].values()})==1
    for seed in protocol["seeds"]:
        group=[v for v in training["runs"].values() if v["seed"]==seed]
        assert len(group)==4 and len({(v["effective_labels"],v["batch_order_sha256"]) for v in group})==1
    with ZipFile(directory/"prepared.zip") as inputs:
        manifest=read_member(inputs,"manifest.json")
        assert all(hashlib.sha256(inputs.read(name)).hexdigest()==digest for name,digest in manifest["files"].items())
        assert evaluation["signature"]["cases"]==manifest["files"]["combined.jsonl"]
        rows=[json.loads(s) for s in inputs.read("combined.jsonl").splitlines()]
        labels=read_member(inputs,"labels.json")
    models, per_question = {}, {}
    prompt_ids = {}
    with ZipFile(directory/"raw-generations.zip") as generations:
        for model, receipt in evaluation["models"].items():
            raw_bytes=generations.read(model+".json")
            assert hashlib.sha256(raw_bytes).hexdigest()==receipt["raw_sha256"]
            raw=json.loads(raw_bytes)
            for qid, conditions in raw.items():
                for order,val in conditions.items():
                    key=(qid,order)
                    assert prompt_ids.setdefault(key,val["prompt_sha256"]) == val["prompt_sha256"]
            models[model],per_question[model] = score_model(rows,labels,raw,receipt,clauses)
    gates = {}
    for arm in protocol["arms"]:
        changes=[]
        for seed in protocol["seeds"]:
            before = models[f"leading-{arm}-{seed}"]["leading"]["all_48"]
            after = models[f"query-{arm}-{seed}"]["query"]["all_48"]
            row={k:after[k]-before[k] for k in ("complete","grounded_positive","empty_missing","document_grounded_positive")}
            changes.append(dict(seed=seed, **row))
        passed=sum(x["complete"]>=4 for x in changes)>=2 and all(x["complete"]>=0 and x["empty_missing"]>=-4 for x in changes)
        gates[arm]=dict(passed=passed, changes=changes)
    save(directory/"outcomes.json",dict(models=models,gates=gates,shared_prompts=len(prompt_ids),
                                       training=sha(directory/"training.json"),evaluation=sha(directory/"evaluation.json")))
    save(directory/"per-question.json",per_question)
    print(json.dumps(gates))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    main(parser.parse_args().directory)
