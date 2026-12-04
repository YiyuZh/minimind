"""Measure annotation semantics on the public split and replay the previous single-quote files."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from prepare import as_span, gold_sentences, load_dataset, write

HERE = Path(__file__).resolve().parent


def structural(rows, convert, training_target):
    totals = Counter()
    sizes = Counter()
    for row in rows:
        ctx, facts = gold_sentences(row)
        if not facts or any(not ctx[f["title"]][f["sentence_index"]].strip() for f in facts):
            totals["unavailable_source_sentence"] += 1
            continue
        answer = row["answer"].strip()
        assert answer
        quotes = [as_span(f) for f in facts]
        sizes[len(quotes)] += 1
        views = [quotes] + [quotes[:i] + quotes[i+1:] for i in range(len(quotes))]
        for i, shown in enumerate(views):
            base = {"id":row["id"], "question":row["question"], "answers":[answer], "abstain":"资料不足", "passages":shown}
            flat = dict(base, answer_spans={answer:quotes})
            joint = dict(base, answer_span_sets={answer:[quotes]})
            a, b = convert([(1, flat), (2, joint)])
            ranks = {p["id"]: n for n,p in enumerate(a["passages"],1)}
            left = training_target(a, ranks)
            right = training_target(b, ranks)
            if i == 0:
                assert len(left["sources"]) == 1 and len(right["sources"]) == len(quotes)
                totals["indexed_questions"] += 1
                totals["multiple_published_facts"] += len(quotes) > 1
            else:
                assert not right["sources"]
                assert bool(left["sources"]) == (len(quotes) > 1)
                totals["single_fact_deletions"] += 1
                totals["flat_still_answers_after_deletion"] += bool(left["sources"])
                totals["joint_still_answers_after_deletion"] += bool(right["sources"])
    assert totals["indexed_questions"] + totals["unavailable_source_sentence"] == len(rows)
    return {"totals":dict(totals), "distinct_fact_count":dict(sorted(sizes.items()))}


def replay_public(product, inputs, out, parquet):
    sys.path.insert(0, str(product / "scripts"))
    from prepare_retrieval_spans import convert, prepare
    from prepare_retrieval_sft import export_sft, training_target
    from eval_retrieval import evaluate, read_cases

    stats = {"hotpot_structural":structural(load_dataset(parquet), convert, training_target)}
    study, previous = {}, {}
    with TemporaryDirectory() as directory:
        td = Path(directory)
        for split, n in (("train",128),("held",96)):
            cases = read_cases(inputs / (split + ".jsonl"))[0]
            for policy,suffix in (("flat","-flat"),("joint","")):
                source = inputs / (split + suffix + ".jsonl")
                for order in ("ranked","reversed"):
                    output = td / "sft.jsonl"
                    counts = export_sft(source, output, order=order, missing="abstain")
                    exported = [json.loads(line)["conversations"][-1]["content"] for line in output.read_bytes().splitlines()]
                    assert len(cases) == len(exported) == counts["written"] == n
                    by_view = {}
                    for case, content in zip(cases, exported, strict=True):
                        view = case["id"].split("/")[-1]
                        scored = evaluate([case],3,lambda _:{"answer":content,"finish":"eos"},local_labels=True)["cases"][0]["runs"][order]
                        entry = by_view.setdefault(view,Counter())
                        entry.update(rows=1,exact_supported=scored["answer_and_sources_exact"],refused=scored["empty_source_abstention"])
                        if view in ("both","both_other"):
                            assert scored["answer_and_sources_exact"] == (policy == "joint")
                        else:
                            assert scored["empty_source_abstention"] == (policy == "joint" or view == "neither")
                    study[f"{split}/{policy}/{order}"] = {"counts":counts, "by_view":{k:dict(v) for k,v in by_view.items()}}
        old = HERE.parent / "retrieval_context_budget/prepared.zip"
        with ZipFile(old) as z:
            for mode in ("leading","query"):
                for split in ("train","held"):
                    key = mode + "/" + split
                    source, target = td / "spans", td / "cases"
                    source.write_bytes(z.read(key + "-spans.jsonl"))
                    prepare(source,target)
                    assert target.read_bytes() == z.read(key + "-grounded.jsonl"),key
                    previous[key] = {"rows":len(target.read_bytes().splitlines()),"sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
        prior = HERE.parent/"retrieval_supervision"
        sys.path.insert(0,str(prior))
        from replay_export import replay_training_layouts
        with ZipFile(old) as z:
            raw = list(map(json.loads,z.read("query/train.jsonl").splitlines()))
        layouts = replay_training_layouts(raw,td,export_sft)
    stats.update(reviewed_panel=study, prior_span_files=previous, prior_fitted_exports=layouts)
    write(out,stats)
    print(stats["hotpot_structural"], {k:v["counts"] for k,v in study.items() if k.endswith("ranked")}, len(previous),len(layouts))


if __name__ == "__main__":
    replay_public(*(Path(v).resolve() for v in sys.argv[1:5]))
