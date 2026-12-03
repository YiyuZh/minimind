"""Re-run the SFT exporter on the 384 frozen span-annotated rows and check its targets with the evaluator."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def replay_training_layouts(cases, directory, export_sft):
    policies = json.loads((HERE / "policy.json").read_bytes())["changed"]
    fitted = json.loads((HERE / "training.json").read_bytes())["layouts"]
    results = {}
    for name, labels in policies.items():
        source = directory / (name + ".jsonl")
        changed = set(labels)
        with source.open("w", encoding="utf8", newline="\n") as stream:
            for case in cases:
                row = {k: v for k, v in case.items() if k != "sufficiency_pair_id"}
                if row["id"] in changed:
                    row.update(answers=[], support_ids=[])
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        for order in ("ranked", "reversed"):
            file = directory / (name + "-" + order + ".jsonl")
            counts = export_sft(source, file, order=order, missing="abstain")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            assert counts == fitted[name]["counts"][order]
            assert digest == fitted[name][order]
            results[name + "-" + order] = {"counts": counts, "sha256": digest}
    return results


def run(product, out):
    sys.path.insert(0, str(product / "scripts"))
    from eval_retrieval import (
        CITATION_INSTRUCTION,
        evaluate,
        make_messages,
        read_cases,
        _rank_label,
    )
    from prepare_retrieval_sft import export_sft

    review = json.loads((HERE / "train-review.json").read_bytes())["decisions"]
    prepared = HERE.parent / "retrieval_context_budget/prepared.zip"
    summary = {}
    with TemporaryDirectory() as td, ZipFile(prepared) as archive:
        td = Path(td)
        source = td / "cases.jsonl"
        source.write_bytes(archive.read("query/train-grounded.jsonl"))
        cases = read_cases(source)[0]
        assert len(cases) == 384
        expected = {}
        for case in cases:
            shown = [
                dict(p, id=_rank_label(k)) for k, p in enumerate(case["passages"], 1)
            ]
            for order, docs in (("ranked", shown), ("reversed", shown[::-1])):
                chat = make_messages(case, docs, CITATION_INSTRUCTION)
                prompt = json.dumps(chat, ensure_ascii=False)
                assert prompt not in expected
                expected[prompt] = (case, order)
        for policy in ("skip", "abstain"):
            file = td / (policy + ".jsonl")
            counts = export_sft(source, file, order="both", missing=policy)
            verified = {
                "correct_cited_answer": 0,
                "empty_refusal": 0,
                "reviewed_none": 0,
                "reviewed_keep": 0,
                "reviewed_defer": 0,
            }
            for line in file.read_bytes().splitlines():
                turns = json.loads(line)["conversations"]
                assistant, context = turns[-1], turns[:-1]
                case, order = expected[json.dumps(context, ensure_ascii=False)]
                single = {k: v for k, v in case.items() if k != "sufficiency_pair_id"}
                data = evaluate(
                    [single],
                    3,
                    lambda _: {"answer": assistant["content"], "finish": "eos"},
                    local_labels=True,
                )
                record = data["cases"][0]["runs"][order]
                if data["summary"]["retrieval"]["complete_cases"]:
                    assert record["answer_and_sources_exact"]
                    verified["correct_cited_answer"] += 1
                else:
                    assert record["empty_source_abstention"]
                    verified["empty_refusal"] += 1
                    if case["id"] in review:
                        verified["reviewed_" + review[case["id"]]["decision"]] += 1
            summary[policy] = {
                "cases": counts,
                "turns": verified,
                "export_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
        training_cases = list(
            map(json.loads, archive.read("query/train.jsonl").splitlines())
        )
        summary["fitted_layouts"] = replay_training_layouts(
            training_cases, td, export_sft
        )
    out.write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
