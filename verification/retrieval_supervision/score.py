"""Independently score the original model replies and the registered comparisons."""

from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "retrieval_answer_sources"
OLD = HERE.parent / "retrieval_context_budget"
sys.path.insert(0, str(PREVIOUS))
from recount import score
from real_train import read, save, sha


def pairs(cases, scored):
    groups = {}
    for row in cases:
        name = row["id"]
        group = groups.setdefault(row["sufficiency_pair_id"], {})
        role = name.rsplit("-", 1)[1]
        assert role not in group
        group[role] = [scored[name][order] for order in ("ranked", "reversed")]
    numbers = {}
    for key, views in groups.items():
        good, missing = views["yes"], views["missing"]
        sufficient = all(v["sufficient"] for v in good)
        assert not any(v["sufficient"] for v in missing)
        grounded = all(v["joint"] for v in good)
        refused = all(v["empty"] for v in missing)
        numbers[key] = {
            "questions": 1,
            "positive_visible": sufficient,
            "complete": grounded and refused,
            "grounded": grounded,
            "refused_missing": refused,
            "refused_positive": all(v["empty"] for v in good),
            "right_source": sufficient and all(v["cited"] for v in good),
            "right_answer": all(v["exact"] for v in good),
            "valid_positive": all(v["valid"] for v in good),
            "valid_negative": all(v["valid"] for v in missing),
            "cited_positive": all(
                v["valid"] and v["labels"] != [] and not v["unknown"] for v in good
            ),
            "unwarranted_refusal": sufficient and all(v["empty"] for v in good),
            "wrong_nonempty_missing": all(
                v["valid"] and v["labels"] != [] for v in missing
            ),
        }
    return numbers


def native_check(scored, current, receipt, paired):
    for order, expected in receipt["new_native_counts"].items():
        a = [scored[row["id"]][order] for row in current]
        truth = {
            "conditions": len(a),
            "valid_json_response": sum(r["valid"] for r in a),
            "length_limited": sum(r["length"] for r in a),
            "cited_unseen_source": sum(r["unknown"] for r in a),
            "complete_evidence": sum(r["sufficient"] for r in a),
            "insufficient_evidence": sum(not r["sufficient"] for r in a),
            "exact_sources": sum(r["cited"] and r["sufficient"] for r in a),
            "answer_and_sources_exact": sum(r["joint"] for r in a),
            "exact_answer_wrong_sources": sum(
                r["exact"] and r["sufficient"] and not r["joint"] for r in a
            ),
            "abstained_with_empty_sources": sum(
                r["empty"] and not r["sufficient"] for r in a
            ),
        }
        if "crossed_answer_and_sources" in expected:
            truth["crossed_answer_and_sources"] = sum(r["crossed"] for r in a)
        assert truth == expected, (order, truth, expected)
    eligibility = receipt["new_native_pairs"]["by_passage_count"]["3"]
    selected = {r["sufficiency_pair_id"] for r in current}
    assert eligibility["pairs"] == sum(paired[q]["positive_visible"] for q in selected)
    assert eligibility["grounded_answer_and_empty_refusal"] == sum(
        paired[q]["complete"] for q in selected
    )


def fresh_overlap(fresh, earlier):
    positives = [row for row in fresh if row["id"].endswith("-yes")]
    displayed = [passage for row in earlier for passage in row["passages"]]
    old_questions = {row["question"] for row in earlier}
    old_answers = {
        value
        for row in earlier
        if row["id"].endswith("-yes")
        for value in row["answers"]
    }
    old_documents = {passage["id"].split("@", 1)[0] for passage in displayed}
    old_articles = {document.split("-", 1)[0] for document in old_documents}
    old_texts = {passage["text"] for passage in displayed}
    overlap = {
        "question": [],
        "accepted_answer": [],
        "gold_article": [],
        "gold_paragraph": [],
        "gold_excerpt": [],
    }
    for row in positives:
        gold = next(
            passage
            for passage in row["passages"]
            if passage["id"] in row["support_ids"]
        )
        document = gold["id"].split("@", 1)[0]
        matches = {
            "question": row["question"] in old_questions,
            "accepted_answer": bool(old_answers.intersection(row["answers"])),
            "gold_article": document.split("-", 1)[0] in old_articles,
            "gold_paragraph": document in old_documents,
            "gold_excerpt": gold["text"] in old_texts,
        }
        for key, found in matches.items():
            if found:
                overlap[key].append(row["id"])
    return overlap


def main(directory):
    old_controls = read(OLD / "outcomes.json")["models"]
    old_weights = read(OLD / "training.json")["runs"]
    with ZipFile(OLD / "prepared.zip") as archive:
        old = [
            row
            for row in map(json.loads, archive.read("combined.jsonl").splitlines())
            if row["id"].startswith("query/")
        ]
        train = list(map(json.loads, archive.read("query/train.jsonl").splitlines()))
    fresh = [
        json.loads(row) for row in (directory / "fresh.jsonl").read_bytes().splitlines()
    ]
    evidence = read(directory / "evaluation.json")
    training = read(directory / "training.json")
    plan = read(directory / "protocol.json")
    decisions = read(directory / "train-review.json")["decisions"]
    factors = read(directory / "policy.json")
    assert (
        len(decisions) == 58
        and len(training["runs"]) == 14
        and len(evidence["models"]) == 18
    )
    assert (
        sorted(k for k, v in decisions.items() if v["decision"] == "none")
        == factors["changed"]["reviewed"]
    )
    assert len(factors["changed"]["shuffled"]) == 37
    assert (
        len(set(factors["changed"]["reviewed"]) & set(factors["changed"]["shuffled"]))
        == factors["overlap"]
        == 16
    )
    replay_keys = (
        "weight",
        "trace_sha256",
        "input_sha256",
        "label_sha256",
        "effective_labels",
        "batch_order_sha256",
    )
    for arm in plan["arms"]:
        replay = training["runs"][f"document-{arm}-73"]
        original = old_weights[f"query-{arm}-73"]
        assert all(replay[key] == original[key] for key in replay_keys)
        for seed in plan["seeds"]:
            reviewed = training["runs"][f"reviewed-{arm}-{seed}"]
            control = training["runs"][f"shuffled-{arm}-{seed}"]
            baseline = old_weights[f"query-{arm}-{seed}"]
            assert (
                reviewed["batch_order_sha256"]
                == control["batch_order_sha256"]
                == baseline["batch_order_sha256"]
            )
            assert reviewed["effective_labels"] == control["effective_labels"]
    held = set(read(OLD / "relation-quotes.json")["questions"])
    assert len(old) == 96 and len(held) == 39 and len(fresh) == 48
    admitted = read(directory / "fresh-review.json")["admitted"]
    assert len(admitted) == len({v["article"] for v in admitted.values()}) == 24
    assert evidence["signature"]["trainer_receipt"] == sha(directory / "training.json")
    cases = old + fresh
    combined = b"".join(
        (json.dumps(v, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for v in cases
    )
    assert hashlib.sha256(combined).hexdigest() == evidence["signature"]["combined"]
    models, details, shared = {}, {}, {}
    orders = ("ranked", "reversed", "without_support")
    with (
        ZipFile(directory / "raw-generations.zip") as outputs,
        ZipFile(directory / "training-traces.zip") as traces,
    ):
        assert len(traces.namelist()) == 14
        for tag, item in training["runs"].items():
            assert sha256(traces.read(tag + ".json")) == item["trace_sha256"]
            assert len(json.loads(traces.read(tag + ".json"))) == 192
        for tag, item in evidence["models"].items():
            method, arm, seed = tag.split("-")
            origin = (
                old_weights[f"query-{arm}-{seed}"]
                if method == "document"
                else training["runs"][tag]
            )
            assert origin["weight"] == item["weight"]
            b = outputs.read(tag + ".json")
            assert sha256(b) == item["raw_sha256"]
            raw = json.loads(b)
            assert set(raw) == {r["id"] for r in cases}
            scored = {}
            for row in cases:
                name = row["id"]
                scored[name] = {}
                for order in orders:
                    val = raw[name][order]
                    assert val["input_tokens"] + 48 <= 340
                    key = (name, order)
                    assert (
                        shared.setdefault(key, val["prompt_sha256"])
                        == val["prompt_sha256"]
                    )
                    scored[name][order] = score(row, order, val)
            grouped = pairs(cases, scored)
            native_check(
                scored, fresh if method == "document" else cases, item, grouped
            )
            panels = {
                "old48": [p for q, p in grouped.items() if q.startswith("query/")],
                "old39": [
                    p
                    for q, p in grouped.items()
                    if q.startswith("query/") and q.split("/", 1)[1] in held
                ],
                "fresh24": [p for q, p in grouped.items() if q.startswith("fresh/")],
            }
            record = {
                k: {field: sum(q[field] for q in vs) for field in vs[0]}
                for k, vs in panels.items()
            }
            assert (
                record["fresh24"]["questions"]
                == record["fresh24"]["positive_visible"]
                == 24
            )
            if method == "document":
                prior = old_controls[f"query-{arm}-{seed}"]["query"]["all_48"]
                assert all(
                    record["old48"][k] == prior[v]
                    for k, v in {
                        "complete": "complete",
                        "grounded": "grounded_positive",
                        "refused_missing": "empty_missing",
                        "valid_positive": "both_valid_positive",
                        "right_answer": "exact_positive",
                    }.items()
                )
            models[tag] = record
            details[tag] = grouped
    gates = {}
    for arm in plan["arms"]:
        changes = []
        for seed in plan["seeds"]:
            reviewed = models[f"reviewed-{arm}-{seed}"]
            comparison = {}
            for control in ("document", "shuffled"):
                control_results = models[f"{control}-{arm}-{seed}"]
                comparison[control] = {
                    "fresh_complete": reviewed["fresh24"]["complete"]
                    - control_results["fresh24"]["complete"],
                    "fresh_grounded": reviewed["fresh24"]["grounded"]
                    - control_results["fresh24"]["grounded"],
                    "fresh_refusal": reviewed["fresh24"]["refused_missing"]
                    - control_results["fresh24"]["refused_missing"],
                    "old_grounded": reviewed["old48"]["grounded"]
                    - control_results["old48"]["grounded"],
                }
            changes.append(comparison)
        passed = sum(
            all(v["fresh_complete"] >= 2 for v in s.values()) for s in changes
        ) >= 2 and all(
            v["fresh_complete"] >= 0 and v["old_grounded"] >= -2
            for s in changes
            for v in s.values()
        )
        gates[arm] = {"passed": passed, "changes": changes}
    summary = {
        "models": models,
        "gates": gates,
        "new_calls": sum(r["new_calls"] for r in evidence["models"].values()),
        "reused_rows": sum(r["reused_rows"] for r in evidence["models"].values()),
        "distinct_case_orders": len(shared),
    }
    summary["fresh_overlap"] = {
        "all_training_passages": fresh_overlap(fresh, train),
        "old_evaluation_passages": fresh_overlap(fresh, old),
    }
    save(directory / "outcomes.json", summary)
    save(directory / "paired-outcomes.json", details)
    print(
        "complete pairs, fresh",
        [(k, v["fresh24"]["complete"]) for k, v in models.items()],
        flush=True,
    )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE)
