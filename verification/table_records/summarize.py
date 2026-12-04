"""Verify question-level counterfactuals, equal training budgets and native reward totals from completed jobs."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

CASES = ("original-first", "original-second", "swapped-first", "swapped-second")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?(?![A-Za-z0-9_]|\.[0-9])")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def just_target(row):
    if not row["ended"] or "<tool_call>" in row["text"]:
        return False
    numbers = {Decimal(m.group().replace(",", "")) for m in NUMBER.finditer(row["text"])}
    return numbers == {Decimal(row["wanted"])}


def scores(held, plan):
    counts = Counter()
    rows = held["rows"]
    assert rows.keys() == plan.keys() and len(rows) == 32
    for index, by_tag in rows.items():
        assert len(by_tag) == 9
        for tag in CASES:
            row = by_tag[tag]
            assert row["wanted"] != row["decoy"]
            assert by_tag[plan[index][tag]]["wanted"] == row["wanted"]
            counts["raw_two_strict"] += row["right"]
            counts["raw_two_target_only"] += just_target(row)
            counts["raw_two_other_strict"] += row["other_row"]
            counts["raw_two_both_values"] += row["both_values"]
        for key, tags in (
            ("raw", CASES),
            ("literal", [plan[index][tag] for tag in CASES]),
            ("oracle", ("filtered-original", "filtered-swapped")),
        ):
            selected = [by_tag[tag] for tag in tags]
            counts[key+"_group_strict"] += all(row["right"] for row in selected)
            counts[key+"_group_target_only"] += all(just_target(row) for row in selected)
        for tag in ("original-first", "original-second", "first-call", "empty", "no-match"):
            counts[tag] += by_tag[tag]["right"]
    official = held["counts"]
    assert counts["raw_group_strict"] == official["all_four"]
    assert counts["oracle_group_strict"] == official["both_filtered"]
    assert counts["raw_two_strict"] == official["two_record_right"]
    assert counts["raw_two_other_strict"] == official["two_record_other_row"]
    assert counts["raw_two_both_values"] == official["two_record_both_values"]
    for tag in ("original-first", "original-second", "first-call", "empty", "no-match"):
        assert counts[tag] == official[tag]
    return dict(counts)


def summarize(folder, manifest):
    meta = load(manifest)
    scope = load(folder/"scope.json")
    plan = scope["public_study_replay_plan"]
    n_filter = sum(all(v.startswith("filtered-") for v in p.values()) for p in plan.values())
    n_original = sum(all(k == v for k, v in p.items()) for p in plan.values())
    assert (n_filter, n_original) == (25, 7)
    evidence = {"selection_hash": meta["selected_sha256"], "census": meta["census"],
                "selection": {"filtered": n_filter, "kept": n_original},
                "evaluation": {}, "budgets": {}, "inputs_sha256": {}}
    hashes = evidence["inputs_sha256"]
    for seed in (42, 73, 107):
        p = folder/"runs"/f"public-table-records-{seed}"/f"table-{seed}.json"
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        r = load(p)
        assert r["seed"] == seed and r["manifest_hash"] == meta["selected_sha256"]
        if seed == 42:
            evidence["evaluation"]["released"] = scores(r["released"], plan)
        first, balanced = r["arms"]
        assert (first["arm"], balanced["arm"]) == ("first", "balanced")
        keys = ("steps", "width", "batch", "labelled", "active", "padded", "complete_final_labels_with_stock_width")
        assert all(first[k] == balanced[k] for k in keys)
        assert (first["steps"], first["padded"], first["width"]) == (32, 61440, 480)
        evidence["budgets"][seed] = {k:first[k] for k in keys}
        for arm in (first, balanced):
            evidence["evaluation"][f"{arm['arm']}-{seed}"] = scores(arm["held"], plan)
            if arm["arm"] == "balanced" and seed == 73:
                evidence["question_2371"] = arm["held"]["rows"]["2371"]
    a = load(folder/"reward"/"main-reward.json")
    b = load(folder/"reward"/"pr970-reward.json")
    assert a["revision"] == b["revision"] and a["file_hashes"] == b["file_hashes"]
    assert a["arithmetic"] == b["arithmetic"]
    ar = a["arithmetic"]["counts"]
    assert ar["verified_native_pairs"] == ar["wrong_binding_all_targets_hit"] == ar["right_all_targets_hit"] == 14889
    assert ar["rotated_equal_score"] + ar["rotated_score_lower"] == 14889
    assert a["weather"]["count"] == b["weather"]["count"] == 1465
    evidence["weather"] = {"main": a["weather"]["score_hist"], "archived_pr970": b["weather"]["score_hist"]}
    evidence["arithmetic"] = a["arithmetic"]
    for split in ("dev", "test"):
        evidence["selection"][split] = scope[split]["counts"]
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.evidence, args.manifest)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for name,c in result["evaluation"].items():
        print(name, *(c[k] for k in (
            "raw_group_strict", "raw_group_target_only", "literal_group_strict",
            "literal_group_target_only", "oracle_group_strict", "oracle_group_target_only",
            "original-first", "original-second", "no-match", "empty", "first-call",
        )))
