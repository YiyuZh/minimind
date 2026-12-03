"""Recompute conditional source decisions from the recorded native logits."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "retrieval_context_budget"


def panel(values):
    rows = list(values)
    lower = [max(p["negative"]) for p in rows]
    upper = [min(p["positive"]) for p in rows]
    endpoints = sorted(set(lower + upper))
    cuts = [0.0] + [(a + b) / 2 for a, b in zip(endpoints, endpoints[1:])]
    return {
        "questions": len(rows),
        "positive_margin_above_missing_in_both_orders": sum(
            all(a > b for a, b in zip(r["positive"], r["negative"])) for r in rows
        ),
        "both_positives_above_both_negatives": sum(
            hi > lo for hi, lo in zip(upper, lower)
        ),
        "proper_branches_at_zero": sum(lo < 0 < hi for hi, lo in zip(upper, lower)),
        "best_common_threshold": max(
            sum(lo < t < hi for hi, lo in zip(upper, lower)) for t in cuts
        ),
        "median_paired_margin_shift": median(
            a - b for r in rows for a, b in zip(r["positive"], r["negative"])
        ),
        "median_positive_margin": median(v for r in rows for v in r["positive"]),
        "median_missing_margin": median(v for r in rows for v in r["negative"]),
        "observed_canonical": sum(r["canonical"] for r in rows),
        "matches_native_top": sum(r["matches_top"] for r in rows),
    }


def main(d):
    native = json.loads((d / "evaluation.json").read_bytes())["models"]
    old_review = json.loads((OLD / "relation-quotes.json").read_bytes())["questions"]
    with ZipFile(OLD / "prepared.zip") as inputs:
        labels = json.loads(inputs.read("labels.json"))
    models = {}
    prompts = {}
    with (
        ZipFile(d / "branch-logits.zip") as z,
        ZipFile(d / "raw-generations.zip") as generations,
    ):
        receipt = json.loads(z.read("receipts.json"))
        assert set(receipt["models"]) == set(native)
        sig = receipt["signature"]
        assert (
            sig["evaluation"]
            == hashlib.sha256((d / "evaluation.json").read_bytes()).hexdigest()
        )
        for tag, meta in receipt["models"].items():
            raw = z.read(tag + ".json")
            assert (
                meta["weight"] == native[tag]["weight"]
                and meta["sha256"] == hashlib.sha256(raw).hexdigest()
            )
            generated = generations.read(tag + ".json")
            assert hashlib.sha256(generated).hexdigest() == native[tag]["raw_sha256"]
            answers = json.loads(generated)
            pairs = {}
            for name, orders in json.loads(raw).items():
                key, role = name.rsplit("-", 1)
                p = pairs.setdefault(
                    key,
                    {"positive": [], "negative": [], "canonical": 0, "matches_top": 0},
                )
                for order in ("ranked", "reversed"):
                    row = orders[order]
                    m = row["logits_nonempty"]
                    assert len(m) == len(sig["nonempty_tokens"])
                    assert row["prompt_sha256"] == answers[name][order]["prompt_sha256"]
                    maximum = max(m)
                    margin = (
                        maximum
                        + math.log(sum(math.exp(v - maximum) for v in m))
                        - row["logit_empty"]
                    )
                    assert math.isfinite(margin)
                    assert (
                        prompts.setdefault((name, order), row["prompt_sha256"])
                        == row["prompt_sha256"]
                    )
                    p["positive" if role == "yes" else "negative"].append(margin)
                    if row["observed"] is not None:
                        p["canonical"] += 1
                        p["matches_top"] += row["observed"] == row["conditional_top"]
            sections = {
                "old48": [v for k, v in pairs.items() if k.startswith("query/")],
                "old39": [
                    v
                    for k, v in pairs.items()
                    if k.startswith("query/") and k.split("/", 1)[1] in old_review
                ],
                "old_visible31": [
                    v
                    for k, v in pairs.items()
                    if k.startswith("query/") and labels[k + "-yes"]["primary_anchored"]
                ],
                "fresh24": [v for k, v in pairs.items() if k.startswith("fresh/")],
            }
            assert [len(a) for a in sections.values()] == [48, 39, 31, 24]
            models[tag] = {k: panel(v) for k, v in sections.items()}
    assert len(prompts) == 288
    (d / "branch-outcomes.json").write_bytes(
        (json.dumps(models, indent=2, allow_nan=False) + "\n").encode()
    )
    return models


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE)
