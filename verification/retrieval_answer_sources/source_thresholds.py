"""Count completed citation lists, parseable replies and threshold bounds on the frozen held questions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


ORDERS = ("ranked", "reversed")


def pair_bounds(cases, questions):
    intervals = {}
    for question in questions:
        positive = cases[question + "-yes"]
        alternate = cases[question + "-missing"]
        lower = max(alternate[order]["margin"] for order in ORDERS)
        upper = min(positive[order]["margin"] for order in ORDERS)
        intervals[question] = (lower, upper)

    # A strict comparison can only change at an endpoint. Test the open
    # intervals between successive endpoints, plus the unshifted comparator.
    edges = sorted({value for bounds in intervals.values() for value in bounds})
    thresholds = [0.0] + [(left + right) / 2 for left, right in zip(edges, edges[1:])]

    def correct(threshold):
        return [q for q, (lower, upper) in intervals.items() if lower < threshold < upper]

    best = min(thresholds, key=lambda t: (-len(correct(t)), abs(t), t))
    return {
        "pairs": len(questions),
        "correct_at_zero": len(correct(0.0)),
        "best_threshold": best,
        "correct_at_best": len(correct(best)),
        "question_ids_at_best": correct(best),
        "separable_at_any_threshold": sum(lower < upper for lower, upper in intervals.values()),
    }


def count_generations(records, questions):
    counts = Counter()
    decoder = json.JSONDecoder()
    start = '{"sources":'
    for question in questions:
        for kind in ("yes", "missing"):
            for order in ORDERS:
                run = records[question + "-" + kind][order]
                raw = run["raw"].strip()
                counts["replies"] += 1
                # Some generations finish the source list, then run out of
                # tokens inside the answer. Decode that list independently.
                if raw.startswith(start):
                    try:
                        sources, _ = decoder.raw_decode(raw[len(start):])
                    except ValueError:
                        sources = None
                    if isinstance(sources, list):
                        counts["closed_nonempty_list" if sources else "closed_empty_list"] += 1
                status = run["native"]["citation_status"]
                counts["native_status_" + status] += 1
                try:
                    whole = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(whole, dict) and isinstance(whole.get("sources"), list):
                    src = whole["sources"]
                    counts["parseable_nonempty_list" if src else "parseable_empty_list"] += 1
    return dict(sorted(counts.items()))


def analyze(directory):
    names = ("source-choice.json", "held-review.json", "generations.zip")
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    margins = json.loads((directory / names[0]).read_bytes())["models"]
    review = json.loads((directory / names[1]).read_bytes())
    result = {}
    with ZipFile(directory / names[2]) as archive:
        for name, original in margins.items():
            generations = json.loads(archive.read(name + ".json"))
            panels = {}
            for panel, ids in (("all_48", review["reviewed_ids"]), ("reviewed_39", review["retained_ids"])):
                bounds = pair_bounds(original["cases"], ids)
                panels[panel] = {"threshold": bounds, "generated": count_generations(generations, ids)}
            assert panels["all_48"]["threshold"]["correct_at_zero"] == original["counts"]["correct_branch_both_orders"]
            result[name] = panels
    return {
        "inputs_sha256": hashes,
        "criterion": "On the same questions used to choose a threshold, both positive margins must be strictly above it and both alternate margins strictly below. A margin compares the first empty versus nonempty citation choice with a fixed full prefix. Thresholds do not score the answer or which ID was cited.",
        "models": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = analyze(Path(__file__).resolve().parent)
    args.output.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())
