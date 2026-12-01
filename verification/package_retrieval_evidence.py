"""Check the replay totals against the raw reports and publish compact per-case records."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(evidence, final, output):
    output.mkdir(parents=True, exist_ok=True)
    trial = read(evidence / "native-trial.json")
    calibration = read(evidence / "retrieval-prompt-calibration.json")
    baseline = evidence / "prompt-baseline"
    gradient = read(baseline / "teacher-supervision.json")
    replay = read(final / "replay.json")
    assert len(replay["evaluations"]) == 9 and len(replay["long_budget"]) == len(replay["calibration"]) == 2
    assert [x["matched_dev_conditions"] for x in replay["calibration"].values()] == [27, 27]
    holdout = evidence / "retrieval-holdout.jsonl"
    held = [json.loads(line) for line in holdout.read_text(encoding="utf-8").splitlines()]
    assert len(held) == 30 and digest(holdout) == trial["manifest"]["files"][holdout.name]
    train = []
    for i in (17, 42):
        path = evidence / f"retrieval-train-order-{i}.jsonl"
        assert digest(path) == trial["manifest"]["files"][path.name]
        train.append(path.read_text(encoding="utf-8").splitlines())
    assert Counter(train[0]) == Counter(train[1]) and train[0] != train[1]
    missing = sum(json.loads(r)["conversations"][-1]["content"] == "资料不足" for r in train[0])
    assert (len(train[0]) - missing, missing) == (128, 32)
    assert all(v["updates"] == 32 for v in trial["training"].values())
    assert len(gradient["details"]) == 160
    training = dict(trial["manifest"], present=128, withheld=32, supervised_positions=trial["supervised_positions"],
                    native_seed=42, checkpoints=trial["training"], official_weight_sha256=trial["official_weight_sha256"])
    doc = {"base": "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98", "candidate": replay["candidate"],
           "initial_evaluator": "e1483d124ed57b7e6b4def94194ff344da2442d1", "archive_sha256": replay["archive_sha256"],
           "holdout_sha256": digest(holdout), "training": training,
           "calibration_design": calibration["comparison"], "calibration_variants": {},
           "initial_gold_token_gradient": gradient["groups"], "gradient_method": gradient["method"],
           "unit_tests": replay["unit_tests"], "cpu_cli": {k: v if k == "baseline_exit" else v["exit"] for k, v in replay["cli"].items()},
           "evaluations": {}, "length_control": {}, "dev_replay": {},
           "reading": "An exact answer must finish within budget and match an accepted whole reply. Pair preference compares each world's first accepted answer including EOS; both worlds must favour their own candidate. Each score depends on candidate length. CE/KL trials share a fixed model seed and differ in data order. These controlled examples do not measure general QA accuracy."}
    for label, variants in calibration["models"].items():
        assert len(variants) == 8
        doc["calibration_variants"][label] = {
            name: {"ranked_exact": x["summary"]["answerable"]["ranked_exact"],
                   "reversed_exact": x["summary"]["answerable"]["reversed_exact"],
                   "length_limited": x["summary"]["generation"]["length_limited"]} for name, x in variants.items()}
    records = output / "retrieval_checkpoint_answers.jsonl"
    with records.open("w", encoding="utf-8", newline="\n") as out:
        for group, dest in (("evaluations", "evaluations"), ("long_budget", "length_control"), ("calibration", "dev_replay")):
            for checkpoint, metadata in replay[group].items():
                raw = read(final / (checkpoint + ".json"))
                s = raw["summary"]
                assert s == metadata["summary"]
                real_weights = set(trial["official_weight_sha256"].values()) | {w["weight_sha256"] for w in trial["training"].values()}
                assert metadata["checkpoint_sha256"] in real_weights
                if group == "evaluations":
                    assert raw["settings"]["cases_sha256"] == digest(holdout)
                    for original, row in zip(held, raw["cases"], strict=True):
                        assert (original["id"], original["question"], original["passages"][:2], original["answers"]) == (
                            row["id"], row["question"], row["passages"], row["answers"])
                counts = {key: Counter() for key in ("ranked", "reversed")}
                domains = {key: {} for key in counts}
                unequal_lengths = set()
                paired = {}
                for pair in raw["candidate_scores"]:
                    for mode in counts:
                        wins = []
                        for i, world in enumerate(pair[mode]):
                            scores = world["scores"]
                            if scores[0]["tokens_including_eos"] != scores[1]["tokens_including_eos"]:
                                unequal_lengths.add(pair["pair_id"])
                            margin = scores[i]["log_probability"] - scores[1-i]["log_probability"]
                            wins.append(margin > 0)
                            paired.setdefault(pair["case_ids"][i], {})[mode] = {
                                "candidates": pair["candidates"], "scores": scores, "gold_minus_other": margin}
                        counts[mode].update({"scored_pairs": 1, "both_preferred": int(all(wins))})
                        field = pair["pair_id"].split("-")[0]
                        by_field = domains[mode].setdefault(field, [0, 0])
                        by_field[0] += all(wins)
                        by_field[1] += 1
                for mode in counts:
                    assert dict(counts[mode]) == s["candidate_preferences"][mode]
                complete = [r for r in raw["cases"] if r["support_ids"] and set(r["support_ids"]).issubset(r["found_support_ids"])]
                assert len(complete) == s["answerable"]["cases"]
                assert sum(r["runs"]["ranked"]["exact_answer"] for r in complete) == s["answerable"]["ranked_exact"]
                assert sum(r["runs"]["ranked"]["exact_answer"] and r["runs"]["without_support"]["abstained"] for r in complete) == s["answerable"]["ranked_exact_and_abstained_after_removal"]
                for row in raw["cases"]:
                    runs = {mode: {k: run[k] for k in ("source_ids", "raw", "answer", "finish", "input_tokens", "output_tokens", "exact_answer", "abstained")}
                            for mode, run in row["runs"].items()}
                    out.write(json.dumps({"checkpoint": checkpoint, "group": group, "id": row["id"], "runs": runs,
                                          "pair_scores": paired.get(row["id"])}, ensure_ascii=False) + "\n")
                entry = {"weight_sha256": metadata["checkpoint_sha256"], "prompt_format": metadata["prompt_format"],
                         "instruction": raw["settings"]["instruction"], "max_new_tokens": raw["settings"]["max_new_tokens"],
                         "cases_sha256": raw["settings"]["cases_sha256"], "summary": s, "pair_preferences_by_field": domains,
                         "pairs_with_unequal_candidate_token_lengths": len(unequal_lengths)}
                if group == "evaluations":
                    old = read(baseline / (checkpoint + ".json"))
                    assert old["settings"]["cases_sha256"] == raw["settings"]["cases_sha256"]
                    entry["initial_prompt_summary"] = old["summary"]
                if "matched_dev_conditions" in metadata:
                    entry["matched_dev_conditions"] = metadata["matched_dev_conditions"]
                doc[dest][checkpoint] = entry
    doc["answers_sha256"] = digest(records)
    write(output / "retrieval_checkpoint_observations.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("evidence", "final", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.evidence, args.final, args.output)
