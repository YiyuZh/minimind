"""Secondary interventions: change only a source citation prefix, or show only gold documents."""
from collections import defaultdict
import gc
import gzip
import json
from pathlib import Path
import statistics
import sys

from source_eval import HEAD, args_for, batched, write_gz
from source_plan import CITED, make_case, render, save, sha
from source_train import read

TAGS = ("official-teacher", "adapted-teacher", "cited-73", "wrong_source-73",
        "contrast-73", "kd_official-73", "kd_adapted-73")


def evaluate(rows, model, tok, api):
    import torch
    tasks = defaultdict(list)
    values = {}
    shown_gold = {}
    gold_key = {}
    for case in rows:
        if "pair_id" not in case:
            continue
        _, kind, index, side, world = case["id"].split("-")
        reproduced, foil = make_case("held", int(index), kind, int(side[1:]), int(world[1:]))
        assert reproduced == case
        gold = case["answers"][0]
        for mode, docs in (("ranked", case["passages"]), ("reversed", case["passages"][::-1])):
            prompt = tok.apply_chat_template(api.make_messages(case, docs, CITED), tokenize=False,
                                             add_generation_prompt=True, open_thinking=False)
            variants = {
                "source": (render(case["support_ids"], gold), render(foil["foil_sources"], gold)),
                "value_true": (render(case["support_ids"], gold), render(case["support_ids"], foil["foil"])),
                "value_foil": (render(foil["foil_sources"], gold), render(foil["foil_sources"], foil["foil"])),
            }
            key = case["id"] + "/" + mode
            values[key] = {}
            for name, (right, wrong) in variants.items():
                enc = [tok.encode(prompt + response + tok.eos_token, add_special_tokens=False) for response in (right, wrong)]
                k = next(i for i, (a, b) in enumerate(zip(*enc)) if a != b)
                assert enc[0][:k] == enc[1][:k] and k >= len(tok.encode(prompt, add_special_tokens=False))
                tasks[k].append((key, name, enc[0][:k], enc[0][k], enc[1][k]))
        docs = [d for d in case["passages"] if d["id"] in case["support_ids"]]
        msg = api.make_messages(case, docs, CITED)
        prefix = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, open_thinking=False)
        shown_gold[prefix] = msg
        gold_key[case["id"]] = prefix

    with torch.inference_mode():
        for n, group in sorted(tasks.items()):
            for start in range(0, len(group), 12):
                part = group[start:start + 12]
                x = torch.tensor([line[2] for line in part], device="cuda")
                assert x.shape[1] == n
                scores = model(x, attention_mask=torch.ones_like(x), logits_to_keep=1).logits[:, -1].float()
                pairs = torch.tensor([[row[3], row[4]] for row in part], device="cuda")
                diffs = scores.gather(1, pairs)
                masses = scores.softmax(-1).gather(1, pairs).sum(-1).tolist()
                for row, score, mass in zip(part, diffs.tolist(), masses, strict=True):
                    values[row[0]][row[1]] = {"margin": score[0] - score[1], "mass": mass,
                                               "gold_token": row[3], "foil_token": row[4], "prefix_tokens": n}
        decoded = batched(model, tok, shown_gold, 48)
    outputs = {}
    for case in rows:
        if case["id"] not in gold_key:
            continue
        resp = decoded[gold_key[case["id"]]]
        parsed = api._citation_reply(resp, api._support_sets(case), case["support_ids"])
        outputs[case["id"]] = {"raw": resp["raw"], "finish": resp["finish"], "answer": parsed["answer"],
                               "cited_ids": parsed["cited_source_ids"], "exact": parsed["answer"] in case["answers"],
                               "joint": parsed["answer"] in case["answers"] and parsed["citations_exact"]}
    assert len(values) == 240 and len(outputs) == 120
    return {"forced": values, "gold_only": outputs}


def measures(rows, gold_only):
    result = {}
    for category in ("source", "value_true", "value_foil"):
        obs = [r[category] for r in rows.values()]
        result[category] = {"gold_preferred": sum(e["margin"] > 0 for e in obs),
                            "tied": sum(e["margin"] == 0 for e in obs),
                            "median_margin": statistics.median(e["margin"] for e in obs),
                            "median_pair_mass": statistics.median(e["mass"] for e in obs)}
    diff = [r["value_true"]["margin"] - r["value_foil"]["margin"] for r in rows.values()]
    result.update(conditions=len(rows), gold_only_cases=len(gold_only),
                  gold_only_exact=sum(r["exact"] for r in gold_only.values()),
                  gold_only_joint=sum(r["joint"] for r in gold_only.values()),
                  correct_citation_increases_value_margin=sum(d > 0 for d in diff),
                  median_paired_value_margin_increase=statistics.median(diff))
    return result


def main(root, tree, study):
    sys.path.insert(0, str(tree))
    import datasets
    import torch
    from eval_llm import init_model
    from scripts import eval_retrieval as api
    torch.set_num_threads(2)
    plan = read(study / "inputs/plan.json")
    train = read(study / "training.json")
    rows = [json.loads(line) for line in (study / "inputs/held.jsonl").read_bytes().splitlines()]
    assert sha(study / "inputs/held.jsonl") == plan["files"]["held.jsonl"]
    dest = study / "mechanism.json"
    sig = dict(training=sha(study / "training.json"), held=plan["files"]["held.jsonl"],
               evaluator=HEAD, script=sha(Path(__file__)))
    progress = read(dest) if dest.exists() else {"signature": sig, "models": {}}
    assert progress["signature"] == sig
    folder = study / "mechanism"
    folder.mkdir(exist_ok=True)
    for tag in TAGS:
        path = folder / (tag + ".json.gz")
        if tag in progress["models"]:
            assert sha(path) == progress["models"][tag]["sha256"]
            continue
        args, weight = args_for(root, study, tree, tag)
        expected = plan["official_weights"][weight.name] if tag == "official-teacher" else train["runs"][tag]["weight"]
        assert sha(weight) == expected
        model, tok = init_model(args)
        evidence = evaluate(rows, model, tok, api)
        score = measures(evidence["forced"], evidence["gold_only"])
        write_gz(path, (json.dumps(evidence, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        progress["models"][tag] = dict(score, sha256=sha(path), weight=expected)
        save(dest, progress)
        print(tag, score, flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
