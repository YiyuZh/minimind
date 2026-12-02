"""Score each held target once and generate from genuinely unfinished held documents.

Usage: python pretrain_rotation_score.py ROOT CANDIDATE_TREE
Writes corpus-free, per-document measurements for the official model and all 12 trials.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys


W = 340
STRIDE = 170


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def file_hash(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def windows(length):
    first = 1
    last = min(length - 1, W - 1)
    while first < length:
        yield max(0, last - W + 1), first, last
        first, last = last + 1, min(length - 1, last + STRIDE)


def groups(pos, body_length):
    yield "all_targets"
    if pos <= body_length:
        yield "all_content"
    if body_length <= W - 2:
        if pos == body_length + 1:
            yield "short_eos"
        return
    if pos == body_length + 1:
        yield "long_eos"
    if body_length - 32 < pos <= body_length:
        yield "long_tail32"
    if W - 32 <= pos <= W - 1:
        yield "long_prefix32"
    if pos == W - 1:
        yield "long_cut"
    if W <= pos <= body_length - (W - 2):
        yield "extended_unseen_middle"


def score_documents(model, documents, tokenizer, device):
    import torch
    result = []
    with torch.inference_mode():
        for spec, seq in documents:
            size = len(seq) - 2
            counts = defaultdict(lambda: [0, 0., 0., 0])
            scored = 0
            for start, first, last in windows(len(seq)):
                context = torch.tensor([seq[start:last]], device=device)
                pred = model(context).logits[0, first - start - 1:last - start]
                gold = torch.tensor(seq[first:last + 1], device=device)
                logp = pred.float().log_softmax(-1)
                nlls = (-logp.gather(1, gold[:, None]).squeeze(1)).tolist()
                peos = logp[:, tokenizer.eos_token_id].exp().tolist()
                correct = pred.argmax(-1).eq(gold).tolist()
                assert len(nlls) == last - first + 1 and scored + 1 == first
                for i, (nll, p, hit) in enumerate(zip(nlls, peos, correct), start=first):
                    assert math.isfinite(nll) and 0 <= p <= 1
                    for key in groups(i, size):
                        row = counts[key]
                        row[0] += 1
                        row[1] += nll
                        row[2] += p
                        row[3] += int(hit)
                scored = last
            assert scored == size + 1 == counts["all_targets"][0] and counts["all_content"][0] == size
            result.append({**spec, "stats": dict(counts)})
        eligible = [(i, seq) for i, (_, seq) in enumerate(documents) if len(seq) - 2 - (W - 2) >= 16]
        for offset in range(0, len(eligible), 8):
            batch = eligible[offset:offset + 8]
            prompts = torch.tensor([seq[:W - 1] for _, seq in batch], device=device)
            generated = model.generate(inputs=prompts, max_new_tokens=16, do_sample=False, repetition_penalty=1.,
                                       eos_token_id=tokenizer.eos_token_id, use_cache=True)[:, W - 1:].tolist()
            for (index, seq), tokens in zip(batch, generated):
                eos = tokens.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in tokens else None
                tokens = tokens[:eos] if eos is not None else tokens
                matched = 0
                for actual, expected in zip(tokens, seq[W - 1:]):
                    if actual != expected:
                        break
                    matched += 1
                result[index]["greedy"] = {"first_eos_step": eos, "leading_gold_tokens": matched,
                    "generated_tokens": len(tokens), "generated_ids_sha256": hashlib.sha256(encode_json(tokens).encode()).hexdigest()}
    return result


def aggregate(rows):
    total = {}
    for group in sorted(set().union(*(row["stats"] for row in rows))):
        stats = [r["stats"][group] for r in rows if group in r["stats"]]
        n = sum(x[0] for x in stats)
        total[group] = {"docs": len(stats), "tokens": n, "nll": sum(x[1] for x in stats)/n,
                        "document_mean_nll": sum(x[1]/x[0] for x in stats)/len(stats),
                        "eos_probability": sum(x[2] for x in stats)/n, "top1_fraction": sum(x[3] for x in stats)/n}
    gen = [r["greedy"] for r in rows if "greedy" in r]
    total["greedy"] = {"documents": len(gen), "early_eos": sum(x["first_eos_step"] is not None for x in gen),
                       "correct_first_content_token": sum(x["leading_gold_tokens"] > 0 for x in gen),
                       "all_16_gold": sum(x["leading_gold_tokens"] == 16 for x in gen)}
    return total


def paired_intervals(raw, seeds):
    # Descriptive interval for PT minus PP conditional on the specified seeds and source.
    # Resample the document within its prespecified band, keeping all arms and seeds paired.
    intervals = {}
    for group in ("long_eos", "long_tail32"):
        strata = defaultdict(list)
        for i, row in enumerate(raw["official"]):
            if group not in row["stats"]:
                continue
            values = []
            for seed in seeds:
                a = raw[f"PT{seed}"][i]["stats"][group]
                b = raw[f"PP{seed}"][i]["stats"][group]
                assert a[0] == b[0]
                values.append((a[1] - b[1])/a[0])
            strata[row["band"]].append(sum(values)/len(values))
        rng = random.Random(20261202)
        n = sum(map(len, strata.values()))
        estimates = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata.values())/n for _ in range(10000))
        intervals[group] = {"mean_difference": sum(map(sum, strata.values()))/n,
                            "paired_document_percentile_95": [estimates[249], estimates[9749]], "documents": n}
    return intervals


def main(root, tree):
    import datasets  # Keep upstream Windows DLL import order.
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    study = root / "results/pretrain-window-study"
    planfile, matrixfile = study / "inputs/plan.json", study / "matrix.json"
    matrix = json.loads(matrixfile.read_bytes())
    assert file_hash(planfile) == matrix["plan_sha256"]
    plan = json.loads(planfile.read_bytes())
    held = study / "inputs/held.jsonl"
    assert file_hash(held) == plan["files"]["held"]
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    docs = []
    for item, line in zip(plan["rows"]["held"], held.read_text(encoding="utf-8").splitlines(), strict=True):
        content = json.loads(line)["text"]
        assert hashlib.sha256(content.encode()).hexdigest() == item["sha256"]
        ids = tok.encode(content, add_special_tokens=False)
        assert len(ids) == item["length"] and set(ids).isdisjoint(tok.all_special_ids)
        docs.append((item, [tok.bos_token_id, *ids, tok.eos_token_id]))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)).float().cuda().eval()
    weights = {"official": (root / "weights/pretrain_768.pth", plan["official_weight_sha256"])}
    for seed in plan["seeds"]:
        for arm in plan["arms"]:
            key = arm + str(seed)
            weights[key] = (study / "native" / key / "saved/trial_768.pth", matrix["trials"][key]["snapshots"][-1]["file_sha256"])
    raw = {}
    summary = {"plan_sha256": matrix["plan_sha256"], "matrix_sha256": file_hash(matrixfile),
               "scorer_sha256": file_hash(Path(__file__)), "evaluation_dtype": "FP32 (TF32 disabled)",
               "width": W, "stride": STRIDE, "models": {}}
    for key, (file, sha) in weights.items():
        assert file_hash(file) == sha
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
        raw[key] = score_documents(model, docs, tok, "cuda")
        summary["models"][key] = aggregate(raw[key])
        print(key, {k: round(summary["models"][key][k]["nll"], 5)
                    for k in ("all_targets", "long_eos", "long_tail32")}, flush=True)
    summary["primary_paired_document_bootstrap"] = paired_intervals(raw, plan["seeds"])
    outcome = study / "held-documents.jsonl"
    with outcome.open("w", encoding="utf-8", newline="\n") as out:
        for key, rows in raw.items():
            for row in rows:
                out.write(encode_json({"model": key, **row}) + "\n")
    summary["held_documents_file_sha256"] = file_hash(outcome)
    (study / "outcomes.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tree", type=Path)
    a = p.parse_args()
    main(a.root.resolve(), a.tree.resolve())
