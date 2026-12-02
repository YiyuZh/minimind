"""Freeze fresh public documents and a matched supervision budget for the context-length study."""
import hashlib
import json
from pathlib import Path
import sys


REFERENCE = "ec67b62280f9c908a656b2ef0d8b5f81b6fe86f5"
SOURCE = "ab8f794b49f9a542784f831bf39b398e4ef89c71f590ecd446ae7767e78f7acd"
PRIOR = "1a8798ff838d72de5577b3157125fa81ee183cceb0bf4686df865f9ed916d509"
WEIGHT = "0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"
SEEDS = [19, 47, 83]
ARMS = ["fixed", "mixed", "short_context", "long_context", "donor_context"]
COUNTS = {"short": (48, 48), "near": (48, 32), "long": (80, 48), "extended": (16, 16)}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def order(tag, key):
    return sha(("minimind-true-context-v1/" + tag + "/" + key).encode())


def band(size):
    for name, low, high in (("short",64,279), ("near",332,365), ("long",431,650), ("extended",651,float("inf"))):
        if low <= size <= high:
            return name
    return None


def make(sample, prior, tree, out):
    from transformers import AutoTokenizer
    assert sha(sample.read_bytes()) == SOURCE and sha(prior.read_bytes()) == PRIOR
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    special = set(tok.all_special_ids)
    docs, old = {}, {"natural": [], "cut": []}
    for line in sample.read_text("utf8").splitlines():
        text = json.loads(line)["text"]
        key = sha(text.encode())
        if key in docs:
            continue
        ids = tuple(tok.encode(text, add_special_tokens=False))
        docs[key] = (text, ids)
        if len(ids) > 64:
            name = "cut" if len(ids)>338 else "natural"
            if name == "natural" or ids[338] not in special:
                old[name].append(key)
    excluded = {k for ids in old.values() for k in sorted(ids)[:144]}
    excluded.update(v["sha256"] for rows in json.loads(prior.read_bytes())["rows"].values() for v in rows)
    assert len(excluded) == 704
    used = {docs[k][1] for k in excluded}
    bands = {k: [] for k in COUNTS}
    for key, (_, ids) in docs.items():
        b = band(len(ids))
        if not b or key in excluded or ids in used or special.intersection(ids):
            continue
        used.add(ids)
        bands[b].append(key)
    for keys in bands.values():
        keys.sort(key=lambda k: order("selection", k))
    def entry(k):
        return {"sha256": k, "length": len(docs[k][1]), "band": band(len(docs[k][1]))}
    train = [entry(k) for b,(n,_) in COUNTS.items() for k in bands[b][:n]]
    shingles = {ids[i:i+32] for row in train for ids in (docs[row["sha256"]][1],) for i in range(len(ids)-31)}
    held = []
    rejected = 0
    for b, (n, m) in COUNTS.items():
        selected = []
        for key in bands[b][n:]:
            ids = docs[key][1]
            if any(ids[i:i+32] in shingles for i in range(len(ids)-31)):
                rejected += 1
                continue
            selected.append(entry(key))
            if len(selected) == m:
                break
        assert len(selected) == m
        held.extend(selected)
    # Each pair has the same band. Four pairs per minibatch give eight documents.
    pairs = []
    for b in COUNTS:
        rows = sorted((r for r in train if r["band"] == b), key=lambda r: order("pair", r["sha256"]))
        pairs.extend([rows[i], rows[i+1]] for i in range(0, len(rows), 2))
    pairs.sort(key=lambda pair: order("pair-order", pair[0]["sha256"]))
    train = [r for pair in pairs for r in pair]
    held.sort(key=lambda r: order("held-order", r["sha256"]))
    assert len(train) == 192 and len(held) == 144
    assert {r["sha256"] for r in train}.isdisjoint({r["sha256"] for r in held} | excluded)
    assert {r["sha256"] for r in held}.isdisjoint(excluded)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (("train",train),("held",held)):
        data = "".join(json.dumps({"text": docs[r["sha256"]][0]},ensure_ascii=False)+"\n" for r in rows).encode()
        (out/(name+".jsonl")).write_bytes(data)
        hashes[name] = sha(data)
    plan = {"source_sha256": SOURCE, "last_plan_sha256": PRIOR, "reference": REFERENCE, "official_weight_sha256": WEIGHT,
            "excluded_prior_documents": len(excluded), "available": {k:len(v) for k,v in bands.items()},
            "held_rejected_for_shared_32_token_span": rejected, "train": train, "held": held, "files": hashes,
            "seeds": SEEDS, "arms": ARMS, "prefix_lengths": [307,331,335,339,347,351,383,399,415], "horizon": 16,
            "training": "Official dense 64M pretraining checkpoint. Two epochs, 48 native AdamW steps, batch eight, accumulation one, BF16, learning rate 1e-5 and native cosine decay. A shuffled item is a pair of documents in the same length band. All arms use the same order and tensors padded to 400.",
            "native_windows": "Fixed uses native width 340 for all. Mixed uses widths 296 and 384 within every long/extended pair and swaps sides in epoch two. Short and near-ending documents keep the native 340 crop. Long documents exceed both limits. The exact number of genuine labels in each optimizer step must match fixed.",
            "matched_labels": "For long/extended documents use a 376-, 384- or 400-token true prefix, assigned by document hash modulo three. For near endings use the full text with genuine EOS. For these rows supervise only true positions 66 onward (BOS at zero). Long_context retains the original BOS and prefix. Short_context removes the 64 oldest body tokens after BOS. Donor_context substitutes the paired training document's first 64 body tokens. All three arms have identical gold tokens at every step. Short documents remain complete and unchanged.",
            "primary": "Mixed versus fixed at each seed: number of the 64 fresh long documents with greedy EOS within 16 generated tokens after a 339-token true prompt. Lower is better. Measure true EOS NLL on the 48 fresh short documents. Calibrate against the untouched official checkpoint. Native prefix length includes BOS.",
            "guards": "Report true EOS NLL also on 32 near-boundary endings, all-target continuous true-document NLL, and gold-context probability and top-1 EOS through the next 16 positions. Report all nine lengths including 383, 399 and 415. Report correct first token and whole reference span. Use original document start. FP32 with TF32 disabled.",
            "decision": "For a positive recommendation on this panel, mixed must reduce early-stop rate by at least 20 percentage points at each seed, while mean short EOS NLL rises by at most 0.10 nats, near EOS NLL by at most 0.15 and all-target NLL by at most 0.05 versus fixed. Report all metrics even on failure. No seed or checkpoint selection.",
            "limits": "The additional prefix in the matched arms changes both position relative to BOS and available context. The donor test checks semantic identity of the oldest prefix. All held documents are fresh for these continuation studies, not necessarily unseen in original official pretraining. This is a bounded public sample."}
    dump(out/"plan.json", plan)
    print("frozen", sha((out/"plan.json").read_bytes()), {b:len(v) for b,v in bands.items()}, "rejected",rejected,flush=True)


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
