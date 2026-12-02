"""Post-hoc position sensitivity of greedy EOS, with real unfinished continuations.

The matched arm holds the true next 16 tokens fixed and removes only the oldest
body tokens after BOS. The native-prefix arm uses the actual document prefix
at each length. Cache/no-cache is also checked on the 339-token prompt.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from pretrain_rotation_score import encode_json, file_hash


def probe(model, docs, tok, length, endpoint, cache):
    import torch
    eos_steps, lengths, forced = Counter(), Counter(), Counter()
    predictions = {}
    probability = [0.] * 16
    for off in range(0, len(docs), 8):
        batch = docs[off:off + 8]
        prompts = [[tok.bos_token_id, *seq[endpoint-length+1:endpoint]] for _, seq in batch]
        future = [seq[endpoint:endpoint+16] for _, seq in batch]
        assert all(len(p) == length for p in prompts)
        assert all(len(g) == 16 and not set(g).intersection(tok.all_special_ids) for g in future)
        x = torch.tensor(prompts, device="cuda")
        pred = model.generate(inputs=x, max_new_tokens=16, do_sample=False, repetition_penalty=1.,
                              eos_token_id=tok.eos_token_id, use_cache=cache)[:, length:].tolist()
        # With true continuation tokens in the context, is EOS also the model's preferred next token?
        ids = torch.tensor([p + g[:-1] for p, g in zip(prompts, future)], device="cuda")
        logits = model(ids).logits[:, -16:, :]
        probs = logits.softmax(-1)[:, :, tok.eos_token_id].sum(0).tolist()
        top_eos = logits.argmax(-1).eq(tok.eos_token_id).sum(0).tolist()
        for i in range(16):
            probability[i] += probs[i]
            forced[i+1] += top_eos[i]
        for (key, _), ids in zip(batch, pred):
            step = ids.index(tok.eos_token_id)+1 if tok.eos_token_id in ids else None
            eos_steps[str(step) if step else "none"] += 1
            if step:
                lengths[length+step] += 1
                ids = ids[:step]
            predictions[key] = hashlib.sha256(encode_json(ids).encode()).hexdigest()
    return {"documents": len(docs), "early_eos": len(docs) - eos_steps["none"], "first_eos_steps": dict(eos_steps),
            "sequence_lengths_including_eos": dict(lengths), "gold_context_eos_top1_by_step": list(forced.values()),
            "gold_context_mean_eos_probability_by_step": [p/len(docs) for p in probability]}, predictions


def main(root, tree):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    work = root / "results/pretrain-window-study"
    plan = json.loads((work / "inputs/plan.json").read_bytes())
    matrix = json.loads((work / "matrix.json").read_bytes())
    summary = json.loads((work / "outcomes.json").read_bytes())
    primary = work / "held-documents.jsonl"
    assert file_hash(primary) == summary["held_documents_file_sha256"]
    original = {}
    for line in primary.read_text("utf-8").splitlines():
        item = json.loads(line)
        if "greedy" in item:
            original[item["model"], item["sha256"]] = item["greedy"]["generated_ids_sha256"]
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    docs = []
    for spec,line in zip(plan["rows"]["held"], (work / "inputs/held.jsonl").read_text("utf-8").splitlines(), strict=True):
        text = json.loads(line)["text"]
        assert hashlib.sha256(text.encode()).hexdigest() == spec["sha256"]
        seq = [tok.bos_token_id, *tok.encode(text, add_special_tokens=False)]
        if len(seq) >= 339+16:
            docs.append((spec["sha256"], seq))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
    result = {"primary_sha256": file_hash(work / "outcomes.json"), "script_sha256": file_hash(Path(__file__)),
              "max_new_tokens": 16, "models": {}}
    with torch.inference_mode():
        for key in ("official", "PP42", "PT42", "TT42", "TP42"):
            if key == "official":
                p, sha = root / "weights/pretrain_768.pth", plan["official_weight_sha256"]
            else:
                p = work / "native" / key / "saved/trial_768.pth"
                sha = matrix["trials"][key]["snapshots"][-1]["file_sha256"]
            assert file_hash(p) == sha
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
            result["models"][key] = obs = {}
            for length in (256, 307, 323, 331, 335, 339, 347, 351, 383):
                if length <= 339:
                    joined, _ = probe(model, docs, tok, length, 339, True)
                    obs[f"matched_{length}"] = joined
                sample = [(h, s) for h,s in docs if len(s) >= length+16]
                real, hashes = probe(model, sample, tok, length, length, True)
                obs[f"native_{length}"] = real
                if length == 339:
                    assert all(original[key,h] == v for h,v in hashes.items())
                    uncached, replay = probe(model, sample, tok, length, length, False)
                    obs["native_339_nocache"] = uncached
                    obs["cache_equal_generated_fingerprints"] = sum(replay[h] == v for h,v in hashes.items())
            print(key, [(n, obs[f"matched_{n}"]["early_eos"]) for n in (256,307,323,331,335,339)], flush=True)
    (work / "stops.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*[Path(v).resolve() for v in sys.argv[1:]])
