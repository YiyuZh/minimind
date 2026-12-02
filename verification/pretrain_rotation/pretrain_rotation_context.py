"""Post-hoc context check for the fixed-window held-out result.

Compare continuous true document context to the registered strided evaluation.
On the same strided interior windows also replace only the first token with BOS.
The latter is an evaluation perturbation. The training runs and frozen primary
outcomes are unchanged. Validate loss with the trainer's native shifted CE and
replay individual greedy requests for the official checkpoint and PT42.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from pretrain_rotation_score import W, aggregate, encode_json, file_hash, groups, windows


def scores(model, seq, tok, full):
    import torch
    stats = defaultdict(lambda: [0, 0., 0., 0])
    steps = [(0, 1, len(seq) - 1)] if full else windows(len(seq))
    for start, first, last in steps:
        source = list(seq[start:last])
        if start:
            source[0] = tok.bos_token_id
        inp = torch.tensor([source], device="cuda")
        logits = model(inp).logits[0, first - start - 1:last - start]
        gold = torch.tensor(seq[first:last + 1], device="cuda")
        logp = logits.log_softmax(-1)
        nll = (-logp.gather(1, gold[:, None]).squeeze(1)).tolist()
        peos = logp[:, tok.eos_token_id].exp().tolist()
        hits = logits.argmax(-1).eq(gold).tolist()
        for pos, (val, p, hit) in enumerate(zip(nll, peos, hits), first):
            extra = "first_window" if pos < W else "later_targets"
            for k in (*groups(pos, len(seq) - 2), extra):
                s = stats[k]
                s[0] += 1
                s[1] += val
                s[2] += p
                s[3] += int(hit)
    return dict(stats)


def verify_registered(model, seq, existing, tok):
    import torch
    total = 0.
    for start, first, last in windows(len(seq)):
        ids = torch.tensor([seq[start:last + 1]], device="cuda")
        labels = ids.clone()
        labels[:, :first-start] = -100
        loss = model(ids, labels=labels).loss.item()
        total += (last - first + 1)*loss
    err = abs(total - existing["stats"]["all_targets"][1]) / (len(seq) - 1)
    match = None
    if "greedy" in existing:
        pred = model.generate(inputs=torch.tensor([seq[:W-1]], device="cuda"), max_new_tokens=16,
                              do_sample=False, use_cache=True, repetition_penalty=1.,
                              eos_token_id=tok.eos_token_id)[0, W-1:].tolist()
        match = hashlib.sha256(encode_json(pred).encode()).hexdigest() == existing["greedy"]["generated_ids_sha256"]
    return err, match


def main(root, tree):
    import datasets
    from transformers import AutoTokenizer
    import torch
    sys.path.insert(0, str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    work = root / "results/pretrain-window-study"
    plan = json.loads((work / "inputs/plan.json").read_bytes())
    matrix = json.loads((work / "matrix.json").read_bytes())
    primary = json.loads((work / "outcomes.json").read_bytes())
    held = work / "held-documents.jsonl"
    assert file_hash(held) == primary["held_documents_file_sha256"]
    original = defaultdict(dict)
    for line in held.read_text("utf-8").splitlines():
        r = json.loads(line)
        original[r["model"]][r["sha256"]] = r
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    docs = []
    for spec, line in zip(plan["rows"]["held"], (work / "inputs/held.jsonl").read_text("utf-8").splitlines(), strict=True):
        text = json.loads(line)["text"]
        assert hashlib.sha256(text.encode()).hexdigest() == spec["sha256"]
        docs.append((spec, [tok.bos_token_id, *tok.encode(text, add_special_tokens=False), tok.eos_token_id]))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
    assert max(len(s) for _, s in docs) <= model.config.max_position_embeddings
    report = {"outcomes_sha256": file_hash(work / "outcomes.json"), "script_sha256": file_hash(Path(__file__)),
              "full_context_max_document_tokens_including_markers": max(len(seq) for _, seq in docs),
              "models": {}, "native_checks": {}}
    with torch.inference_mode():
        for key in primary["models"]:
            if key == "official":
                file, sha = root / "weights/pretrain_768.pth", plan["official_weight_sha256"]
            else:
                file = work / "native" / key / "saved/trial_768.pth"
                sha = matrix["trials"][key]["snapshots"][-1]["file_sha256"]
            assert file_hash(file) == sha
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
            checks, methods = [], {}
            for label, full in (("continuous", True), ("interior_first_token_replaced_with_bos", False)):
                rows = []
                for spec, seq in docs:
                    stats = scores(model, seq, tok, full)
                    rows.append({**spec, "stats": stats})
                    if full and key in ("official", "PT42"):
                        checks.append(verify_registered(model, seq, original[key][spec["sha256"]], tok))
                summary = aggregate(rows)
                summary.pop("greedy")
                methods[label] = summary
            report["models"][key] = methods
            if checks:
                delta = max(x[0] for x in checks)
                assert delta < 2e-5, delta
                report["native_checks"][key] = {"documents": len(checks), "max_abs_per_token_nll_error": delta,
                    "greedy_single_matches": sum(x[1] is True for x in checks), "greedy_single_attempts": sum(x[1] is not None for x in checks)}
            print(key, {k: round(v["long_tail32"]["nll"], 6) for k, v in methods.items()}, flush=True)
    (work / "context.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*[Path(v).resolve() for v in sys.argv[1:]])
