"""Paired short continued-pretraining runs, with document-disjoint boundary evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("variant", choices=["red", "fixed"])
    args = parser.parse_args()
    root = args.root
    tree = root / "trees" / ("pretrain-boundaries-" + args.variant)
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    from dataset.lm_dataset import PretrainDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    data = root / "validation-inputs" / "pretrain-sample.jsonl"
    dataset = PretrainDataset(str(data), tok, max_length=340)
    groups = {"cut": [], "natural": []}
    seen = set()
    for i, line in enumerate(data.read_text(encoding="utf-8").splitlines()):
        text = json.loads(line)["text"]
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        tokens = tok.encode(text, add_special_tokens=False)
        if len(tokens) <= 64:
            continue
        category = "cut" if len(tokens) > 338 else "natural"
        last = tokens[338] if category == "cut" else tok.eos_token_id
        if category == "cut" and last in tok.all_special_ids:
            continue
        groups[category].append((key, i, last))
    for entries in groups.values():
        entries.sort()
        assert len(entries) >= 144
    train = [item for entries in groups.values() for item in entries[:96]]
    held = {label: entries[96:144] for label, entries in groups.items()}
    assert set(x[0] for x in train).isdisjoint(x[0] for v in held.values() for x in v)
    examples = {i: dataset[i] for _, i, _ in train}
    model_file = root / "weights" / "pretrain_768.pth"
    with model_file.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == "0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"
    weights = torch.load(model_file, map_location="cpu", weights_only=True)

    @torch.inference_mode()
    def evaluate(model):
        model.eval()
        result = {}
        for label, entries in held.items():
            metrics = []
            for _, idx, expected in entries:
                text_ids = tok.encode(dataset.samples[idx]["text"], add_special_tokens=False)
                prefix = [tok.bos_token_id, *text_ids[:338]]
                ids = torch.tensor([prefix], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, logits_to_keep=1).logits[0, -1].float()
                logp = logits.log_softmax(dim=-1)
                metrics.append([-logp[expected].item(), logp[tok.eos_token_id].exp().item(), float(logits.argmax().item() == expected)])
            result[label] = dict(zip(("next_token_nll", "eos_probability", "top1_fraction"),
                                     [sum(col)/len(col) for col in zip(*metrics)]))
        return result

    report = {"variant": args.variant, "weight_sha256": sha, "max_length": 340, "learning_rate": 0.00001,
              "updates": 48, "batch": 4, "training_docs_per_category": 96, "held_out_per_category": 48,
              "train_keys_sha256": hashlib.sha256("".join(x[0] for x in train).encode()).hexdigest(),
              "held_out_keys_sha256": hashlib.sha256("".join(x[0] for v in held.values() for x in v).encode()).hexdigest(),
              "seeds": {}}
    for seed in (17, 42):
        torch.manual_seed(seed)
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
        model.load_state_dict(weights, strict=True)
        model.to("cuda")
        if "initial" not in report:
            report["initial"] = evaluate(model)
        order = list(train)
        random.Random(seed).shuffle(order)
        opt = torch.optim.AdamW(model.parameters(), lr=report["learning_rate"])
        model.train()
        for offset in range(0, len(order), 4):
            xs, ys = zip(*(examples[i] for _, i, _ in order[offset:offset+4]))
            ids, labels = torch.stack(xs).cuda(), torch.stack(ys).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(ids, labels=labels)
                loss = outputs.loss + outputs.aux_loss
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        report["seeds"][seed] = evaluate(model)
        print(args.variant, seed, report["seeds"][seed], flush=True)
        del outputs, loss, model, opt
    (root / "results" / ("pretrain-boundaries-step-" + args.variant + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
