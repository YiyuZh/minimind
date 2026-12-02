"""Measure free factual continuation, candidate preference, and ordinary-text retention."""
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import sys

from pretrain_plan import PRETRAIN, WEIGHT, held_documents
from sufficiency_plan import save, sha


def read(path):
    return json.loads(path.read_bytes())


def prefix(case, order, tok):
    docs = case["passages"] if order == "ranked" else case["passages"][::-1]
    return tok.bos_token + "\n".join([*docs, case["cue"]])


def right(raw, finish, gold):
    return raw.startswith(gold + "。") or (raw == gold and finish == "eos")


def free_metrics(rows, responses):
    scores = {}
    for vocab in ("seen", "novel"):
        for style in ("register", "ledger"):
            subset = [c for c in rows if (c["vocab"], c["style"]) == (vocab, style)]
            assert len(subset) == 128
            hits = {}
            for c in subset:
                for mode in ("ranked", "reversed"):
                    out = responses[c["id"] + "/" + mode]
                    hits[c["id"], mode] = right(out["raw"], out["finish"], c["gold"])
            entry = {"conditions": len(hits), "exact": sum(hits.values())}
            for field in ("query_pair", "fact_pair"):
                groups = defaultdict(list)
                for c in subset:
                    groups[c[field]].extend(hits[c["id"], mode] for mode in ("ranked", "reversed"))
                assert len(groups) == 64 and set(map(len, groups.values())) == {4}
                entry[field + "_strict"] = sum(all(seq) for seq in groups.values())
            scores[vocab + "/" + style] = entry
    return scores


def probe(model, tok, rows, fast, stage):
    import torch
    keys = {c["id"] + "/" + mode: prefix(c, mode, tok)
            for c in rows for mode in ("ranked", "reversed")}
    assert len(set(keys.values())) == len(keys) == 1024
    primary = {keys[c["id"] + "/" + mode] for c in rows if c["vocab"] == "novel" and c["style"] == "register"
               for mode in ("ranked", "reversed")}
    assert len(primary) == 256
    batch = fast.batched(model, tok, keys.values(), 12)
    changes = {}
    for p in sorted(primary):
        ids = tok.encode(p, add_special_tokens=False)
        x = torch.tensor([ids], device=model.device)
        out = model.generate(inputs=x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=12,
                             repetition_penalty=1., eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        single = fast.visible(tok, p, out[0, len(ids):].tolist())
        if any(single[k] != batch[p][k] for k in ("raw", "finish", "output_tokens")):
            changes[hashlib.sha256(p.encode()).hexdigest()] = {k: batch[p][k] for k in ("raw", "finish", "output_tokens")}
        batch[p] = single
    obs = {k: {"raw": batch[p]["raw"], "finish": batch[p]["finish"], "tokens": batch[p]["output_tokens"],
               "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(), "scalar": p in primary} for k, p in keys.items()}
    scores = stage.score(stage.make_jobs(rows, tok), model)
    summary = {"free": free_metrics(rows, obs),
               "forced": {v: stage.measures([c for c in rows if c["vocab"] == v], scores) for v in ("seen", "novel")},
               "primary_scalar_checks": len(primary), "batch_scalar_differences": len(changes)}
    return {"free": obs, "forced": scores, "primary_batch_replacements": changes}, summary


def main(root, tree, previous, study):
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(previous))
    sys.path.insert(0, str(study/"natural-reference"))
    import datasets
    import torch
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from transformers import AutoTokenizer
    import source_eval as fast
    import source_stage as stage
    import cross_eval as natural
    from source_train import verify_tree
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify_tree(tree, PRETRAIN, root/"sources/sufficiency-pretraining-3e158058.zip",
                ["model/model_minimind.py", "model/tokenizer.json", "model/tokenizer_config.json"])
    cfg = read(study/"pt-inputs/pretrain-plan.json")
    area = study/"pretraining"
    mat = read(area/"training.json")
    assert len(mat["fits"]) == 9 and cfg["official"] == WEIGHT
    inp = study/"pt-inputs/cloze.jsonl"
    assert sha(inp) == cfg["files"]["cloze.jsonl"]
    rows = [json.loads(line) for line in inp.read_bytes().splitlines()]
    assert rows == held_documents()
    guard_dir = root/"results/pretrain-context-study/confirmation"
    assert sha(guard_dir/"inputs/plan.json") == "81c67d6fcef9a7a40bc6f76f73f31e9f64263e9121b7817340262092b9d2eb93"
    assert sha(guard_dir/"inputs/held.jsonl") == cfg["guard_sha"]
    metas = read(guard_dir/"inputs/plan.json")["held"]
    original = read(guard_dir/"outcomes.json")["models"]["official"]
    tok = AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True)
    held = []
    for m, b in zip(metas, (guard_dir/"inputs/held.jsonl").read_bytes().splitlines(), strict=True):
        text = json.loads(b)["text"]
        ids = tok.encode(text, add_special_tokens=False)
        assert m["sha256"] == hashlib.sha256(text.encode()).hexdigest() and len(ids) == m["length"]
        assert set(ids).isdisjoint(tok.all_special_ids)
        held.append((m, [tok.bos_token_id, *ids, tok.eos_token_id]))
    assert len(held) == len({m["sha256"] for m,_ in held}) == 144
    weights = {"released-pretrain": (root/"weights/pretrain_768.pth", WEIGHT)}
    weights.update({k: (area/"trials"/k/"balanced_study_768.pth", v["weight"]) for k,v in mat["fits"].items()})
    target = area/"evaluation.json"
    sig = dict(training=sha(area/"training.json"), plan=sha(study/"pt-inputs/pretrain-plan.json"),
               evaluator=sha(Path(__file__)), natural_code=sha(Path(natural.__file__)),
               choice_code=sha(Path(stage.__file__)), decode_code=sha(Path(fast.__file__)))
    book = read(target) if target.exists() else {"signature": sig, "models": {}}
    assert book["signature"] == sig
    (area/"reports").mkdir(exist_ok=True)
    for tag, (wp, digest) in weights.items():
        file = area/"reports"/(tag + ".json.gz")
        assert sha(wp) == digest
        if tag in book["models"]:
            assert sha(file) == book["models"][tag]["sha256"]
            continue
        state = torch.load(wp, map_location="cpu", weights_only=True)
        with torch.inference_mode():
            model = MiniMindForCausalLM(MiniMindConfig()).eval()
            model.load_state_dict(state, strict=True)
            model = model.half().cuda()
            raw, summary = probe(model, tok, rows, fast, stage)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
            model.load_state_dict(state, strict=True)
            natural_rows = natural.evaluate(model, held, tok, [339], 16)
            stats = natural.summarize(natural_rows, [339], 16)
            if tag == "released-pretrain":
                assert abs(stats["all_nll"] - original["all_nll"]) < 0.00001
                assert abs(stats["natural"]["short"]["eos_nll"] - original["natural"]["short"]["eos_nll"]) < 0.00001
                assert stats["prefixes"]["339"]["early_eos"] == original["prefixes"]["339"]["early_eos"]
            raw["natural"] = natural_rows
            payload = (json.dumps(raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()
            fast.write_gz(file, payload)
            book["models"][tag] = dict(weight=digest, sha256=sha(file), natural=stats, **summary)
            save(target, book)
            print(tag, summary["free"]["novel/register"], stats["all_nll"], stats["natural"]["short"]["eos_nll"], flush=True)
            del model, state
            gc.collect()
            torch.cuda.empty_cache()
    assert len(book["models"]) == 10
    print("ALL TEN PRETRAINING AND RETENTION PANELS COMPLETE", flush=True)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:5]))
