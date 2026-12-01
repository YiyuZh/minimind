"""Keep weights, passages and decoding fixed while removing the native empty assistant-thought suffix."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace


EMPTY = "<think>\n\n</think>\n\n"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(root, sha):
    root = root.resolve()
    tree = root / "trees" / ("retrieval-final-" + sha[:8])
    out = root / "results" / ("retrieval-final-" + sha[:8])
    frozen = read(out / "replay.json")
    assert frozen["candidate"] == sha and len(frozen["evaluations"]) == 9
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    from dataset.lm_dataset import SFTDataset
    import torch
    from transformers import AutoTokenizer
    from eval_llm import init_model
    from scripts.eval_retrieval import generate_answer, evaluate, read_cases, score_changed_answers, score_continuations
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    cases, case_sha = read_cases(root / "validation-inputs" / "retrieval-holdout.jsonl")
    output = {"candidate": sha, "cases_sha256": case_sha, "removed_suffix": EMPTY, "training_labels": {}, "models": {},
              "design": "One fixed intervention at inference: remove only the exact final empty thought block. Same 30 rows, all passages, roles, instruction, greedy decoding, per-answer budget of 48 and stored weights. Pre-specified readouts: exact on complete evidence, abstention with evidence, and exact with evidence plus abstention on removing it. Exploratory use of the same holdout after seeing its primary results."}
    for order in (17, 42):
        data = SFTDataset(str(root/"validation-inputs"/f"retrieval-train-order-{order}.jsonl"), tokenizer, max_length=160)
        idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(42)).tolist()
        random.seed(42)
        labels = {"with_block": 0, "without_block": 0, "visible_answer_tokens": 0, "supervised_positions": 0}
        for index in idx:
            ids, ys = data[index]
            sample = data.samples[index]["conversations"][-1]["content"]
            raw = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
            assert sample in raw
            labels["with_block" if EMPTY in raw else "without_block"] += 1
            labels["visible_answer_tokens"] += len(tokenizer.encode(sample, add_special_tokens=False))
            labels["supervised_positions"] += int((ys[1:] != -100).sum())
        output["training_labels"][str(order)] = labels
    names = ("official-sft", "official-teacher", "retrieval_ce_17", "retrieval_kd_17", "retrieval_ce_42", "retrieval_kd_42")
    for name in names:
        trained = name.startswith("retrieval_")
        folder = root / "weights" / "retrieval-checkpoints" if trained else root / "weights"
        weight = name if trained else "full_sft"
        moe = name == "official-teacher"
        args = SimpleNamespace(load_from=str(tree/"model"), save_dir=str(folder), weight=weight, hidden_size=768,
                               num_hidden_layers=8, inference_rope_scaling=False, use_moe=int(moe), lora_weight="None",
                               lora_rank=16, device="cuda", open_thinking=0, max_new_tokens=48)
        weight_file = folder / (weight + "_768" + ("_moe" if moe else "") + ".pth")
        with weight_file.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == frozen["evaluations"][name]["checkpoint_sha256"]
        model, tok = init_model(args)
        template = tok.apply_chat_template
        def without_suffix(messages, **kwargs):
            rendered = template(messages, **kwargs)
            assert rendered.endswith(EMPTY)
            return rendered[:-len(EMPTY)]
        tok.apply_chat_template = without_suffix
        result = evaluate(cases, 2, lambda messages: generate_answer(model, tok, args, messages, "chat"))
        score_changed_answers(result, lambda prompt, choices: score_continuations(model, tok, args.device, prompt, choices))
        stock = read(out / (name + ".json"))
        assert stock["settings"]["cases_sha256"] == case_sha
        for old, new in zip(stock["cases"], result["cases"], strict=True):
            assert old["id"] == new["id"]
            for mode, r in new["runs"].items():
                assert old["runs"][mode]["prompt"] == r["prompt"] + EMPTY
                assert old["runs"][mode]["source_ids"] == r["source_ids"]
        output["models"][name] = {"default": stock["summary"], "without_empty_block": result["summary"],
                                  "cases": [{"id": r["id"], "runs": {mode: {k: v[k] for k in ("raw", "answer", "finish")}
                                                   for mode, v in r["runs"].items()}} for r in result["cases"]],
                                  "pair_scores": result["candidate_scores"]}
        (out / "empty-think-control.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, result["summary"]["answerable"], flush=True)
        del model, tok, template
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
