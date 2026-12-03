"""Ask the released MoE teacher for the evidence supporting a known answer."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
from real_train import EVALUATOR, WEIGHTS, archive_tree, read, save, sha

LETTERS = ("A", "B", "C")
ORDERS = ("ranked", "reversed")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prompt(case, order, choices, extract=False):
    passages = list(zip(LETTERS, case["passages"], strict=True))
    if order == "reversed":
        passages.reverse()
    display = "\n".join(f"[{label}] {p['text']}" for label, p in passages)
    if extract:
        task = "根据所给资料核对参考答案。能证实时，逐字摘录一处交代问题对象和答案关系的原文，只输出该引文。缺少依据时只输出「资料不足」。"
    else:
        task = "核对参考答案。选择能够完整证明这个答案的一组资料。资料不足时选无依据。只输出选项数字。"
    content = (
        f"问题：{case['question']}\n参考答案：{case['answers'][0]}\n资料：\n{display}"
    )
    if not extract:
        options = "\n".join(
            f"{i}. {', '.join(option) if option else '无依据'}"
            for i, option in enumerate(choices, 1)
        )
        content += "\n选项：\n" + options
    return [{"role": "system", "content": task}, {"role": "user", "content": content}]


def select_model(root):
    tree = archive_tree(root, "bound", EVALUATOR)
    sys.path.insert(0, str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    weight = root / "weights/full_sft_768_moe.pth"
    assert sha(weight) == WEIGHTS[weight.name]
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    model = MiniMindForCausalLM(
        MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=True)
    )
    model.load_state_dict(
        torch.load(weight, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().half().to("cuda"), tok, weight


def classify(model, tok, cases, choices):
    import torch
    from scripts.eval_retrieval import _support_sets

    codes = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
    assert len(set(tuple(v) for v in codes)) == 4 and all(len(v) == 1 for v in codes)
    code_ids = [v[0] for v in codes]
    tasks = defaultdict(list)
    rows = {}
    for case in cases:
        key = case["id"]
        source_ids = {
            p["id"]: label for p, label in zip(case["passages"], LETTERS, strict=True)
        }
        visible = [
            tuple(sorted(source_ids[s] for s in group))
            for group in _support_sets(case, case["answers"][0])
            if group.issubset(source_ids)
        ]
        assert len(visible) <= 1 and (not visible or visible[0] in choices)
        rows[key] = {"gold": list(visible[0]) if visible else [], "orders": {}}
        for order in ORDERS:
            rows[key]["orders"][order] = [None] * 4
            for turn in range(4):
                permutation = choices[turn:] + choices[:turn]
                text = tok.apply_chat_template(
                    prompt(case, order, permutation),
                    tokenize=False,
                    add_generation_prompt=True,
                    open_thinking=False,
                )
                ids = tok.encode(text, add_special_tokens=False)
                assert all(
                    tok.encode(text + str(i), add_special_tokens=False) == ids + [idx]
                    for i, idx in enumerate(code_ids, 1)
                )
                tasks[len(ids)].append(
                    (key, order, turn, ids, hashlib.sha256(text.encode()).hexdigest())
                )
    with torch.inference_mode():
        for group in tasks.values():
            for at in range(0, len(group), 4):
                block = group[at : at + 4]
                ids = torch.tensor([v[3] for v in block], device="cuda")
                logits = (
                    model(
                        ids,
                        attention_mask=torch.ones_like(ids),
                        logits_to_keep=1,
                        use_cache=False,
                    )
                    .logits[:, -1]
                    .float()
                )
                selected = torch.log_softmax(logits[:, code_ids], dim=-1)
                for item, values, top in zip(
                    block, selected.tolist(), logits.argmax(-1).tolist(), strict=True
                ):
                    key, order, turn, _, fingerprint = item
                    rows[key]["orders"][order][turn] = {
                        "logp": values,
                        "native_top_token": top,
                        "prompt_sha256": fingerprint,
                    }
    for row in rows.values():
        selected = []
        for order in ORDERS:
            scores = [
                sum(
                    row["orders"][order][turn]["logp"][(i - turn) % 4]
                    for turn in range(4)
                )
                / 4
                for i in range(4)
            ]
            winners = [i for i, score in enumerate(scores) if score == max(scores)]
            selected.append(list(choices[winners[0]]) if len(winners) == 1 else [])
        row["selected_by_order"] = selected
        row["selected"] = selected[0] if selected[0] == selected[1] else []
    return {"choices": choices, "code_tokens": code_ids, "rows": rows}


def generate_quotes(model, tok, cases):
    from scripts.eval_retrieval import generate_answer

    args = SimpleNamespace(device="cuda", max_new_tokens=96, open_thinking=False)
    rows = {}
    for case in cases:
        rows[case["id"]] = {}
        for order in ORDERS:
            value = generate_answer(
                model, tok, args, prompt(case, order, [], True), "chat"
            )
            text = value.pop("prompt")
            value["prompt_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            rows[case["id"]][order] = value
    return rows


def main(root, study, panel):
    model, tok, weight = select_model(root)
    old = HERE.parent / "retrieval_supervision"
    inputs = (
        [old / "fresh.jsonl"]
        if panel == "drcd"
        else [study / "inputs/train.jsonl", study / "inputs/held.jsonl"]
    )
    cases = [case for p in inputs for case in read_rows(p)]
    choices = (
        [("A",), ("B",), ("C",), ()]
        if panel == "drcd"
        else [("A", "B"), ("A", "C"), ("B", "C"), ()]
    )
    sig = {
        "weight": sha(weight),
        "script": sha(Path(__file__)),
        "evaluator": EVALUATOR,
        "protocol": sha(HERE / "protocol.json"),
        "inputs": [sha(p) for p in inputs],
    }
    report = study / (panel + "-teacher.json")
    if not report.is_file():
        save(report, {"signature": sig, **classify(model, tok, cases, choices)})
    assert read(report)["signature"] == sig
    if panel == "drcd":
        quotes = study / "drcd-quotes.json"
        if not quotes.is_file():
            save(quotes, {"signature": sig, "rows": generate_quotes(model, tok, cases)})
        assert read(quotes)["signature"] == sig
    print(panel, "teacher finished", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("panel", choices=("drcd", "hotpot"))
    args = p.parse_args()
    main(args.root.resolve(), args.study.resolve(), args.panel)
