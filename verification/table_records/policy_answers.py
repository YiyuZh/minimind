"""Generate final answers to held-out public arithmetic questions with released MiniMind checkpoints."""
import argparse
import copy
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import datasets
import torch
from transformers import AutoTokenizer
from dataset.lm_dataset import AgentRLDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_agent as agent
from trainer.rollout_engine import TorchRolloutEngine
from reward_checks import call_text, expressions, obtain

WEIGHTS = {
    "agent_768": "220637d2e8217f2a6dc6dbe705e649aaa316964fa91f0e3815888ffb16f6b320",
    "full_sft_768": "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
}


def selected(dataset):
    groups = defaultdict(list)
    for index, sample in enumerate(dataset):
        gt = sample["gt"]
        if len(gt) not in (2, 3) or len(set(map(float, gt))) != len(gt):
            continue
        question = sample["messages"][-1]["content"]
        pairs = expressions(agent, question)
        if len(pairs) != len(gt) or not all(
            math.isclose(v, float(g), rel_tol=0, abs_tol=1e-7) for (_, v), g in zip(pairs, gt)
        ):
            continue
        names = {t["function"]["name"] for t in sample["tools"]}
        if "calculate_math" not in names:
            continue
        language = "zh" if re.search(r"[\u4e00-\u9fff]", question) else "en"
        key = hashlib.sha256(("public-native-math-v1/" + str(index)).encode()).hexdigest()
        groups[language, len(gt)].append((key, index, [expr for expr, _ in pairs]))
    assert len(groups) == 4
    for group in sorted(groups):
        items = sorted(groups[group])[:12]
        assert len(items) == 12
        for position, (_, index, exprs) in enumerate(items):
            yield group[0], position, index, exprs


def truth_trace(sample, exprs):
    messages = copy.deepcopy(sample["messages"])
    names = {t["function"]["name"] for t in sample["tools"]}
    receipts = [agent.execute_tool("calculate_math", {"expression": e}, names) for e in exprs]
    assert all(math.isclose(float(r["result"]), float(g), rel_tol=0, abs_tol=1e-7)
               for r, g in zip(receipts, sample["gt"]))
    calls = "\n".join(call_text("calculate_math", {"expression": e}) for e in exprs)
    messages.append({"role": "assistant", "content": calls})
    messages.extend({"role": "tool", "content": json.dumps(r, ensure_ascii=False)} for r in receipts)
    return messages, receipts, calls


def score(sample, turns, unfinished):
    # The supplied checkpoints use the native tool-aware reward for rollouts with a tool call.
    return agent.calculate_rewards(
        [""], [turns[-1]], [sample["gt"]], [sample["tools"]], 1, device="cpu",
        turn_outputs_batch=[turns], unfinished_batch=[unfinished],
    ).item()


@torch.inference_mode()
def generate(args):
    torch.set_num_threads(2)
    weight = args.directory / (args.checkpoint + ".pth")
    with weight.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS[args.checkpoint]
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8)).eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True, mmap=True), strict=True)
    tok = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
    source = AgentRLDataset(str(obtain(args.directory, "agent_rl_math.jsonl")), tok)
    engine = TorchRolloutEngine(model, tok, device="cpu")
    cases = {}
    lengths = defaultdict(list)
    for lang, position, index, exprs in selected(source):
        row = source[index]
        messages, receipts, calls = truth_trace(row, exprs)
        prompt = tok.apply_chat_template(messages, tools=row["tools"], add_generation_prompt=True,
                                         open_thinking=False, tokenize=True)
        lengths[len(prompt)].append((index, prompt, calls))
        item = dict(index=index, language=lang, question=row["messages"][-1]["content"],
                    expressions=exprs, gt=row["gt"], receipts=receipts)
        if position < 3:
            torch.manual_seed(42000 + index)
            random.seed(42000 + index)
            free_messages = copy.deepcopy(row["messages"])
            _, _, _, ids, _, _, turns, unfinished = agent.rollout_single(
                engine, tok, free_messages, row["tools"], max_turns=3,
                max_new_tokens=160, thinking_ratio=0, device="cpu",
            )
            item["free"] = dict(turns=turns, unfinished=unfinished, last_token_eos=ids[-1] == tok.eos_token_id,
                                tool_results=[m["content"] for m in free_messages if m["role"] == "tool"],
                                native_reward_without_rm=score(row, turns, unfinished))
        cases[index] = item
    for length, group in sorted(lengths.items()):
        for start in range(0, len(group), 4):
            batch = group[start:start+4]
            x = torch.tensor([x for _, x, _ in batch])
            output = model.generate(input_ids=x, max_new_tokens=160, do_sample=False,
                                    eos_token_id=tok.eos_token_id, logits_to_keep=1)
            for (index, _, calls), ids in zip(batch, output[:, length:].tolist()):
                ended = tok.eos_token_id in ids
                if ended:
                    ids = ids[:ids.index(tok.eos_token_id)]
                text = tok.decode(ids, skip_special_tokens=False)
                row = source[index]
                cases[index]["after_true_receipts"] = dict(text=text, ended=ended, tokens=len(ids),
                    gt_hits=sorted(agent.validate_gt_in_text(text, row["gt"])),
                    native_reward=score(row, [calls, text], False))
    report = dict(weight=args.checkpoint, sha256=WEIGHTS[args.checkpoint],
                  selection="public-native-math-v1", generation_limit=160, cases=list(cases.values()))
    assert len(cases) == 48 and sum("free" in c for c in cases.values()) == 12
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(args.checkpoint, len(cases), sum(c["after_true_receipts"]["ended"] for c in cases.values()),
          sum(len(c["after_true_receipts"]["gt_hits"]) == len(c["gt"]) for c in cases.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=WEIGHTS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args())
