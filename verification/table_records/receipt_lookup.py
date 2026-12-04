"""Test whether returning the executed expression helps read two calculator results in either order."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re

from policy_answers import ROOT, WEIGHTS, AgentRLDataset, AutoTokenizer, MiniMindConfig, MiniMindForCausalLM
from policy_answers import TorchRolloutEngine, agent, call_text, expressions, obtain, score, selected, torch, truth_trace
from summarize import just_target


def new_pairs(ds, excluded):
    groups = defaultdict(list)
    for i, sample in enumerate(ds):
        if i in excluded or len(sample["gt"]) != 2:
            continue
        q = sample["messages"][-1]["content"]
        exprs = expressions(agent, q)
        if len(exprs) != 2:
            continue
        got = [n for _, n in exprs]
        if len(set(got)) != 2 or not all(v.is_integer() and v == float(g) for v, g in zip(got, sample["gt"])):
            continue
        digits = set(int(n) for e, _ in exprs for n in re.findall(r"\d+", e))
        if any(abs(v) in digits for v in got):
            continue
        if "calculate_math" not in {t["function"]["name"] for t in sample["tools"]}:
            continue
        lang = "zh" if re.search(r"[\u4e00-\u9fff]", q) else "en"
        digest = hashlib.sha256(f"minimind-receipt-lookup-v1/{i}".encode()).hexdigest()
        groups[lang].append((digest, i, [e for e, _ in exprs]))
    for lang in ("zh", "en"):
        rows = sorted(groups[lang])[:24]
        assert len(rows) == 24
        for _, index, exprs in rows:
            yield lang, index, exprs


def context(sample, exprs, wrap):
    messages, receipts, _ = truth_trace(sample, exprs)
    if wrap:
        for e, r, m in zip(exprs, receipts, messages[-len(exprs):]):
            m["content"] = json.dumps({"expression": e, **r}, ensure_ascii=False)
    return messages


def collect(args):
    tok = AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True)
    torch.set_num_threads(2)
    weight = args.directory / (args.checkpoint + ".pth")
    with weight.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS[args.checkpoint]
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8)).eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True, mmap=True))
    ds = AgentRLDataset(str(obtain(args.directory, "agent_rl_math.jsonl")), tok)
    policy_rows = list(selected(ds))
    groups = defaultdict(list)
    info = {}

    def schedule(key, messages, tools, limit):
        ids = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True, open_thinking=False)
        groups[len(ids), limit].append((key, ids))

    natural = {}
    for lang, pos, index, exprs in policy_rows:
        sample = ds[index]
        base = context(sample, exprs, False)
        tagged = context(sample, exprs, True)
        assert base[:-len(exprs)] == tagged[:-len(exprs)]
        schedule(("natural", index), tagged, sample["tools"], 160)
        natural[index] = dict(index=index, expressions=exprs, gt=sample["gt"])
        if pos < 3:
            old = agent.MOCK_RESULTS["calculate_math"]
            def tagged_calc(a):
                return {"expression": a["expression"], **old(a)}
            agent.MOCK_RESULTS["calculate_math"] = tagged_calc
            try:
                torch.manual_seed(42000 + index)
                random.seed(42000 + index)
                conversation = copy.deepcopy(sample["messages"])
                engine = TorchRolloutEngine(model, tok, device="cpu")
                _, _, _, ids, _, _, turns, unfinished = agent.rollout_single(
                    engine, tok, conversation, sample["tools"], max_turns=3, max_new_tokens=160,
                    thinking_ratio=0, device="cpu")
                natural[index]["free"] = dict(turns=turns, unfinished=unfinished, last_token_eos=ids[-1]==tok.eos_token_id,
                    receipts=[m["content"] for m in conversation if m["role"]=="tool"],
                    reward=score(sample, turns, unfinished))
            finally:
                agent.MOCK_RESULTS["calculate_math"] = old
    for lang, i, exprs in new_pairs(ds, set(natural)):
        sample = ds[i]
        q = sample["messages"][-1]["content"]
        names = {t["function"]["name"] for t in sample["tools"]}
        receipts = [agent.execute_tool("calculate_math", {"expression":e}, names) for e in exprs]
        values = [int(float(r["result"])) for r in receipts]
        assert list(map(float, sample["gt"])) == values and values[0] != values[1]
        info[i] = dict(index=i, language=lang, question=q, expressions=exprs, receipts=receipts, answers={})
        for rev in (False, True):
            order = [1, 0] if rev else [0, 1]
            calls = "\n".join(call_text("calculate_math", {"expression":exprs[t]}) for t in order)
            for swapped in (False, True):
                returned = receipts[::-1] if swapped else receipts
                for wrap in (False, True):
                    msg = copy.deepcopy(sample["messages"])
                    msg.append({"role":"assistant","content":calls})
                    for j in order:
                        data = {"expression":exprs[j], **returned[j]} if wrap else returned[j]
                        msg.append({"role":"tool","content":json.dumps(data,ensure_ascii=False)})
                    ack = "两项计算的回执都已收到。" if lang == "zh" else "I have received both calculator results."
                    msg.append({"role":"assistant","content":ack})
                    for target in (0, 1):
                        ask = (f"计算器给 {exprs[target]} 返回的数值是多少？只回复回执中的数值。" if lang=="zh"
                               else f"What value did the calculator return for {exprs[target]}? Reply with just the value in the tool result.")
                        tag = f"{'tagged' if wrap else 'plain'}-{'reversed' if rev else 'original'}-{'swapped' if swapped else 'genuine'}-{target}"
                        schedule(("lookup",i,tag),msg+[{"role":"user","content":ask}],sample["tools"],48)
                        info[i]["answers"][tag] = {"wanted":values[1-target if swapped else target]}
    for (length, limit), group in sorted(groups.items()):
        for off in range(0,len(group),6):
            pack=group[off:off+6]
            x=torch.tensor([ids for _,ids in pack])
            output=model.generate(input_ids=x,max_new_tokens=limit,do_sample=False,
                                  eos_token_id=tok.eos_token_id,logits_to_keep=1)
            for (key,_),ids in zip(pack,output[:,length:].tolist()):
                ended=tok.eos_token_id in ids
                if ended:ids=ids[:ids.index(tok.eos_token_id)]
                text=tok.decode(ids,skip_special_tokens=False)
                if key[0]=="natural":
                    row=natural[key[1]]
                    row.update(text=text,ended=ended,gt_hits=sorted(agent.validate_gt_in_text(text,row["gt"])))
                else:
                    row=info[key[1]]["answers"][key[2]]
                    row.update(text=text,ended=ended)
                    row["target_only"] = just_target(row)
                    s=text.strip().replace(",","")
                    row["strict"] = ended and bool(re.fullmatch(r"[-+]?\d+(?:\.0+)?",s)) and float(s)==row["wanted"]
    counts=Counter()
    for row in info.values():
        answers=row["answers"]
        assert len(answers)==16
        for label in ("plain","tagged"):
            for v in ("genuine","swapped","all"):
                subset=[a for k,a in answers.items() if k.startswith(label+"-") and (v=="all" or ("-"+v+"-") in k)]
                assert len(subset)==(8 if v=="all" else 4)
                for metric in ("strict","target_only"):
                    counts[f"{label}-{v}-both-targets-both-orders-{metric}"]+=all(a[metric] for a in subset)
                    counts[f"{label}-{v}-singles-{metric}"]+=sum(a[metric] for a in subset)
    print(args.checkpoint,dict(counts),flush=True)
    args.output.write_text(json.dumps(dict(weight=args.checkpoint,sha256=WEIGHTS[args.checkpoint],
        natural=list(natural.values()),lookup=list(info.values()),counts=dict(counts)),ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",choices=WEIGHTS)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    with torch.inference_mode():
        collect(p.parse_args())
