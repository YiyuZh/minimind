"""Replay independently varied tool fields and out-of-order tool results on released MiniMind weights."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
from collections import defaultdict

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

WEIGHTS = {
    "student": ("full_sft_768.pth", "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"),
    "teacher": ("full_sft_768_moe.pth", "a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1"),
}
SOURCE = "https://huggingface.co/jingyaogong/minimind-3-pytorch/resolve/edba70ec15e06bc4280fbb96ac3383d73a7eab91"
TOKENS = 72
DOMAINS = {
    "weather": dict(name="get_current_weather", arg="location", args=("北京", "上海"),
                    en=("Beijing", "Shanghai"), zh=("北京", "上海"), field="temperature", values=(17, 29),
                    description="Get weather for a city.", measure=("temperature in degrees Celsius", "气温")),
    "inventory": dict(name="get_inventory", arg="warehouse", args=("West", "East"),
                      en=("West", "East"), zh=("West", "East"), field="available", values=(23, 41),
                      description="Look up stock in a warehouse.", measure=("available stock", "可用件数")),
    "exchange": dict(name="get_exchange_rate", arg="from_currency", args=("EUR", "USD"),
                     en=("EUR", "USD"), zh=("EUR", "USD"), field="rate", values=(1.42, 1.57),
                     description="Look up the exchange rate to CAD.", measure=("exchange rate to CAD", "兑加元的汇率")),
}
FIELD_DOMAINS = {
    "weather": ("temperature", "humidity", (17, 29), (54, 68), ("temperature in degrees Celsius", "气温"), ("humidity as a percentage", "相对湿度")),
    "length": ("characters", "words", (12, 16), (2, 3), ("number of characters", "字符数"), ("number of words", "英文单词数")),
    "inventory": ("available", "reserved", (23, 41), (5, 9), ("available stock", "可用件数"), ("reserved stock", "已预留件数")),
}
TEXTS = {(12, 2): "small apples", (12, 3): "my red apple",
         (16, 2): "excellent apples", (16, 3): "my purple apples"}
NUM = re.compile(r"(?<![0-9.])[-+]?[0-9]+(?:\.[0-9]+)?")


def schema(name, arg, description):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}


def call(name, arg, value, ident):
    return {"id": ident, "type": "function", "function": {
        "name": name, "arguments": json.dumps({arg: value}, ensure_ascii=False)}}


def response(ident, data):
    return {"role": "tool", "tool_call_id": ident, "content": json.dumps(data, ensure_ascii=False)}


def history(question, calls, replies):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": "", "tool_calls": calls}, *replies]


def parallel_examples():
    for domain, spec in DOMAINS.items():
        tool = schema(spec["name"], spec["arg"], spec["description"])
        ids = ["ref_e3", "ref_a8"]
        calls = [call(spec["name"], spec["arg"], arg, ident) for arg, ident in zip(spec["args"], ids)]
        for target, language in itertools.product((0, 1), ("zh", "en")):
            locations = spec[language]
            if language == "zh":
                q = f"请查询 {locations[0]} 和 {locations[1]} 的{spec['measure'][1]}。最后只报 {locations[target]} 的数值。"
            else:
                q = f"Look up the {spec['measure'][0]} for both {locations[0]} and {locations[1]}. Report only the number for {locations[target]}."
            key = f"{domain}/{language}/{target}"
            for assignment, delivery in itertools.product((0, 1), (0, 1)):
                vals = spec["values"][::-1] if assignment else spec["values"]
                replies = [response(ident, {spec["field"]: v}) for ident, v in zip(ids, vals)]
                sent = list(reversed(replies)) if delivery else list(replies)
                # The oracle uses the ID relationship in the request, independent of arrival order.
                index = {reply["tool_call_id"]: reply for reply in sent}
                reference = [index[op["id"]] for op in calls]
                yield dict(group=key, assignment=assignment, delivery=delivery, wanted=vals[target],
                           tools=[tool], request=history(q, calls, sent), reference=history(q, calls, reference))


def field_examples():
    for domain, (f1, f2, v1, v2, name1, name2) in FIELD_DOMAINS.items():
        spec = DOMAINS.get(domain, dict(name="text_length", arg="text", description="Count characters and whitespace-separated words in text."))
        tool = schema(spec["name"], spec["arg"], spec["description"])
        for target, lang in itertools.product((0, 1), ("zh", "en")):
            measure = (name1, name2)[target]
            if lang == "zh":
                object_name = {"weather": "北京", "length": "所给短语", "inventory": "West 仓库"}[domain]
                q = f"请查{object_name}的{measure[1]}。只报工具返回的这个数值。"
            else:
                object_name = {"weather": "Beijing", "length": "the supplied phrase", "inventory": "the West warehouse"}[domain]
                q = f"What is the {measure[0]} for {object_name}? Report only that number from the tool."
            for a, b, rev in itertools.product(v1, v2, (0, 1)):
                if domain == "length":
                    obj_arg = TEXTS[a, b]
                    assert (len(obj_arg), len(obj_arg.split())) == (a, b)
                    # For this deterministic tool the quoted phrase, call and receipt all agree.
                    question = q + (" 原文为“" + obj_arg + "”。" if lang == "zh" else " The phrase is \"" + obj_arg + "\".")
                else:
                    obj_arg = "北京" if domain == "weather" else "West"
                    question = q
                items = [(f1, a), (f2, b)]
                data = dict(reversed(items)) if rev else dict(items)
                refs = [call(spec["name"], spec["arg"], obj_arg, "ref_e3")]
                yield dict(group=f"{domain}/{lang}/{(f1,f2)[target]}", a=a, b=b, reverse=rev,
                           wanted=(a,b)[target], tools=[tool], request=history(question, refs, [response("ref_e3",data)]))


def numbers_ok(out, expected):
    return out["ended"] and "<tool_call>" not in out["text"] and {float(v) for v in NUM.findall(out["text"])} == {float(expected)}


@torch.inference_mode()
def evaluate(role, checkpoint):
    with checkpoint.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == WEIGHTS[role][1]
    tok = AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True)
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=role=="teacher"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    groups = list(parallel_examples())
    fields = list(field_examples())
    histories = {}
    distinct = {}
    def render_tools(messages, tools):
        ids = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True, open_thinking=False)
        sha = hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
        distinct[sha] = ids
        return sha
    for row in groups + fields:
        row["input_sha"] = render_tools(row["request"], row["tools"])
        if "reference" in row:
            row["reference_sha"] = render_tools(row["reference"], row["tools"])
    buckets = defaultdict(list)
    for key, ids in distinct.items():
        buckets[len(ids)].append((key,ids))
    for length, bucket in sorted(buckets.items()):
        for start in range(0,len(bucket),4):
            chunk = bucket[start:start+4]
            inp = torch.tensor([ids for _,ids in chunk])
            out = model.generate(input_ids=inp,max_new_tokens=TOKENS,do_sample=False,
                                 eos_token_id=tok.eos_token_id,logits_to_keep=1,repetition_penalty=1)
            for (key,_), ids in zip(chunk,out[:,length:].tolist()):
                ended = tok.eos_token_id in ids
                body = ids[:ids.index(tok.eos_token_id)] if ended else ids
                histories[key] = dict(text=tok.decode(body,skip_special_tokens=False),ended=ended)
    for row in groups+fields:
        row["output"] = histories[row["input_sha"]]
        row["correct"] = numbers_ok(row["output"],row["wanted"])
        if "reference" in row:
            row["reference_output"] = histories[row["reference_sha"]]
            row["reference_correct"] = numbers_ok(row["reference_output"],row["wanted"])
    matrix = {}
    for group in sorted({row["group"] for row in groups}):
        rows = {(r["assignment"],r["delivery"]):r for r in groups if r["group"]==group}
        assert rows[0,0]["input_sha"]==rows[1,1]["input_sha"] and rows[0,1]["input_sha"]==rows[1,0]["input_sha"]
        for assignment in (0,1):
            assert rows[assignment,0]["reference_sha"]==rows[assignment,1]["reference_sha"]
        assert rows[0,0]["reference_sha"]!=rows[1,0]["reference_sha"]
        matrix[group]=dict(raw=sum(r["correct"] for r in rows.values()),
                           reference=sum(r["reference_correct"] for r in rows.values()),n=4)
    fg = {g:[sum(r["correct"] for r in fields if r["group"]==g),8] for g in sorted({r["group"] for r in fields})}
    print(role,"parallel raw/ordered",sum(v["raw"] for v in matrix.values()),sum(v["reference"] for v in matrix.values()),"of",len(groups))
    print(role,"single fields",fg)
    return dict(role=role,weight=WEIGHTS[role][1],torch=str(torch.__version__),threads=torch.get_num_threads(),
                budget=TOKENS,unique_prompts=len(distinct),parallel_scores=matrix,field_scores=fg,parallel=groups,fields=fields)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=WEIGHTS)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","2")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    obj=evaluate(args.role,args.checkpoint)
    args.output.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
