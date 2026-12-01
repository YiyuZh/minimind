"""Public, deterministic entry-point checks. PYTHONPATH selects the source checkout."""
import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import re
from pathlib import Path
import tempfile
from urllib.request import urlopen

DATA_SHA = "cb96bcc8096aecc5eccaab858f75d5ace1dc22da2302c2230457e29744a761ab"
DATA_URLS = [
    "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/913a714cf00e7a36f6e71a807dadce034eafdf84/agent_rl.jsonl?download=true",
    "https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/agent_rl.jsonl?download=true",
]
PAIR = re.compile(r"(?<![\d.])([-+]?\d+(?:\.\d+)?)\s*(celsius|fahrenheit)\s*"
                  r"(?:in|to|换算成|转换为|转换成|换算为|等于多少|转成|转为|是多少)\s*(celsius|fahrenheit)", re.I)


def dataset_path(cache):
    path = cache / "agent_rl.jsonl"
    if not path.exists():
        errors = []
        for url in DATA_URLS:
            try:
                with urlopen(url, timeout=45) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != DATA_SHA:
                    raise ValueError("downloaded dataset hash mismatch")
                path.write_bytes(data)
                break
            except (OSError, ValueError) as error:
                errors.append(str(error))
        else:
            raise RuntimeError(errors)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("dataset cache hash mismatch")
    return path


def target_annotations(cache):
    from collections import Counter
    from dataset.check_agent_targets import check_targets
    from dataset.lm_dataset import AgentRLDataset
    from trainer import train_agent as agent
    from transformers import AutoTokenizer

    path = dataset_path(cache)
    with path.open(encoding="utf-8") as stream:
        report = check_targets(stream, examples=1)
    row_number = report["examples"][0]["variants"][0]["first_line"]
    with path.open(encoding="utf-8") as stream:
        anchor = json.loads(next(line for n, line in enumerate(stream, 1) if n == row_number))
    sample = cache / "same-input-clock.jsonl"
    with path.open(encoding="utf-8") as stream, sample.open("w", encoding="utf-8") as out:
        for line in stream:
            if json.loads(line)["conversations"][:-1] == anchor["conversations"][:-1]:
                out.write(line)
    tok = AutoTokenizer.from_pretrained("model", local_files_only=True)
    rows = list(AgentRLDataset(sample, tok))
    report["different_token_sequences"] = {
        str(mode): len({tuple(tok.apply_chat_template(row["messages"], tools=row["tools"], tokenize=True,
                                                      add_generation_prompt=True, open_thinking=mode)) for row in rows})
        for mode in (False, True)}
    receipt = agent.execute_tool("get_current_time", {}, {"get_current_time"})
    call = '<tool_call>{"name":"get_current_time","arguments":{}}</tool_call>'
    turns = [call, receipt["datetime"]]
    scores = agent.calculate_rewards(["现在几点了？"] * len(rows), [turns[-1]] * len(rows), [r["gt"] for r in rows],
                                     [r["tools"] for r in rows], 1, device="cpu", turn_outputs_batch=[turns] * len(rows))
    report["upstream_rewards_for_default_reply"] = Counter(scores.tolist())
    return report


def conversions(cache):
    from scripts import eval_toolcall
    from trainer import train_agent
    from decimal import Decimal, InvalidOperation

    stats = dict(rows=0, labeled=0, train_matches=0, cli_matches=0)
    with dataset_path(cache).open(encoding="utf-8") as data:
        for line in data:
            row = json.loads(line)
            stats["rows"] += 1
            user = next((msg["content"] for msg in reversed(row["conversations"]) if msg["role"] == "user"), "")
            matches = [(Decimal(value), a.lower(), b.lower()) for value, a, b in PAIR.findall(user)
                       if a.lower() != b.lower()]
            if len(matches) != 1 or not row["gt"]:
                continue
            value, a, b = matches[0]
            expected = value * 9 / 5 + 32 if a == "celsius" else (value - 32) * 5 / 9
            targets = []
            for key in row["gt"]:
                try:
                    targets.append(Decimal(str(key)))
                except InvalidOperation:
                    pass
            if not any(abs(n - expected) <= Decimal("0.00005") for n in targets):
                continue
            tools = next((msg["tools"] for msg in row["conversations"] if msg.get("tools")), [])
            if isinstance(tools, str):
                tools = json.loads(tools)
            if "unit_converter" not in {tool["function"]["name"] for tool in tools}:
                continue
            stats["labeled"] += 1
            args = dict(value=float(value), from_unit=a, to_unit=b)
            train = train_agent.execute_tool("unit_converter", args)["result"]
            cli = eval_toolcall.execute_tool("unit_converter", args)["result"]
            stats["train_matches"] += abs(Decimal(str(train)) - expected) <= Decimal("0.00005")
            stats["cli_matches"] += abs(Decimal(str(cli)) - expected) <= Decimal("0.005")
    return stats


def scoped_fixtures(cache):
    from fixture_replay import extract, replay

    queries = extract(dataset_path(cache))
    results = replay(Path.cwd(), queries)
    unknowns = {entry["tool"]: {surface: "error" in output for surface, output in entry["outputs"].items()}
                for entry in results["out_of_fixture"]}
    return {"distinct": len(queries), "counts": results["counts"], "unknown_errors": unknowns}


def numeric_answers(cache):
    from collections import Counter
    from datetime import datetime, timedelta
    from trainer.train_agent import calculate_rewards, execute_tool, validate_gt_in_text

    rows = matched = optional_time_rows = 0
    temperature_targets = Counter()
    clock_targets = Counter()
    mixed_clock_rows = other_numeric_matches = 0
    with dataset_path(cache).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            targets = row["gt"]
            tools = next((m["tools"] for m in row["conversations"] if m.get("tools")), [])
            if isinstance(tools, str):
                tools = json.loads(tools)
            optional_time_rows += any(t["function"]["name"] == "get_current_time" and
                                      not t["function"]["parameters"].get("required") for t in tools)
            temperature_targets.update(t for t in targets if re.fullmatch(r"[-+]?\d+(?:\.\d+)?°C", t))
            clocks = [t for t in targets if re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", t)]
            clock_targets.update(clocks)
            other_numbers = {t for t in targets if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", t)}
            if clocks and other_numbers:
                mixed_clock_rows += 1
                other_numeric_matches += bool(validate_gt_in_text(" ".join(clocks), targets) & other_numbers)
            if len(set(targets)) < 2 or not all(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", t) for t in targets):
                continue
            rows += 1
            matched += validate_gt_in_text(",".join(targets), targets) == set(targets)
    scores = calculate_rewards(["2+2?"] * 2, ["答案是 12。", "答案是 4。"], [["4"], ["4"]], [[], []], 1, device="cpu")
    probes = {
        "exact": lambda number: f"{number}°C",
        "hundred_higher": lambda number: f"{int(number) + 100}°C",
        "opposite_sign": lambda number: f"-{number}°C",
        "equivalent_spelling": lambda number: f"{number}.0 摄氏度",
        "wrong_scale": lambda number: f"{number}°F",
    }
    temperatures = {name: sum(count for target, count in temperature_targets.items()
                              if validate_gt_in_text(format_answer(target[:-2]), [target]))
                    for name, format_answer in probes.items()}
    time_matches = Counter()
    for target, count in clock_targets.items():
        dt = datetime.fromisoformat(target)
        localized = f"{dt.year}年{dt.month}月{dt.day}日{dt.hour}时{dt.minute}分"
        variants = {"wire": target, "iso": dt.isoformat(), "chinese_full": f"{localized}{dt.second}秒",
                    "chinese_minute": localized, "no_date": dt.strftime("%H:%M:%S"),
                    "different_day": str(dt + timedelta(days=1)), "different_second": str(dt + timedelta(seconds=1)),
                    "fraction": target + ".1", "explicit_offset": target + "+09:00", "longer_year": "1" + target}
        for label, answer in variants.items():
            time_matches[label] += count * bool(validate_gt_in_text(answer, [target]))
    zones = ["Asia/Shanghai", "America/New_York", "Europe/London", "Asia/Tokyo", "Europe/Paris",
             "Australia/Sydney", "UTC", "Asia/Kathmandu", "America/Los_Angeles", "Unknown/City"]
    clock_receipts = {zone: execute_tool("get_current_time", {"timezone": zone}, {"get_current_time"}) for zone in zones}
    return {"rows": rows, "matched": matched, "direct_wrong_and_correct": scores.tolist(),
            "temperature": temperatures, "optional_time_rows": optional_time_rows,
            "clock_targets": {"labels": sum(clock_targets.values()), "matches": time_matches,
                              "mixed_rows": mixed_clock_rows, "extra_numeric_matches": other_numeric_matches},
            "clock_receipts": clock_receipts}


def sdk_calls():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from types import SimpleNamespace
    from openai import OpenAI
    from scripts import eval_toolcall

    results = {}
    for stream in (False, True):
        requests = []
        tool_calls = [
            {"id": "weather", "type": "function", "function": {"name": "get_current_weather", "arguments": '{"location":"Tokyo"}'}},
            {"id": "math", "type": "function", "function": {"name": "calculate_math", "arguments": '{"expression":"2+2"}'}},
        ]

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                initial = len(requests) == 1
                message = {"role": "assistant", "content": None, "tool_calls": tool_calls} if initial else {"role": "assistant", "content": "done"}
                choice = {"index": 0, "finish_reason": "tool_calls" if initial else "stop"}
                data = {"id": "example", "created": 1, "model": "minimind"}
                if body["stream"]:
                    if initial:
                        message["tool_calls"] = [dict(c, index=i) for i, c in enumerate(tool_calls)]
                    data.update(object="chat.completion.chunk", choices=[dict(choice, delta=message)])
                    payload = ("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode()
                    mime = "text/event-stream"
                else:
                    data.update(object="chat.completion", choices=[dict(choice, message=message)])
                    payload, mime = json.dumps(data).encode(), "application/json"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            args = SimpleNamespace(backend="api", stream=int(stream), api_model="minimind", top_p=1.0, temperature=0.0)
            try:
                with OpenAI(api_key="local-example", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0) as client, contextlib.redirect_stdout(io.StringIO()):
                    eval_toolcall.run_case("2+2", eval_toolcall.get_tools(["calculate_math"]), args, client=client)
            finally:
                server.shutdown()
                thread.join()
        assert len(requests) == 2
        observed = {m["tool_call_id"]: json.loads(m["content"]) for m in requests[-1]["messages"] if m["role"] == "tool"}
        assert observed["math"] == {"result": "4"}
        results["stream" if stream else "nonstream"] = observed
    return results


def issue_887():
    from dataset.lm_dataset import SFTDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from transformers import AutoTokenizer
    import torch

    torch.manual_seed(7)
    tokenizer = AutoTokenizer.from_pretrained(str(Path.cwd() / "model"))
    case = {"conversations": [
        {"role": "system", "content": "", "tools": json.dumps([{"type": "function", "function": {
            "name": "read_temperature", "description": "a long weather tool description " * 50,
            "parameters": {"type": "object", "properties": {}}}}])},
        {"role": "user", "content": "天气如何？"}, {"role": "assistant", "content": "西安今天大风。"}]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.jsonl"
        path.write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
        ds = SFTDataset(str(path), tokenizer, max_length=48)
        random.seed(7)  # Use the same existing empty-think preprocessing choice in all four checkouts.
        ids, labels = ds[0]
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=32, num_hidden_layers=1, vocab_size=len(tokenizer),
                num_attention_heads=2, num_key_value_heads=1, intermediate_size=64, max_position_embeddings=128))
    loss = model(ids[None], labels=labels[None]).loss
    loss.backward()
    return {"supervised_targets": int(labels[1:].ne(-100).sum()), "finite": math.isfinite(loss.item()),
            "loss": loss.item() if math.isfinite(loss.item()) else "NaN",
            "finite_gradients": all(p.grad.isfinite().all().item() for p in model.parameters() if p.grad is not None)}


def training_scores():
    import inspect
    from types import SimpleNamespace
    from unittest.mock import patch
    from trainer import train_agent as a
    from transformers import AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(str(Path.cwd() / "model"))
    tools = [t for t in a.TOOLS if t["function"]["name"] in {"calculate_math", "get_current_weather"}]
    def tool(name, **args):
        return "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"
    weather = tool("get_current_weather", location="西安")
    good, bad = tool("calculate_math", expression="2+2"), tool("calculate_math", expression="2+")
    scenarios = {"weather_once": ([weather, "西安16°C，大风。"], ["16°C", "大风"]),
                 "weather_twice": ([weather, weather, "西安16°C，大风。"], ["16°C", "大风"]),
                 "math_good": ([good, "答案是4。"], ["4"]), "math_bad": ([bad, "答案是4。"], ["4"]),
                 "math_recovered": ([bad, good, "答案是4。"], ["4"]),
                 "implicit_thought_tool": ([good, "done"], ["4"]),
                 "explicit_thought_tool": (["<think>例如：" + good, "done"], ["4"]),
                 "implicit_thought_answer": (["答案是 4。"], ["4"]),
                 "visible_after_thought": ([good + "</think>" + good, "</think>答案是 4。"], ["4"])}
    thinking_modes = {"implicit_thought_tool": 1, "explicit_thought_tool": 0,
                      "implicit_thought_answer": 1, "visible_after_thought": 1}
    result = {}
    for name, (texts, gt) in scenarios.items():
        scripted = iter(texts)
        def generate(**kwargs):
            text = next(scripted)
            ids = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]])
            return SimpleNamespace(completions=[text], completion_ids=ids, completion_mask=torch.ones_like(ids),
                                   per_token_logps=torch.zeros_like(ids, dtype=torch.float32))
        opts = {}
        if "tool_outcomes_batch" in inspect.signature(a.rollout_batch).parameters:
            opts["tool_outcomes_batch"] = []
        messages = [[{"role": "user", "content": "查天气" if name.startswith("weather") else "2+2?"}]]
        with patch.object(a, "execute_tool", wraps=a.execute_tool) as dispatch:
            batch = a.rollout_batch(SimpleNamespace(rollout=generate), tokenizer, messages, [tools], 1,
                                    thinking_ratio=thinking_modes.get(name, 0), device="cpu", **opts)
        value = a.calculate_rewards(["test"], batch[0], [gt], [tools], 1, device="cpu",
                                    turn_outputs_batch=batch[6], unfinished_batch=batch[7], **opts).item()
        result[name] = ({"executed": dispatch.call_count, "unfinished": batch[7][0], "reward": value}
                        if name in thinking_modes else value)
    cases = ({}, {"arguments": {}}, {"arguments": '{"timezone":"UTC"}'}, {"arguments": None},
             {"arguments": []}, {"arguments": "{"}, {"arguments": "null"}, {"arguments": "7"})
    result["optional_clock_success"] = []
    for fields in cases:
        text = "<tool_call>" + json.dumps({"name": "get_current_time", **fields}) + "</tool_call>"
        parsed = a.parse_tool_calls(text)[0]
        receipt = a.execute_tool(parsed["name"], parsed["arguments"], {"get_current_time"})
        result["optional_clock_success"].append("error" not in receipt)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["conversions", "sdk", "issue", "rewards", "numeric", "targets", "fixtures"])
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    routines = {"conversions": lambda: conversions(args.cache), "sdk": sdk_calls, "issue": issue_887,
                "rewards": training_scores, "numeric": lambda: numeric_answers(args.cache),
                "targets": lambda: target_annotations(args.cache), "fixtures": lambda: scoped_fixtures(args.cache)}
    print(json.dumps(routines[args.kind](), ensure_ascii=False, allow_nan=False))
