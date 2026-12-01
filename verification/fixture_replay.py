"""Check three demo tool entry points against explicitly scoped single-task Agent RL rows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


CITIES = ("北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "西安", "重庆",
          "Tokyo", "New York", "London", "Paris", "Sydney")
CURRENCIES = {"美元": "USD", "人民币": "CNY", "日元": "JPY", "英镑": "GBP", "欧元": "EUR", "澳元": "AUD"}
CURRENCY = re.compile("|".join(CURRENCIES) + r"|\b(?:USD|CNY|JPY|GBP|EUR|AUD)\b", re.I)
NAMES = {"weather": "get_current_weather", "exchange": "get_exchange_rate", "translation": "translate_text"}


def selection(question, targets, offered):
    if len(targets) == 2 and NAMES["weather"] in offered and re.search(r"天气|\bweather\b", question, re.I):
        temperatures = [t for t in targets if re.fullmatch(r"[-+]?\d+(?:\.\d+)?°C", t)]
        places = [city for city in CITIES if city.casefold() in question.casefold()]
        if len(temperatures) == len(places) == 1:
            other = [t for t in targets if t != temperatures[0]]
            if len(other) == 1:
                return "weather", {"location": places[0]}, [temperatures[0], other[0]]
    if len(targets) != 1:
        return None
    if NAMES["exchange"] in offered and re.search(r"汇率|\brate\b", question, re.I) and re.fullmatch(r"\d+(?:\.\d+)?", targets[0]):
        codes = [CURRENCIES.get(s, s.upper()) for s in CURRENCY.findall(question)]
        if len(codes) == 2:
            return "exchange", {"from_currency": codes[0], "to_currency": codes[1]}, targets
    if NAMES["translation"] in offered and re.search(r"翻译|\btranslate\b", question, re.I):
        quote = re.search(r"'([^']+)'", question)
        if quote:
            language = re.search(r"english|chinese|japanese|french", question[quote.end():], re.I)
            if language:
                return "translation", {"text": quote[1], "target_language": language[0].lower()}, targets
    return None


def extract(data):
    groups = {}
    with data.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line)
            if not row["gt"]:
                continue
            messages = row["conversations"][:-1]
            question = messages[-1]["content"]
            tools = next((m["tools"] for m in messages if m.get("tools")), [])
            if isinstance(tools, str):
                tools = json.loads(tools)
            picked = selection(question, row["gt"], {t["function"]["name"] for t in tools})
            if picked:
                kind, args, targets = picked
                key = (kind, tuple(args.items()), tuple(targets))
                entry = groups.setdefault(key, {"tool": kind, "args": args, "expected": targets,
                                                "first_line": n, "question": question, "rows": 0})
                entry["rows"] += 1
    return list(groups.values())


def normalized(kind, surface, result):
    if "error" in result:
        return []
    if kind == "weather":
        if surface != "web":
            return [result["temperature"], result["condition"]]
        match = re.fullmatch(r"[^:]+:\s*([^,，]+)[,，]\s*(.+)", result["result"])
        return [match[2].strip(), match[1].strip()] if match else []
    if kind == "exchange":
        if surface != "web":
            return [str(result["rate"])]
        match = re.fullmatch(r"1 \S+\s*=\s*(\d+(?:\.\d+)?)\s+\S+", result["result"])
        return [match[1]] if match else []
    text = result.get("translated_text", result.get("translated", result.get("result", "")))
    return [text.removeprefix("[翻译结果]:").strip()]


def replay(tree, queries):
    sys.path.insert(0, str(tree.resolve()))
    from trainer import train_agent
    from scripts import eval_toolcall, web_demo

    dispatchers = {"trainer": train_agent.execute_tool, "cli": eval_toolcall.execute_tool, "web": web_demo.execute_tool}
    report = {"counts": {}, "entries": [], "out_of_fixture": []}
    unknown = [("weather", {"location": "Reykjavik"}),
               ("exchange", {"from_currency": "CHF", "to_currency": "JPY"}),
               ("translation", {"text": "Good night", "target_language": "chinese"})]
    for case in queries + [{"tool": k, "args": a} for k, a in unknown]:
        kind, args = case["tool"], case["args"]
        entry = {**case, "outputs": {}}
        for surface, run in dispatchers.items():
            given = dict(args)
            if surface == "web" and kind == "weather":
                given["city"] = given.pop("location")
            if surface == "web" and kind == "translation":
                given["target_lang"] = given.pop("target_language")
            result = run(NAMES[kind], given)
            entry["outputs"][surface] = result
            if "rows" in case:
                stats = report["counts"].setdefault(kind, {}).setdefault(surface, Counter(rows=0, matched=0))
                stats["rows"] += case["rows"]
                actual = normalized(kind, surface, result)
                stats["matched"] += case["rows"] * ([v.casefold() for v in actual] == [v.casefold() for v in case["expected"]])
        report["entries" if "rows" in case else "out_of_fixture"].append(entry)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["extract", "replay"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tree", type=Path)
    args = parser.parse_args()
    report = extract(args.source) if args.mode == "extract" else replay(args.tree, json.loads(args.source.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(len(report) if args.mode == "extract" else json.dumps(report["counts"]))
