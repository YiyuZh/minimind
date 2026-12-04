"""Compare HTTP responses, actual forward calls, generated IDs and SDK retry counts."""

import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
before = json.loads((root / "upstream.json").read_text(encoding="utf8"))
after = json.loads((root / "candidate.json").read_text(encoding="utf8"))
n = after["short_prompt_tokens"]
before, after = before["runs"], after["runs"]
assert before.keys() == after.keys()
totals = {
    "pairs": len(before),
    "prompt_documents": {},
    "sdk": {},
    "unchanged": [],
    "boundary": {},
}

for mode in ("plain", "stream"):
    docs = ["Chinese-readme", "English-readme"]
    if "released-README-plain" in before:
        docs.append("released-README")
    for name in docs:
        orig, fixed = (test[name + "-" + mode] for test in (before, after))
        size = orig["calls"][0]["size"]
        assert size > 32768
        assert orig["http"] == (500 if mode == "plain" else 200)
        error = orig["error"] if mode == "plain" else orig["errors"][0]
        assert str(size) in error and "32768" in error
        if mode == "stream":
            assert orig["finishes"] == ["stop"]
        assert fixed["http"] == 400 and fixed["type"] == "application/json"
        assert fixed["error"]["code"] == "context_length_exceeded"
        assert (
            fixed["error"]["param"] == "messages"
            and str(size) in fixed["error"]["message"]
        )
        assert fixed["counts"] == {"requests": 1, "generations": 0, "forwards": 0}
        totals["prompt_documents"][name] = size
    for key in (
        "fits",
        "excess-cap-early-eos",
        "eos-on-last-position",
        "complete-tool",
        "HF-Qwen3",
        "released-SFT",
        "released-tools",
    ):
        k = key + "-" + mode
        if k not in before:
            continue
        old, new = before[k], after[k]
        assert old["http"] == new["http"] == 200
        assert old["calls"][0]["input_sha256"] == new["calls"][0]["input_sha256"]
        assert old["calls"][0]["generated"] == new["calls"][0]["generated"]
        for metric in ("finishes", "content", "tools"):
            assert old[metric] == new[metric], (k, metric, old[metric], new[metric])
        totals["unchanged"].append(k)
    tool = after["complete-tool-" + mode]
    assert tool["finishes"] == ["tool_calls"] and len(tool["tools"]) == 1
    assert tool["tools"][0]["name"] == "lookup" and json.loads(
        tool["tools"][0]["arguments"]
    ) == {"year": 1997}
    assert after["eos-on-last-position-" + mode]["finishes"] == ["stop"]
    for k, count in (
        ("last-input-position", 1),
        ("overflow-while-decoding", 2),
        ("default-near-end", 2),
        ("cut-tool", None),
    ):
        old, new = before[k + "-" + mode], after[k + "-" + mode]
        if k != "last-input-position":
            if mode == "plain":
                assert old["http"] == 500
            else:
                assert old["errors"]
        assert (
            new["http"] == 200
            and new["finishes"] == ["length"]
            and not new.get("errors")
        )
        call = new["calls"][0]
        count = call["max_new"] if count is None else count
        assert (
            count == len(call["generated"]) == new["counts"]["forwards"] and count >= 1
        )
        if k == "cut-tool":
            assert count == 13 and new["tools"] == []
        totals["boundary"][k] = count
    for k in ("input-one-too-long", "tokenizer-input-limit"):
        orig, fixed = before[k + "-" + mode], after[k + "-" + mode]
        assert fixed["http"] == 400 and fixed["counts"]["generations"] == 0
        assert (
            str(n) in fixed["error"]["message"]
            and str(n - 1) in fixed["error"]["message"]
        )
        if k == "tokenizer-input-limit":
            assert orig["http"] == 200 and orig["calls"][0]["size"] == n - 1
    orig, fixed = before["sdk-overlong-" + mode], after["sdk-overlong-" + mode]
    assert orig["prompt_tokens"] == fixed["prompt_tokens"] == totals["prompt_documents"]["Chinese-readme"]
    assert (
        fixed["exception"] == "BadRequestError"
        and fixed["code"] == "context_length_exceeded"
    )
    assert fixed["counts"] == {"requests": 1, "generations": 0, "forwards": 0}
    if mode == "plain":
        assert orig["exception"] == "InternalServerError" and orig["counts"] == {
            "requests": 3,
            "generations": 3,
            "forwards": 3,
        }
    totals["sdk"][mode] = {"original": orig, "fixed": fixed}

(root / "summary.json").write_text(
    json.dumps(totals, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
)
print(
    "Native HTTP requests, SDK retry behavior, EOS and tool-call boundaries verified:",
    totals["pairs"],
    "paired cases.",
)
print("README lengths:", totals["prompt_documents"], "tokens.")
print(
    "Non-stream SDK generations:",
    totals["sdk"]["plain"]["original"]["counts"]["generations"],
    "to",
    totals["sdk"]["plain"]["fixed"]["counts"]["generations"],
)
