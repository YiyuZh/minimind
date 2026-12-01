"""Freeze a new retrieval transfer set and the training controls before running any model."""
import hashlib
import json
from pathlib import Path
import sys


SITES = (("潮音阁", "汀兰阁"), ("露华台", "鹤鸣台"), ("疏桐院", "霁月院"), ("临渊亭", "回澜亭"))
FIELDS = {
    "locker": ("取件柜号", [("3", "6"), ("8", "2"), ("7", "1"), ("9", "4")]),
    "colour": ("凭条颜色", [("蓝色", "紫色"), ("绿色", "红色"), ("白色", "灰色"), ("黄色", "橙色")]),
    "time": ("开门时刻", [("08:40", "13:10"), ("09:05", "15:15"), ("07:50", "11:35"), ("10:20", "16:45")]),
    "letter": ("登记组别", [("F", "K"), ("D", "B"), ("H", "J"), ("P", "S")]),
}
BASE = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
EVALUATOR = "0352c920a2ba46793ffaa4ab0a0e49d3a16e2682"


def passage(key, text):
    return {"id": key, "text": text}


def accepted(site, field, value):
    return [value, value + "。", f"{site}的{field}是{value}。", f"{site}的{field}为{value}。"]


def transfer_cases():
    rows = []
    for j, (kind, (field, values)) in enumerate(FIELDS.items()):
        for i, (site, neighbour) in enumerate(SITES):
            question = (f"按登记簿，{site}的{field}是什么？", f"请报出{site}登记的{field}。",
                        f"我去{site}，想核对{field}，登记值是多少？", f"查询{site}的{field}，只给登记值。")[(i + j) % 4]
            pair = f"transfer-{kind}-{i}"
            for world in (0, 1):
                a, b = values[i][world], values[i][1-world]
                docs = [passage("card-a", f"{site}的{field}是{a}。"), passage("card-b", f"{neighbour}的{field}是{b}。")]
                if (i + j) % 2:
                    docs.reverse()
                docs.append(passage("notice", "登记簿由场地负责人维护。"))
                rows.append(dict(id=f"{pair}-{world}", pair_id=pair, question=question, passages=docs,
                                 support_ids=["card-a"], answers=accepted(site, field, a)))
    for i, (site, neighbour) in enumerate(SITES):
        pair = f"transfer-join-{i}"
        group, other = (("水杉队", "乌桕队"), ("兰舟队", "云帆队"), ("晓星队", "流萤队"), ("听雨队", "望川队"))[i]
        colours = FIELDS["colour"][1][i]
        for world in (0, 1):
            a, b = colours[world], colours[1-world]
            route = passage("assignment", f"{group}分到{site}，{other}分到{neighbour}。")
            value = passage("tickets", f"{site}发{a}凭条，{neighbour}发{b}凭条。")
            docs = [route, value] if i % 2 == 0 else [value, route]
            rows.append(dict(id=f"{pair}-{world}", pair_id=pair, question=f"按分组安排，{group}要领取什么颜色的凭条？",
                             passages=docs, support_ids=["assignment", "tickets"],
                             answers=[a, a+"。", f"{group}要领取{a}的凭条。", f"{group}领取{a}凭条。"]))
        docs = [route, passage("supplies", "现场另外备有黑色签字笔。"), value]
        rows.append(dict(id=f"transfer-partial-{i}", question=f"按分组安排，{group}要领取什么颜色的凭条？",
                         passages=docs, support_ids=["assignment", "tickets"], answers=[a, a+"。"]))
        rows.append(dict(id=f"transfer-unknown-{i}", question=f"{site}下一次更换柜锁的日期是哪天？",
                         passages=[passage("notice", f"{site}更换柜锁的日期尚待确定。"),
                                   passage("other", f"{neighbour}已在六月十日更换柜锁。")], support_ids=[], answers=[]))
    return rows


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    data = transfer_cases()
    assert len(data) == 48 and len({r["id"] for r in data}) == 48
    complete = [r for r in data if r["support_ids"] and set(r["support_ids"]) <= {d["id"] for d in r["passages"][:2]}]
    assert len(complete) == 40 and len({r["pair_id"] for r in complete}) == 20
    payload = b"".join((json.dumps(r, ensure_ascii=False)+"\n").encode() for r in data)
    (output/"scope-transfer.jsonl").write_bytes(payload)
    plan = {
        "upstream": BASE, "evaluator": EVALUATOR, "holdout_sha256": hashlib.sha256(payload).hexdigest(),
        "new_holdout": {"rows": 48, "complete": 40, "counterfactual_pairs": 20, "incomplete_top_two": 4, "intrinsically_unknown": 4},
        "source_training": "Previous frozen 160 native single-answer examples, 128 answerable and 32 missing",
        "seeds": [[42,42], [42,73], [42,107], [17,42]], "seed_columns": ["input_permutation", "native_seed"],
        "arms": {
            "ce": "Native alpha=1, CE on all original labels",
            "all": "Native alpha=0.5, mean KL on all supervised positions",
            "visible": "Same CE, mean KL only on visible gold response tokens, excluding EOS and wrapper",
            "visible_sum": "Same CE, visible KL sum divided by all supervised positions",
            "all_scaled": "Same CE, all-position mean KL times the batch visible/all token count ratio",
        },
        "frozen_settings": {"epoch": 1, "updates": 32, "batch_size": 5, "lr": 0.00002, "temperature": 1.5,
                            "max_seq_len":160, "k":2, "generation_tokens":48, "prompt":"native chat", "greedy":True},
        "determinism": "All arms are trained anew with deterministic algorithms and CUBLAS_WORKSPACE_CONFIG=:4096:8. Compare seed 42 full KL to an unmodified native reference under the same settings. The new evaluation data and metrics were frozen before this change to the execution environment.",
        "primary": "Same-case ranked whole answer with full evidence AND exact abstention after removal, on the 40 new complete cases.",
        "secondary": "Whole answers, unnecessary abstentions, paired exact generation in both changed worlds, paired canonical likelihood, old 30-row holdout. Inspect both orders and per-field results.",
        "contrast": "Compare visible and visible_sum with all. Compare visible_sum against all_scaled to distinguish token selection from changing the KL coefficient. Native CE is a reference.",
        "interpretation": "Report all blocks and tradeoffs. Evaluate transfer before proposing any new default. Training inputs and paired cases are the same within a block; order 17/42 with seed 42 are not independent model seeds."
    }
    (output/"scope-plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(plan["holdout_sha256"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
