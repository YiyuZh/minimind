"""Freeze the pool, questions and selection rules before scoring any candidate."""
import hashlib
import json
from pathlib import Path
import sys


BASE = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
EVALUATOR = "0352c920a2ba46793ffaa4ab0a0e49d3a16e2682"
TRAIN = "柳湾 桐河 桂岭 柏桥 桃源 杏村 竹溪 梧岗 榆浦 槐堤 岩松 兰湖 柳堤 桐浦 桂桥 柏湾 桃村 杏岭 竹岗 梧溪 榆河 槐湖 岩桥 兰浦".split()
DEV = ["澄海"]
TEST = ["晴川", "映雪"]
FIELDS = {
    "locker": ("取件柜号", (("2","7"),("3","8"),("4","9"),("1","6"))),
    "colour": ("凭条颜色", (("蓝色","橙色"),("绿色","紫色"),("红色","黄色"),("白色","灰色"))),
    "time": ("开门时间", (("09:30","14:20"),("08:15","13:45"),("10:25","15:40"),("07:50","12:35"))),
    "letter": ("登记组别", (("F","K"),("D","B"),("H","J"),("P","S"))),
    "join": ("凭条颜色", (("蓝色","橙色"),("绿色","紫色"),("红色","黄色"),("白色","灰色"))),
}


def write_jsonl(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def make_case(unit, side, world):
    stem, kind = unit["stem"], unit["kind"]
    field, values = FIELDS[kind]
    answers = values[unit["value_id"]]
    sites = [stem+"东馆", stem+"西馆"]
    teams = [stem+"一组", stem+"二组"]
    listing = [unit["layout"], 1-unit["layout"]]
    if kind == "join":
        route = "；".join(f"{teams[j]}去{sites[j ^ world]}" for j in listing) + "。"
        receipts = "；".join(f"{sites[j]}发{answers[j]}凭条" for j in reversed(listing)) + "。"
        passages = [{"id":"route","text":route},{"id":"value","text":receipts}]
        entity, support = teams[side], ["route","value"]
    else:
        passages = [{"id":("east","west")[j],"text":f"{sites[j]}的{field}是{answers[j ^ world]}。"} for j in listing]
        entity, support = sites[side], [("east","west")[side]]
    question = (f"请查{entity}的{field}，只给登记值。",f"按记录，{entity}的{field}是什么？")[unit["phrase"]]
    value = answers[side ^ world]
    pair = f'{unit["id"]}-q{side}'
    return {"id":f"{pair}-w{world}", "pair_id":pair, "question":question, "passages":passages,
            "support_ids":support, "answers":[value, value+"。", f"{entity}的{field}是{value}。"],
            "abstain":"资料不足"}


def variants(unit):
    """The same eight complete contexts and two incomplete controls for every selected unit."""
    result = []
    for side in range(2):
        for world in range(2):
            case = make_case(unit, side, world)
            for order in range(2):
                docs = case["passages"][::1 if order == 0 else -1]
                result.append((side, world, order, case, docs, case["answers"][0]))
    for side in range(2):
        case = make_case(unit,side,side)
        remove = case["support_ids"][side] if unit["kind"] == "join" else case["support_ids"][0]
        docs = [doc for doc in case["passages"] if doc["id"] != remove]
        result.append((side, side, 2, case, docs, case["abstain"]))
    return result


def make_units(split, stems):
    result = []
    for j,kind in enumerate(FIELDS):
        for index,stem in enumerate(stems):
            strata = range(4) if split == "train" else [(j + 2*index + (split == "test")) % 4]
            for value_id in strata:
                result.append({"id":f"{split}-{kind}-{value_id}-{index:02d}", "stem":stem, "kind":kind, "value_id":value_id,
                               "layout":(value_id+j+index)%2 if split != "train" else (value_id+j)%2,
                               "phrase":(value_id+j)%2})
    return result


def heldout(units):
    rows = []
    for u in units:
        for side in range(2):
            for world in range(2):
                case = make_case(u, side, world)
                rows.append(case)
                if u["kind"] == "join" and world == 0:
                    for missing in ("route","value"):
                        partial = dict(case, id=case["id"]+"-no-"+missing,
                                       passages=[p for p in case["passages"] if p["id"] != missing])
                        del partial["pair_id"]
                        rows.append(partial)
    return rows


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    assert len(set(TRAIN+DEV+TEST)) == len(TRAIN+DEV+TEST)
    groups = {k:make_units(k,s) for k,s in (("train",TRAIN),("dev",DEV),("test",TEST))}
    digests = {k:write_jsonl(out/(k+"-units.jsonl"),rows) for k,rows in groups.items()}
    for k in ("dev","test"):
        rows = heldout(groups[k])
        digests[k+"-cases"] = write_jsonl(out/(k+"-cases.jsonl"), rows)
    assert list(map(len,groups.values())) == [480,5,10]
    plan = {
        "base":BASE, "evaluator":EVALUATOR, "files":digests,
        "pool":"24 candidate site families per field and value pair, 5 fields x 4 pairs. Training, development and test site names are disjoint.",
        "matching":"Within each of 20 strata keep the largest group with identical native input and supervised lengths in every training slot under both empty-thought formats. Break equal group sizes by lexicographic length signature. Choose the random control with RNG seed 1202 before scoring.",
        "scores":"Official FP32 MoE. Score both full canonical answers including EOS in both worlds, two queried entities, both passage orders and both native assistant prefixes. Each signed margin is log p(gold)-log p(other).",
        "selection":"A strict pass requires every signed margin to be positive. Prefer a strict pass, then maximize the worst entity/order mean of the two world margins, mixing stripped and retained empty-thought prefixes in the native 0.8/0.2 proportions. Break ties by unit ID. Report strict availability and control overlap. A rank winner can fail the strict check.",
        "arms":"One ranked and one pre-drawn random variant per stratum; 160 complete + 40 missing rows per cohort. Cross both cohorts with native CE and CE+KL. Two runs per arm with native seeds 42 and 73, identical slot order within each block. Fixed 40 updates, batch 5, max length 192, lr 2e-5, temperature 1.5, alpha 1 or 0.5.",
        "test":"40 complete rows in 20 world pairs and 8 deliberately incomplete two-source rows. Secondary: previously frozen 48-row transfer set. Score every scheduled run. No development or test score selects training examples, thresholds or checkpoints.",
        "primary":"Greedy exact answer in both passage orders and abstention when support is removed on the same complete case. Report pairs succeeding across both worlds and both orders, false abstentions and incomplete-source abstentions. Compare ranked vs random within each objective and seed, then the difference of these differences.",
        "limits":"Short native runs, synthetic families, one student/teacher, strict greedy answer matching. Pool variants change family names with the same factual slots. Strict-pass and strength rankings are separate readouts.",
    }
    data=json.dumps(plan,ensure_ascii=False,indent=2)+"\n"
    (out/"plan.json").write_text(data,encoding="utf-8",newline="\n")
    print("frozen",hashlib.sha256(data.encode()).hexdigest(),digests)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
