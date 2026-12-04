"""Recover source selections from the four rotated codes and check verbatim Chinese extracts."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ORDERS = ("ranked","reversed")


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def selections(cases, data):
    choices = data["choices"]
    seen = {}
    by_view = defaultdict(Counter)
    rotations = Counter()
    digit_counts = Counter()
    for case in cases:
        key = case["id"]
        observed = data["rows"][key]
        ranks = {p["id"]:chr(65+i) for i,p in enumerate(case["passages"])}
        groups = case.get("answer_support_sets", {}).get(case["answers"][0], [case.get("support_ids",[])])
        complete = [sorted(ranks[source] for source in group) for group in groups if all(source in ranks for source in group)]
        gold = complete[0] if complete else []
        assert gold == observed["gold"] and len(complete) <= 1
        chosen = []
        for order in ORDERS:
            scored = defaultdict(list)
            top_digits, top_options = [], []
            for rotation, turn in enumerate(observed["orders"][order]):
                rotated = choices[rotation:] + choices[:rotation]
                for option, logp in zip(rotated, turn["logp"], strict=True):
                    scored[tuple(option)].append(logp)
                values = turn["logp"]
                winners = [i for i, v in enumerate(values) if v == max(values)]
                index = winners[0] if len(winners) == 1 else None
                top_digits.append(index)
                top_options.append(tuple(rotated[index]) if index is not None else None)
                digit_counts[str(index + 1) if index is not None else "tie"] += 1
                rotations.update(forced_prompts=1, native_top_is_an_option_code=turn["native_top_token"] in data["code_tokens"])
            rotations.update(displays=1, same_digit_in_all_rotations=None not in top_digits and len(set(top_digits)) == 1,
                             same_option_in_all_rotations=None not in top_options and len(set(top_options)) == 1)
            assert len(scored) == 4 and all(len(s) == 4 for s in scored.values())
            totals = {k:sum(v) for k,v in scored.items()}
            top = [k for k,v in totals.items() if v == max(totals.values())]
            chosen.append(list(top[0]) if len(top) == 1 else [])
        final = chosen[0] if chosen[0] == chosen[1] else []
        assert final == observed["selected"] and chosen == observed["selected_by_order"]
        ok = final == gold
        seen[key] = ok
        view = key.rsplit("-",1)[-1] if key.startswith("fresh/") else key.split("/")[-1]
        by_view[view].update(rows=1, correct=ok, selected_nonempty=bool(final), agreed=chosen[0]==chosen[1],
                             ranked_exact=chosen[0]==gold, reversed_exact=chosen[1]==gold)
    ids = {k.rsplit("-",1)[0] if k.startswith("fresh/") else k.rsplit("/",1)[0] for k in seen}
    groups = defaultdict(list)
    for key, ok in seen.items():
        base = key.rsplit("-",1)[0] if key.startswith("fresh/") else key.rsplit("/",1)[0]
        groups[base].append(ok)
    return {"by_view":{k:dict(v) for k,v in by_view.items()}, "questions":len(ids),
            "rotation_diagnostics":dict(rotations), "highest_conditional_code":dict(digit_counts),
            "all_views_correct":sum(all(v) for v in groups.values())}


def quote_counts(cases, review, outputs):
    counters = defaultdict(Counter)
    per_case = {}
    both = Counter()
    for case in cases:
        key = case["id"]
        qid, view = key.removeprefix("fresh/").rsplit("-",1)
        note = review["admitted"][qid]
        original = next((p["text"] for p in case["passages"] if p["id"] == note["source"]),None)
        assert (original is not None) == (view == "yes")
        if original:
            assert note["supporting_quote"] in original
        per_case[key] = {}
        passed = []
        for order in ORDERS:
            raw = outputs[key][order]
            reply = raw["answer"].strip()
            complete = raw["finish"] != "length"
            literal = bool(original and reply and reply in original)
            relation = bool(literal and note["supporting_quote"] in reply)
            correct_quote = bool(complete and relation)
            refusal = complete and reply == case["abstain"]
            best = max(SequenceMatcher(None,reply,p["text"],autojunk=False).find_longest_match().size for p in case["passages"])
            counters[view].update(responses=1, ended=complete, copied_from_gold=literal,
                                  exact_relation=correct_quote, exact_refusal=refusal)
            passed.append(correct_quote if view == "yes" else refusal)
            per_case[key][order] = {"literal_gold":literal,"contains_registered_relation":relation,
                                    "exact_refusal":refusal,"longest_visible_substring_chars":best}
        both[view] += all(passed)
    return {"responses":{k:dict(v) for k,v in counters.items()},"both_orders":dict(both), "cases":per_case}


def run(inputs, teacher, output):
    prior = HERE.parent / "retrieval_supervision"
    fresh_bytes = (prior / "fresh.jsonl").read_bytes()
    fresh = rows(fresh_bytes)
    with ZipFile(inputs) as z, ZipFile(teacher) as reports:
        train, held = (z.read(name+".jsonl") for name in ("train","held"))
        drcd, hotpot, quotes = (json.loads(reports.read(n)) for n in ("drcd-teacher.json","hotpot-teacher.json","drcd-quotes.json"))
    sha = lambda b: hashlib.sha256(b).hexdigest()
    assert drcd["signature"] == quotes["signature"] and drcd["signature"]["inputs"] == [sha(fresh_bytes)]
    assert hotpot["signature"]["inputs"] == [sha(train),sha(held)]
    assert len(drcd["rows"]) == len(quotes["rows"]) == 48 and len(hotpot["rows"]) == 224
    review = json.loads((prior / "fresh-review.json").read_bytes())
    result = {"drcd":selections(fresh,drcd),"train":selections(rows(train),hotpot),
              "held":selections(rows(held),hotpot),"quotes":quote_counts(fresh,review,quotes["rows"])}
    output.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())
    print({k:(v["all_views_correct"],v["by_view"]) for k,v in result.items() if k != "quotes"})
    print(result["quotes"]["responses"],result["quotes"]["both_orders"])


if __name__ == "__main__":
    run(*(Path(v).resolve() for v in sys.argv[1:4]))
