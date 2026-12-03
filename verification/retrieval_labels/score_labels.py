"""Re-score each generated answer, its visible sources, and the registered paired outcomes."""
from collections import Counter, defaultdict
import math
import string
import sys

from label_plan import digest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "retrieval_sufficiency"))
from recount_retrieval import MODES, ORDERS, raw_read, same_visible_record


def observe(case, row, mode, local):
    run = row["runs"][mode]
    docs = case["passages"]
    ids = [p["id"] for p in docs]
    if local:
        labels = dict(zip(ids, string.ascii_uppercase[:len(ids)], strict=True))
        assert row["citation_labels"] == {v:k for k,v in labels.items()}
        named = dict(case, passages=[dict(p, id=labels[p["id"]]) for p in docs],
                     support_ids=[labels.get(k, "absent/" + k) for k in case["support_ids"]])
    else:
        assert "citation_labels" not in row
        named = case
    hit = raw_read(named, mode, run["raw"], run["finish"], True)
    emitted = hit["ids"]
    unknown = sorted(set(emitted).difference(hit["shown"]))
    if local:
        assert emitted == run["cited_labels"]
        decoded = [row["citation_labels"][k] for k in emitted if k in hit["shown"]]
        shown = [row["citation_labels"][k] for k in hit["shown"]]
    else:
        decoded, shown = emitted, hit["shown"]
    assert (shown, decoded, unknown) == (run["source_ids"], run["cited_source_ids"], run["unknown_source_ids"])
    for field,native in (("answer","answer"),("joint","answer_and_sources_exact"),("correct_sources","citations_exact"),
                         ("exact","exact_answer"),("empty","empty_source_abstention"),("status","citation_status"),("refuse","abstained")):
        assert hit[field] == run[native], (case["id"], mode, field)
    return dict(hit, shown=shown, unknown=unknown)


def probe_stats(probe, cases, rows, local):
    alphabet = probe["alphabet"]
    ids = probe["token_ids"]
    assert alphabet == string.ascii_uppercase and len(set(ids)) == len(ids) == 26
    values = []
    for case, row in zip(cases, rows, strict=True):
        docs = case["passages"]
        if len(docs) != 1 or docs[0]["id"] not in case["support_ids"]:
            continue
        gold = "A" if local else docs[0]["id"]
        if gold not in list(alphabet):
            continue
        item = probe["rows"][case["id"]]
        prefix = row["runs"]["ranked"]["prompt"] + '{"sources":["'
        assert gold == item["gold"] and digest(prefix.encode()) == item["prefix_sha256"]
        pos = alphabet.index(gold)
        logs = item["letter_logp"]
        assert len(logs) == 26 and all(math.isfinite(p) and p <= 0 for p in logs)
        probs = [math.exp(p) for p in logs]
        assert sum(probs) < 1.00001
        values.append((sum(probs[:5]), sum(probs[5:20]), sum(probs[20:25]), probs[pos],
                       sum(v > logs[pos] for v in logs) + 1, ids[pos] == item["top_token"]))
    assert len(values) == len(probe["rows"]) in (0, 48)
    result = {"cases":len(values)}
    if values:
        for key, series in zip(("mean_p_A_E","mean_p_F_T","mean_p_U_Y","mean_p_visible",
                                "mean_visible_rank_among_letters","whole_vocab_top1_visible"), zip(*values), strict=True):
            result[key] = sum(series) if key == "whole_vocab_top1_visible" else round(sum(series)/len(values), 7)
    return result


def score(cases, report, panel, audited=True):
    pairs = defaultdict(dict)
    query_pairs = defaultdict(list)
    observations = {}
    scalar = set()
    prompts = set()
    one = Counter()
    multi = defaultdict(Counter)
    layouts = defaultdict(Counter)
    assert len(cases) == len(report["cases"])
    for case, row in zip(cases, report["cases"], strict=True):
        assert all(case[k] == row[k] for k in case)
        n = len(case["passages"])
        gold = set(case["support_ids"])
        enough = gold <= {p["id"] for p in case["passages"]}
        modes = {m:observe(case,row,m,panel == "local") for m in MODES}
        observations[case["id"]] = modes
        prompts.update(r["prompt"] for r in row["runs"].values())
        pair = pairs[case["sufficiency_pair_id"]]
        assert enough not in pair
        pair[enough] = (n, modes, case)
        if "query_pair_id" in case:
            assert enough
            query_pairs[case["query_pair_id"]].append(modes)
        a = modes["ranked"]
        if n == 1:
            assert a == modes["reversed"]
            scalar.add(digest(row["runs"]["ranked"]["prompt"].encode()))
            if enough:
                one.update({"sufficient":1, "value":a["exact"], "joint":a["joint"], "unknown":bool(a["unknown"]),
                            "unknown_A_E":bool(a["unknown"]) and set(a["unknown"])<=set("ABCDE"),
                            "refusal":a["refuse"], "malformed_or_truncated":a["status"]!="valid"})
            else:
                one.update({"missing":1, "empty_refusal":a["empty"], "answers_missing":a["status"]=="valid" and not a["refuse"]})
        elif enough:
            cell = multi["one_support" if len(gold)==1 else "two_supports"]
            shape = layouts[f"{len(gold)}_of_{n}"]
            hits = []
            firsts = []
            prefixes = []
            for order in ORDERS:
                v = modes[order]
                first = v["exact"] and v["status"] == "valid" and gold == {v["shown"][0]}
                cell.update({"conditions":1, "value":v["exact"], "joint":v["joint"], "first_source_with_same_value":first,
                             "joint_beyond_first":v["joint"] and not first, "first_only":first and not v["joint"]})
                prefix = v["exact"] and v["status"]=="valid" and gold==set(v["shown"][:len(gold)])
                shape.update({"conditions":1,"value":v["exact"],"joint":v["joint"],"first_n_with_same_value":prefix})
                prefixes.append(prefix)
                hits.append(v["joint"])
                firsts.append(first)
            cell.update({"cases":1, "joint_both_orders":all(hits), "first_both_orders":all(firsts)})
            shape.update({"cases":1,"joint_both_orders":all(hits),"first_n_both_orders":all(prefixes)})
    bins = defaultdict(Counter)
    for pair in pairs.values():
        n, yes, c = pair[True]
        m, no, other = pair[False]
        assert n == m and all(c[k] == other[k] for k in ("answers","abstain","question","support_ids"))
        value = all(yes[o]["exact"] for o in ORDERS)
        grounded = all(yes[o]["joint"] for o in ORDERS)
        refuse = all(no[o]["refuse"] for o in ORDERS)
        empty = all(no[o]["empty"] for o in ORDERS)
        bins[str(n)].update({"pairs":1,"sufficient_answered":value,"insufficient_refused":refuse,
                             "both_correct":value and refuse,"both_refused":refuse and all(yes[o]["refuse"] for o in ORDERS),
                             "grounded_answer_and_empty_refusal":grounded and empty,"empty_on_missing":empty,"grounded_on_sufficient":grounded})
    native = report["summary"]["sufficiency_pairs"]
    assert len(pairs) == native["annotated_pairs"] == native["eligible_pairs"]
    assert set(native["by_passage_count"]) == set(bins)
    for k,cell in native["by_passage_count"].items():
        assert all(bins[k][metric] == value for metric,value in cell.items())
    assert all(len(group)==2 for group in query_pairs.values())
    queries = {k:sum(all(row[o][k] for row in group for o in ORDERS) for group in query_pairs.values()) for k in ("exact","joint")}
    if query_pairs:
        official = report["summary"]["changed_queries"]["paired_orders"]
        assert (len(query_pairs),queries["exact"],queries["joint"]) == (official["eligible_pairs"],official["generated_exact"],official["answer_and_sources_exact"])
    else:
        assert "changed_queries" not in report["summary"]
    result = {"single":dict(one),"bins":dict(bins),"multi":dict(multi),"multi_by_sources_and_passages":dict(layouts),"changed_queries":dict(queries,pairs=len(query_pairs))}
    if audited:
        study = report["study"]
        assert study["panel"] == panel and len(scalar) == 96 and sorted(scalar) == study["scalar_primary"]
        assert len(prompts) == study["unique"] and study["secondary_scalar_checks"] == 4
        assert set(study["batch_differences"]) <= {digest(p.encode()) for p in prompts}
        assert [bins[str(k)]["pairs"] for k in range(1,len(bins)+1)] == [48,60,12][:len(bins)]
        result["fixed_record_query_switch"] = dict(same_visible_record(cases,observations))
        result["first_letter"] = probe_stats(report["probe"],cases,report["cases"],panel=="local")
        result["scalar_comparisons"] = 100
        result["batch_differences"] = len(study["batch_differences"])
        result["primary_batch_differences"] = len(scalar.intersection(study["batch_differences"]))
    return result
