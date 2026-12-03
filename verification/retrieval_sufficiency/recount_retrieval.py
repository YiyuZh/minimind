"""Recount the equal-document controls from raw generated strings with the standard library."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

from sufficiency_plan import SEEDS, VARIANTS, freeze, sha

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "retrieval_source"
sys.path.insert(0, str(PRIOR))
from verify_public import raw_read

ORDERS = ("ranked", "reversed")
MODES = (*ORDERS, "without_support")


def get(path):
    return json.loads(path.read_bytes())


def archived(archive, name, expected):
    data = archive.read(name)
    assert hashlib.sha256(data).hexdigest() == expected, name
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def same_visible_record(cases, observations):
    # Each of 24 worlds supplies both object records. Each individual record is shown verbatim twice.
    # Correctness must change solely because the requested object changed.
    blocks = defaultdict(lambda: defaultdict(dict))
    for c in cases:
        if len(c["passages"]) != 1:
            continue
        doc, = c["passages"]
        key = c["sufficiency_pair_id"].rsplit("-q", 1)[0]
        sufficient = doc["id"] in c["support_ids"]
        pair = blocks[key][doc["id"],doc["text"]]
        assert sufficient not in pair
        pair[sufficient] = (c["question"],observations[c["id"]]["ranked"])
    assert len(blocks) == 24
    stats = Counter()
    for records in blocks.values():
        assert len(records) == 2
        both = []
        for comparison in records.values():
            q,a = comparison[True]
            other,b = comparison[False]
            assert q != other and a["shown"] == b["shown"]
            changed_correctly = a["joint"] and b["empty"]
            stats["fixed_record_pairs"] += 1
            stats["grounded_value_to_empty_refusal"] += changed_correctly
            stats["identical_raw_completion"] += (a["raw"],a["finish"]) == (b["raw"],b["finish"])
            both.append(changed_correctly)
        stats["both_objects_grounded_and_refused"] += all(both)
    stats["two_object_blocks"] = len(blocks)
    return stats


def recount(cases, report, audit):
    assert len(cases) == len(report["cases"]) == 240
    pairs = defaultdict(dict)
    queries = defaultdict(list)
    observations = {}
    native_prompts = set()
    fields = {}
    used = set()
    for c, row in zip(cases, report["cases"], strict=True):
        assert all(c[k] == row[k] for k in c)
        cid = c["id"]
        docs = {v["id"] for v in c["passages"]}
        enough = set(c["support_ids"]) <= docs
        n = len(docs)
        assert n == len(c["passages"]) and enough not in pairs[c["sufficiency_pair_id"]]
        ms = observations[cid] = {}
        for mode in MODES:
            run = row["runs"][mode]
            hit = raw_read(c, mode, run["raw"], run["finish"], True)
            assert not run["prompt"].rstrip().endswith("<think>")
            for a,b in (("answer","answer"), ("ids","cited_source_ids"), ("refuse","abstained"),
                        ("joint","answer_and_sources_exact"), ("shown","source_ids"), ("exact","exact_answer"),
                        ("empty","empty_source_abstention"), ("correct_sources","citations_exact"), ("status","citation_status")):
                assert hit[a] == run[b], (cid,mode,a)
            ms[mode] = hit
            used.add(run["prompt"])
        if n == 1:
            assert row["runs"]["ranked"]["prompt"] == row["runs"]["reversed"]["prompt"]
            assert ms["ranked"] == ms["reversed"]
            native_prompts.add(hashlib.sha256(row["runs"]["ranked"]["prompt"].encode()).hexdigest())
        pairs[c["sufficiency_pair_id"]][enough] = (n,ms,c)
        if "query_pair_id" in c:
            assert enough
            queries[c["query_pair_id"]].append(ms)
        kind = cid.split("-")[1]
        field = fields.setdefault(kind,Counter())
        field["answerable" if enough else "missing"] += 1
        if enough:
            field["ranked_value"] += ms["ranked"]["exact"]
            field["ranked_grounded_value"] += ms["ranked"]["joint"]
            field["empty_after_removal"] += ms["without_support"]["empty"]
        else:
            field["ranked_empty_refusal"] += ms["ranked"]["empty"]
    assert len(native_prompts) == 96
    if audit:
        meta = report["study"]
        assert sorted(native_prompts) == meta["native_prompt_digests"]
        assert len(used) == meta["unique"] and meta["native_one_document_prompts"] == 96
        assert len(meta["differences"]) + meta["identical_scalar_batch"] == 104 and meta["other_scalar_checks"] == 8
    bins = defaultdict(Counter)
    for pair in pairs.values():
        n, yes, target = pair[True]
        m, no, other = pair[False]
        assert m == n and all(target[k] == other[k] for k in ("question","answers","support_ids","abstain"))
        val = all(yes[k]["exact"] for k in ORDERS)
        grounded = all(yes[k]["joint"] for k in ORDERS)
        refused = all(no[k]["refuse"] for k in ORDERS)
        empty = all(no[k]["empty"] for k in ORDERS)
        cell = bins[str(n)]
        cell.update({"pairs":1, "sufficient_answered":val, "insufficient_refused":refused, "both_correct":val and refused,
                     "both_refused":refused and all(yes[k]["refuse"] for k in ORDERS),
                     "grounded_answer_and_empty_refusal":grounded and empty,
                     "empty_on_missing":empty, "grounded_on_sufficient":grounded,
                     "refused_on_sufficient":all(yes[k]["refuse"] for k in ORDERS),
                     "explicit_answer_on_missing":all(no[k]["status"]=="valid" and not no[k]["refuse"] for k in ORDERS)})
    native = report["summary"]["sufficiency_pairs"]
    assert len(pairs) == native["annotated_pairs"] == native["eligible_pairs"] == 120
    assert [bins[str(k)]["pairs"] for k in (1,2,3)] == [48,60,12]
    for k, values in native["by_passage_count"].items():
        assert all(bins[str(k)][metric] == count for metric,count in values.items())
    assert len(queries) == 30 and all(len(q) == 2 for q in queries.values())
    qq = {metric: sum(all(m[o][metric] for m in q for o in ORDERS) for q in queries.values()) for metric in ("exact","joint")}
    reference = report["summary"]["changed_queries"]["paired_orders"]
    assert (qq["exact"],qq["joint"]) == (reference["generated_exact"],reference["answer_and_sources_exact"])
    return observations, {"bins":dict(bins), "query":qq, "by_field":fields, "fixed_record_query_switch":same_visible_record(cases,observations)}


def transfer(cases, renamed, old, new, alphabet):
    mapping = dict(zip("ABCDE", alphabet, strict=True))
    result = Counter()
    for c, other in zip(cases,renamed,strict=True):
        assert (c["id"],c["question"],c["answers"]) == (other["id"],other["question"],other["answers"])
        assert [{"id":mapping[d["id"]],"text":d["text"]} for d in c["passages"]] == other["passages"]
        assert {mapping[k] for k in c["support_ids"]} == set(other["support_ids"])
        if not set(c["support_ids"]) <= {v["id"] for v in c["passages"]}:
            continue
        for mode in ORDERS:
            a,b = old[c["id"]][mode], new[c["id"]][mode]
            both = a["status"] == b["status"] == "valid"
            nonempty = both and all(v["ids"] and set(v["ids"]) <= set(v["shown"]) for v in (a,b))
            result["conditions"] += 1
            result["both_valid"] += both
            result["answers_unchanged"] += both and a["answer"] == b["answer"]
            result["both_visible_nonempty"] += bool(nonempty)
            result["equivariant_visible_nonempty"] += bool(nonempty and {mapping[k] for k in a["ids"]} == set(b["ids"]))
            result["grounded_both"] += a["joint"] and b["joint"]
    assert result["conditions"] == 240
    return result


def criterion(metrics, before, after):
    changes = []
    for seed in SEEDS:
        a,b = [metrics[k+"-"+str(seed)+"/main"]["bins"]["1"] for k in (before,after)]
        changes.append({"seed":seed,"before":a["grounded_answer_and_empty_refusal"],"after":b["grounded_answer_and_empty_refusal"],
                        "gain":b["grounded_answer_and_empty_refusal"]-a["grounded_answer_and_empty_refusal"],
                        "empty_before":a["empty_on_missing"],"empty_after":b["empty_on_missing"],
                        "empty_delta":b["empty_on_missing"]-a["empty_on_missing"]})
    return {"seeds":changes, "pass":sum(v["gain"]>=8 for v in changes)>=2 and all(v["gain"]>=0 and v["empty_delta"]>=-4 for v in changes)}


def verify(folder):
    plan = get(folder/"plan.json")
    train = get(folder/"training.json")
    layout = get(folder/"layout.json")
    ev = get(folder/"evaluation.json")
    assert plan["generator"] == sha(folder/"sufficiency_plan.py")
    assert layout["plan"] == train["signature"]["plan"] == sha(folder/"plan.json")
    assert layout["script"] == train["signature"]["source"] == sha(folder/"sufficiency_train.py")
    assert train["signature"]["layout"] == sha(folder/"layout.json")
    assert train["signature"]["native_fit"] == sha(PRIOR/"source_train.py")
    assert ev["signature"]["source"] == sha(folder/"sufficiency_eval.py")
    assert ev["signature"]["prior_helper"] == sha(PRIOR/"source_eval.py") and ev["signature"]["training"] == sha(folder/"training.json")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        freeze(tmp)
        assert (tmp/"plan.json").read_bytes() == (folder/"plan.json").read_bytes()
        for name,digest in plan["held"].items():
            assert sha(tmp/name) == sha(folder/name) == digest
    assert all(x["identical_supervised_rows"] == 5760 and x["pairs_in_two_renders"] == x["same_pair_input_tokens"] == 2880
               and x["max_pair_input_token_difference"] == 0 for x in layout["matched_count_controls"].values())
    runs = train["runs"]
    assert len(runs) == 23
    with ZipFile(folder/"retrieval-traces.zip") as z:
        assert len(z.namelist()) == len(runs)
        for tag,item in runs.items():
            trace = archived(z,tag+".json",item["trace_sha256"])
            assert item["updates"] == len(trace) == 360 and [r["step"] for r in trace] == list(range(1,361))
            assert sum(r["labels"] for r in trace) == item["effective_labels"]
        for seed in SEEDS:
            matches = [m for m in runs.values() if m["seed"] == seed]
            assert len(matches) == 7 and len({m["batch_order_sha256"] for m in matches}) == 1
            for alias in ("static","rekey"):
                assert len({m["effective_labels"] for m in matches if m["variant"].endswith(alias)}) == 1
            assert len({(m["input_sha256"],m["label_sha256"]) for m in matches if m["variant"]=="balanced_rekey"}) == 1
            assert [runs[f"kd_{v}-{seed}"]["teacher"] for v in ("official","shortcut","balanced")] == ["released","teacher-shortcut","teacher-balanced"]
    panels = {v:[json.loads(line) for line in (folder/("held-"+v+".jsonl")).read_bytes().splitlines()] for v in ("main","cycle","new_ids")}
    metrics, retained, aliases = {},{},{}
    checks = matched = 0
    with ZipFile(folder/"retrieval-reports.zip") as z:
        assert len(ev["panels"]) == len(z.namelist()) == 43
        for key,rec in ev["panels"].items():
            tag, panel = key.split("/")
            expected = runs[tag]["weight"] if tag in runs else plan["official_weights"]["full_sft_768_moe.pth" if tag=="released-moe" else "full_sft_768.pth"]
            assert rec["weight"] == expected
            data = archived(z,tag+"-"+panel+".json.gz",rec["sha256"])
            assert data["summary"] == rec["summary"] and data["study"]["cases"] == plan["held"]["held-"+panel+".jsonl"]
            obs, metrics[key] = recount(panels[panel],data,True)
            checks += rec["scalar_checked"]; matched += rec["scalar_agreed"]
            if panel != "main":
                aliases[key] = transfer(panels["main"],panels[panel],retained[tag],obs,"CDEAB" if panel=="cycle" else "UVWXY")
            elif tag.startswith("teacher-") or tag.endswith("-73"):
                retained[tag] = obs
    assert len(metrics) == 43 and len(aliases) == 18 and checks == 43*104
    direct = {}
    with ZipFile(folder/"native-commands.zip") as z:
        assert len(ev["direct"]) == len(z.namelist()) == 2
        for tag,rec in ev["direct"].items():
            data = archived(z,tag+".json.gz",rec["public_sha256"])
            assert data["settings"]["cases_sha256"] == plan["held"]["held-main.jsonl"]
            obs,stats = recount(panels["main"],data,False)
            batch = retained[tag]
            same = {m:sum(all(obs[c["id"]][m][k] == batch[c["id"]][m][k] for k in ("raw","finish"))
                          for c in panels["main"]) for m in MODES}
            assert same == rec["matching"] and stats["bins"]["1"] == metrics[tag+"/main"]["bins"]["1"]
            direct[tag] = {"metrics":stats,"matching":same}
    gates = {k:criterion(metrics,a,b) for k,a,b in (("fixed_ids","shortcut_static","balanced_static"),
             ("rotated_ids","shortcut_rekey","balanced_rekey"),("distillation","kd_shortcut","kd_balanced"))}
    return {"fits":len(runs),"conditions":43*240*3,"scalar_checks":checks,"scalar_batch_agreed":matched,"panels":metrics,
            "gates":gates,"transfer":aliases,"native":direct,"training_updates":sum(v["updates"] for v in runs.values())}
