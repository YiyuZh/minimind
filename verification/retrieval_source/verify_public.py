"""Recount published MiniMind outputs and certify pair outcomes without model dependencies."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
import unicodedata
import zipfile

from source_plan import ARMS, freeze

MODES = ("ranked", "reversed", "without_support")
ORDERS = MODES[:2]
AXES = {"query": "query_pair_id", "facts": "pair_id"}
PERM = {"A": "B", "B": "C", "C": "A"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def only_unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated key")
    return result


def clean(text):
    return unicodedata.normalize("NFC", text.strip())


def raw_read(case, mode, raw, finish, cited, forced_docs=None):
    docs = case["passages"]
    if mode == "reversed":
        docs = docs[::-1]
    if mode == "without_support":
        docs = [doc for doc in docs if doc["id"] not in case["support_ids"]]
    shown = [doc["id"] for doc in docs] if forced_docs is None else forced_docs
    text = clean(raw)
    if text.startswith("<think>"):
        _, closed, tail = text.partition("</think>")
        text = clean(tail) if closed else ""
    ended = finish != "length"
    answer, ids, status = text, None, None
    if cited:
        answer, ids, status = "", [], "length"
        if ended:
            status = "invalid"
            try:
                obj = json.loads(text, object_pairs_hook=only_unique)
                if not isinstance(obj, dict) or not isinstance(obj["answer"], str) or not clean(obj["answer"]):
                    raise ValueError("missing answer")
                sources = obj["sources"]
                if not isinstance(sources, list) or not all(isinstance(i, str) and clean(i) for i in sources):
                    raise ValueError("bad source array")
                sources = list(map(clean, sources))
                if len(sources) != len(set(sources)):
                    raise ValueError("repeated ID")
                answer, ids, status = clean(obj["answer"]), sources, "valid"
            except (ValueError, KeyError, TypeError, RecursionError):
                pass
    exact = ended and answer in case["answers"]
    refusal = ended and answer == case["abstain"]
    correct_sources = cited and status == "valid" and set(ids) == set(case["support_ids"]) and set(ids) <= set(shown)
    return dict(answer=answer, ids=ids, shown=shown, status=status, exact=exact, joint=bool(exact and correct_sources),
                correct_sources=bool(correct_sources), refuse=refusal, empty=refusal and cited and not ids,
                raw=raw, finish=finish)


def groups(cases, key):
    result = defaultdict(list)
    for case in cases:
        if key in case:
            result[case[key]].append(case["id"])
    assert len(result) == 60 and all(len(g) == 2 for g in result.values())
    return result


def is_full(case):
    return "pair_id" in case


def score_report(cases, report, tag):
    assert len(cases) == len(report["cases"]) == 180
    vals = {}
    fields = defaultdict(lambda: defaultdict(int))
    cited = not tag.startswith("short-")
    for case, row in zip(cases, report["cases"], strict=True):
        assert all(row[k] == v for k, v in case.items())
        modes = vals[case["id"]] = {}
        for mode in MODES:
            run = row["runs"][mode]
            assert not run["prompt"].rstrip().endswith("<think>")
            v = raw_read(case, mode, run["raw"], run["finish"], cited)
            assert (v["answer"], v["exact"], v["shown"], v["refuse"]) == (
                run["answer"], run["exact_answer"], run["source_ids"], run["abstained"])
            if cited:
                assert (v["status"], v["ids"], v["correct_sources"], v["joint"], bool(v["empty"])) == (
                    run["citation_status"], run["cited_source_ids"], run["citations_exact"],
                    run["answer_and_sources_exact"], run["empty_source_abstention"])
            modes[mode] = v
        if is_full(case):
            for key in ("all", "join" if "-join-" in case["id"] else "single"):
                cell = fields[key]
                cell["cases"] += 1
                for metric in ("exact", "joint", "correct_sources"):
                    cell["ranked_" + metric] += modes["ranked"][metric]
                cell["refused_after_removal"] += modes["without_support"]["refuse"]
                cell["answer_correct_sources_wrong"] += modes["ranked"]["exact"] and not modes["ranked"]["correct_sources"]
    if not cited:
        for block in fields.values():
            for field in ("ranked_joint", "ranked_correct_sources", "answer_correct_sources_wrong"):
                del block[field]
    full = fields["all"]
    summary = report["summary"]
    assert full["ranked_exact"] == summary["answerable"]["ranked_exact"]
    assert full["refused_after_removal"] == summary["answerable"]["abstained_after_removal"]
    partial = [vals[c["id"]]["ranked"] for c in cases if not is_full(c)]
    assert len(partial) == 60 and full["cases"] == 120
    result = {"fields": {k: dict(v) for k, v in fields.items()},
              "partial": {"refused": sum(v["refuse"] for v in partial),
                          "empty_source_refusals": sum(bool(v["empty"]) for v in partial) if cited else None}}
    assert result["partial"]["refused"] == summary["missing_in_top_k"]["ranked_abstained"]
    if cited:
        totals = summary["citations"]["ranked"]
        assert full["ranked_joint"] == totals["answer_and_sources_exact"] and full["ranked_correct_sources"] == totals["exact_sources"]
        assert result["partial"]["empty_source_refusals"] == totals["abstained_with_empty_sources"]
        result["ranked_citations"] = {k: totals[k] for k in ("valid_json_response", "length_limited", "cited_unseen_source")}
    for axis, key in AXES.items():
        counts = dict(pairs=60, answer_exact=0, answer_and_sources_exact=0 if cited else None)
        for pair in groups(cases, key).values():
            four = [vals[rid][order] for rid in pair for order in ORDERS]
            counts["answer_exact"] += all(v["exact"] for v in four)
            if cited:
                counts["answer_and_sources_exact"] += all(v["joint"] for v in four)
        native = (summary["changed_queries"] if axis == "query" else summary)["paired_orders"]
        assert counts["answer_exact"] == native["generated_exact"]
        if cited:
            assert counts["answer_and_sources_exact"] == native["answer_and_sources_exact"]
        result[axis] = counts
    return vals, result


def transfer(cases, old, new, cited):
    result = defaultdict(int)
    for c in cases:
        if not is_full(c):
            continue
        for mode in ORDERS:
            a, b = old[c["id"]][mode], new[c["id"]][mode]
            result["conditions"] += 1
            both = all(x["finish"] != "length" and x["answer"] and (not cited or x["status"] == "valid") for x in (a, b))
            result["two_completed_answers"] += both
            result["completed_equal_answers"] += both and a["answer"] == b["answer"]
            result["answer_correct_both"] += a["exact"] and b["exact"]
            if cited:
                valid = both and all(x["ids"] and set(x["ids"]) <= set(x["shown"]) for x in (a, b))
                result["two_nonempty_visible_citations"] += bool(valid)
                result["nonempty_equivariant_citations"] += bool(valid and {PERM[i] for i in a["ids"]} == set(b["ids"]))
                result["joint_correct_both"] += a["joint"] and b["joint"]
    return dict(result)


def read_archive(archive, name, expected):
    data = archive.read(name)
    assert digest(data) == expected, name
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def certify(cases, batched, proof, cited):
    case_by_id = {c["id"]: c for c in cases}
    checks = {}
    equal = 0
    for path, r in proof["runs"].items():
        rid, mode = path.split("/")
        c = case_by_id[rid]
        v = raw_read(c, mode, r["raw"], r["finish"], cited)
        assert (rid, mode, v["answer"], v["exact"], v["joint"], v["shown"], v["ids"], v["status"]) == (
            r["id"], r["mode"], r["answer"], r["exact"], r["joint"], r["source_ids"], r["cited_ids"], r["citation_status"])
        assert v["refuse"] == r["abstained"] and bool(v["empty"]) == r["empty_abstained"]
        b = batched[rid][mode]
        same = (r["raw"], r["finish"]) == (b["raw"], b["finish"])
        assert same == r["batch_same"]
        equal += same
        checks[path] = v
    assert (len(checks), equal) == (proof["actual_scalar_checks"], proof["scalar_equal_to_batch"])
    result = {}
    for axis, key in AXES.items():
        pairings = groups(cases, key)
        witnesses = proof["pair_proof"][axis]
        assert set(witnesses) == set(pairings)
        exact = joint = 0
        for pair, group in pairings.items():
            w = witnesses[pair]
            possible = {rid + "/" + mode for rid in group for mode in ORDERS}
            used = w["checked"]
            assert len(set(used)) == len(used) and set(used) <= possible
            if w["exact"]:
                assert set(used) == possible and all(checks[k]["exact"] for k in used)
                assert w["joint"] == all(checks[k]["joint"] for k in used)
            else:
                assert not w["joint"] and any(not checks[k]["exact"] for k in used)
            exact += w["exact"]
            joint += w["joint"]
        result[axis] = dict(pairs=len(witnesses), answer_exact=exact, answer_and_sources_exact=joint if cited else None)
    partial = [checks[c["id"] + "/ranked"] for c in cases if not is_full(c)]
    result["partial"] = {"cases": len(partial), "refused": sum(v["refuse"] for v in partial),
                         "empty_source_refusals": sum(bool(v["empty"]) for v in partial) if cited else None}
    assert result == proof["metrics"]
    return result


def judge(scores, treat, control, seeds):
    answer = []
    refusals = []
    for seed in seeds:
        a, b = (scores[name + "-" + str(seed)] for name in (treat, control))
        answer.append(a["query"]["answer_exact"] - b["query"]["answer_exact"])
        refusals.append(a["partial"]["empty_source_refusals"] - b["partial"]["empty_source_refusals"])
    passed = sum(d >= 4 for d in answer) >= 2 and min(answer) >= 0 and min(refusals) >= -2
    return dict(treatment=treat, control=control, query_differences=answer, empty_refusal_differences=refusals,
                passes_frozen_rule=passed)


def main(folder):
    get = lambda name: json.loads((folder / name).read_bytes())
    plan = get("plan.json")
    doc_counts=defaultdict(lambda: defaultdict(int))
    with tempfile.TemporaryDirectory() as tmp:
        freeze(Path(tmp))
        for line in (Path(tmp)/"train.jsonl").read_bytes().splitlines():
            row=json.loads(line); case=row["case"]
            task="join" if "-join-" in case["id"] else "single"
            label="complete" if row["complete"] else "missing"
            doc_counts[task][str(len(case["passages"]))+"_"+label]+=1
        assert (Path(tmp) / "plan.json").read_bytes() == (folder / "plan.json").read_bytes()
        for file, check in plan["files"].items():
            assert digest((Path(tmp) / file).read_bytes()) == check
    panels = {}
    for name, file in (("main", "held.jsonl"), ("renamed", "held-renamed.jsonl")):
        data = (folder / file).read_bytes()
        assert digest(data) == plan["files"][file]
        panels[name] = [json.loads(line) for line in data.splitlines()]
    for a, b in zip(panels["main"], panels["renamed"], strict=True):
        assert all(a[k] == b[k] for k in a if k not in ("passages", "support_ids"))
        assert [dict(id=PERM[d["id"]], text=d["text"]) for d in a["passages"]] == b["passages"]
        assert {PERM[i] for i in a["support_ids"]} == set(b["support_ids"])
    train, evaluation, scalar, mechanism = (get(f + ".json") for f in ("training", "evaluation", "scalar", "mechanism"))
    layout = get("layout.json")
    filehash = lambda name: digest((folder / name).read_bytes())
    assert filehash("source_train.py") == train["signature"]["script"] == layout["script"]
    assert filehash("layout.json") == train["signature"]["layout"]
    assert filehash("plan.json") == train["signature"]["plan"] == evaluation["signature"]["plan"] == layout["plan"]
    assert evaluation["signature"]["training"] == scalar["signature"]["training"] == mechanism["signature"]["training"] == filehash("training.json")
    assert evaluation["signature"]["runner"] == filehash("source_eval.py") and scalar["signature"]["script"] == filehash("source_scalar.py")
    assert mechanism["signature"]["script"] == filehash("source_mechanism.py")
    assert evaluation["signature"]["evaluator"] == scalar["signature"]["evaluator"] == mechanism["signature"]["evaluator"]
    assert scalar["signature"]["evaluation"] == filehash("evaluation.json")
    seeds = plan["seeds"]
    trained = {"adapted-teacher"} | {a + "-" + str(s) for s in seeds for a in ARMS}
    assert set(train["runs"]) == trained
    with zipfile.ZipFile(folder / "training-traces.zip") as z:
        assert len(z.namelist()) == len(trained)
        for tag, rec in train["runs"].items():
            trace = read_archive(z, tag + ".json", rec["trace_sha256"])
            assert [r["step"] for r in trace] == list(range(1, 361))
            assert sum(r["labels"] for r in trace) == rec["effective_labels"]
            assert rec["updates"] == 360
        for seed in seeds:
            records = [train["runs"][a+"-"+str(seed)] for a in ARMS]
            assert len({r["batch_order_sha256"] for r in records}) == 1
            assert len({(r["input_sha256"],r["label_sha256"]) for r in records if r["mode"] == "cited"}) == 1
            assert len({r["effective_labels"] for r in records if r["mode"] != "short"}) == 1
            assert train["runs"]["kd_adapted-"+str(seed)]["teacher_sha256"] == train["runs"]["adapted-teacher"]["weight"]
            assert train["runs"]["kd_official-"+str(seed)]["teacher_sha256"] == plan["official_weights"]["full_sft_768_moe.pth"]
    observations, scores, aliases = {}, {}, {}
    all_models = trained | {"official-teacher", "official-student"}
    assert set(evaluation["reports"]) == {n + "/main" for n in all_models} | {
        n + "/renamed" for n in all_models if n == "adapted-teacher" or n.endswith("-73")}
    with zipfile.ZipFile(folder / "model-reports.zip") as z:
        for key, receipt in evaluation["reports"].items():
            tag, panel = key.split("/")
            report = read_archive(z, tag+"-"+panel+".json.gz", receipt["report"])
            assert report["experiment"]["source_sha256"] == plan["files"]["held-renamed.jsonl" if panel == "renamed" else "held.jsonl"]
            assert report["summary"] == receipt["summary"]
            weights = train["runs"][tag]["weight"] if tag in trained else plan["official_weights"][
                "full_sft_768_moe.pth" if tag == "official-teacher" else "full_sft_768.pth"]
            assert receipt["weight_sha256"] == weights
            obs, res = score_report(panels[panel], report, tag)
            observations[key] = obs
            scores[key] = res
            checks = report["experiment"]["scalar_audit"]
            assert len(checks) == receipt["audited"] and sum(c["same"] for c in checks) == receipt["matched"]
    for tag in sorted(all_models):
        if tag + "/renamed" in observations:
            aliases[tag] = transfer(panels["main"], observations[tag+"/main"], observations[tag+"/renamed"], not tag.startswith("short-"))
    certified = {}
    by_field = {}
    direct = {}
    digests = get("cli-public-digests.json")
    with zipfile.ZipFile(folder / "scalar-witnesses.zip") as z:
        assert len(scalar["checkpoints"]) == 21 and set(scalar["full_cli"]) == {"short-73", "cited-73"}
        for tag, receipt in scalar["checkpoints"].items():
            proof = read_archive(z, tag+"-proof.json.gz", receipt["sha256"])
            assert proof["main_cases_sha256"] == plan["files"]["held.jsonl"] and tag == proof["tag"]
            certified[tag] = certify(panels["main"], observations[tag+"/main"], proof, not tag.startswith("short-"))
            assert certified[tag] == receipt["metrics"]
            by_field[tag] = {}
            for axis, pairmap in proof["pair_proof"].items():
                fields = defaultdict(list)
                for pair, witness in pairmap.items():
                    fields[pair.split("-")[1]].append(witness)
                assert set(map(len, fields.values())) == {12} and len(fields)==5
                by_field[tag][axis] = {field: {"pairs":len(vals), "answer_exact":sum(w["exact"] for w in vals),
                                               "answer_and_sources_exact":sum(w["joint"] for w in vals) if not tag.startswith("short-") else None}
                                       for field,vals in fields.items()}
        for tag, receipt in scalar["full_cli"].items():
            assert receipt["report"] == digests[tag]["original_sha256"]
            report = read_archive(z, tag+"-direct.json", digests[tag]["public_sha256"])
            assert report["summary"] == receipt["summary"] and "save_dir" not in report["settings"]
            direct[tag], metrics = score_report(panels["main"], report, tag)
            for key in AXES:
                assert metrics[key] == certified[tag][key]
            compare = observations[tag+"/main"]
            equal = sum((v["raw"],v["finish"]) == (compare[rid][mode]["raw"],compare[rid][mode]["finish"])
                        for rid, runs in direct[tag].items() for mode, v in runs.items())
            assert equal == receipt["batch_equal"] and receipt["mode_outputs"] == 540
    mechanisms = {}
    with zipfile.ZipFile(folder / "source-interventions.zip") as z:
        assert len(mechanism["models"]) == len(z.namelist()) == 7
        for tag, receipt in mechanism["models"].items():
            data = read_archive(z, tag+".json.gz", receipt["sha256"])
            forced = data["forced"]
            assert len(forced) == 240 and len(data["gold_only"]) == 120
            for name in ("source", "value_true", "value_foil"):
                rows = [v[name] for v in forced.values()]
                assert all(0 <= v["mass"] <= 1.000001 and v["gold_token"] != v["foil_token"] for v in rows)
                assert sum(v["margin"] > 0 for v in rows) == receipt[name]["gold_preferred"]
                assert statistics.median(v["margin"] for v in rows) == receipt[name]["median_margin"]
            differences = [v["value_true"]["margin"] - v["value_foil"]["margin"] for v in forced.values()]
            assert sum(d > 0 for d in differences) == receipt["correct_citation_increases_value_margin"]
            gold = []
            matched = defaultdict(lambda: defaultdict(int))
            lookup = {c["id"]:c for c in panels["main"]}
            for c in panels["main"]:
                if is_full(c):
                    row = data["gold_only"][c["id"]]
                    v = raw_read(c, "ranked", row["raw"], row["finish"], True, forced_docs=c["support_ids"])
                    assert v["exact"] == row["exact"] and v["joint"] == row["joint"] and v["ids"] == row["cited_ids"]
                    gold.append(v)
                    missing = c["id"]+"-missing"
                    if missing in lookup:
                        neg = observations[tag+"/main"][missing]["ranked"]
                        assert len(c["support_ids"]) == len(lookup[missing]["passages"])
                        for group in ("all","join" if "-join-" in c["id"] else "single"):
                            tally=matched[group]
                            tally["pairs"]+=1
                            tally["gold_only_answer_exact"]+=v["exact"]
                            tally["gold_only_refused"]+=v["refuse"]
                            tally["missing_empty_refusal"]+=bool(neg["empty"])
                            tally["both_refused"]+=v["refuse"] and neg["refuse"]
                            tally["gold_only_joint_and_missing_empty_refusal"]+=v["joint"] and bool(neg["empty"])
            assert matched["all"]["pairs"]==60 and matched["single"]["pairs"]==48 and matched["join"]["pairs"]==12
            assert sum(v["exact"] for v in gold) == receipt["gold_only_exact"] and sum(v["joint"] for v in gold) == receipt["gold_only_joint"]
            mechanisms[tag] = {k:v for k,v in receipt.items() if k not in ("weight","sha256")}
            mechanisms[tag]["gold_only_refusals"] = sum(v["refuse"] for v in gold)
            mechanisms[tag]["equal_document_count_pairs"] = {group:dict(count) for group, count in matched.items()}
    example = {}
    for c in panels["main"]:
        if c["id"] == "held-locker-00-q0-w0" or c["id"] == "held-locker-00-q1-w0":
            example[c["id"]] = dict(question=c["question"], passages=c["passages"], answer=c["answers"], sources=c["support_ids"],
                direct_cli={tag:{m:res[c["id"]][m]["raw"] for m in ORDERS} for tag,res in direct.items()})
    cloze_plan = get("cloze-plan.json")
    cloze = get("cloze-results.json")
    assert cloze_plan["code"] == filehash("source_stage.py") and cloze_plan["sha256"] == filehash("cloze.jsonl")
    assert cloze["signature"]["plan"] == filehash("cloze-plan.json") and cloze["signature"]["training"] == filehash("training.json")
    cloze_cases = [json.loads(line) for line in (folder / "cloze.jsonl").read_bytes().splitlines()]
    assert len(cloze_cases) == 256 and len({c["id"] for c in cloze_cases}) == 256
    stage_scores = {}
    with zipfile.ZipFile(folder / "cross-stage-scores.zip") as z:
        assert len(cloze["models"]) == len(z.namelist()) == 18
        for tag, receipt in cloze["models"].items():
            if tag in cloze_plan["pretrain_weights"]:
                assert receipt["weights"] == cloze_plan["pretrain_weights"][tag]
            elif tag in trained:
                assert receipt["weights"] == train["runs"][tag]["weight"]
            else:
                assert receipt["weights"] == plan["official_weights"]["full_sft_768_moe.pth" if tag=="official-teacher" else "full_sft_768.pth"]
            vals = read_archive(z, tag + ".json.gz", receipt["sha256"])
            assert len(vals) == len(cloze_cases)*2
            sensitivity = {}
            for style in ("register", "ledger"):
                margins, first_choices = {}, []
                style_cases = [c for c in cloze_cases if c["style"] == style]
                for c in style_cases:
                    for mode in ORDERS:
                        v = vals[c["id"] + "/" + mode]
                        assert all(v[s]["tokens"] > 0 and v[s]["logp"] <= 0 for s in ("gold","foil"))
                        margins[c["id"], mode] = v["gold"]["logp"] - v["foil"]["logp"]
                        first_choices.append(v["gold"]["first"] > v["gold"]["other_first"])
                scored = receipt["styles"][style]
                assert len(margins) == scored["conditions"] == 256
                assert sum(p > 0 for p in margins.values()) == scored["full_preferred"]
                assert sum(first_choices) == scored["first_preferred"]
                sensitivity[style] = {"conditions_within_0.05_nat":sum(abs(x) <= 0.05 for x in margins.values())}
                for key in ("query_pair", "fact_pair"):
                    pairs = defaultdict(list)
                    for c in style_cases:
                        pairs[c[key]].extend(margins[c["id"],mode] for mode in ORDERS)
                    assert len(pairs) == 64 and set(map(len,pairs.values())) == {4}
                    assert sum(min(d) > 0 for d in pairs.values()) == scored[key+"_strict"]
                    sensitivity[style][key+"_all_above_0.05_nat"] = sum(min(d) > 0.05 for d in pairs.values())
            stage_scores[tag] = {style:dict(stats, sensitivity=sensitivity[style]) for style,stats in receipt["styles"].items()}
    matrix = get("schedule-matrix.json")
    assert matrix["signature"] == dict(script=filehash("cross_schedule.py"), plan=filehash("plan.json"),
                                       training=filehash("training.json"), protocol=filehash("schedule-plan.json"))
    schedule_results = {}
    with zipfile.ZipFile(folder / "schedule-controls.zip") as z:
        assert len(z.namelist()) == 6 and len(matrix["cells"]) == 4
        for tag, cell in matrix["cells"].items():
            steps = read_archive(z,tag+".json",cell["trace_sha256"])
            assert [v["step"] for v in steps] == list(range(1,361)) and sum(v["labels"] for v in steps)==cell["effective_labels"]
            order,fmt = cell["order_seed"],cell["format_seed"]
            assert cell["seed"] == 42 and cell["arm"] == "contrast" and cell["source_critical"] == cell["value_critical"] == 2880
            if order == fmt:
                base = train["runs"]["contrast-"+str(order)]
                assert cell["trace_sha256"]==base["trace_sha256"] and cell["identical_tensors"]==cell["total_tensors"] and cell["matching_trace"]
                assert (cell["input_sha256"],cell["label_sha256"]) == (base["input_sha256"],base["label_sha256"])
                metrics = certified["contrast-"+str(order)]
            else:
                receipt = matrix["native"][tag]
                report = read_archive(z,tag+"-native.json.gz",receipt["sha256"])
                assert receipt["summary"]==report["summary"] and report["settings"]["cases_sha256"] == plan["files"]["held.jsonl"]
                _, res = score_report(panels["main"],report,tag)
                metrics = {"query":res["query"],"facts":res["facts"],"partial":dict(res["partial"],cases=60)}
            schedule_results[tag] = metrics
        assert len({x["row_order_sha256"] for x in matrix["cells"].values()}) == 2
        assert len({x["render_by_epoch_row_sha256"] for x in matrix["cells"].values()}) == 2
        for seed in (42,73):
            assert len({x["row_order_sha256"] for x in matrix["cells"].values() if x["order_seed"]==seed}) == 1
            assert len({x["render_by_epoch_row_sha256"] for x in matrix["cells"].values() if x["format_seed"]==seed}) == 1
    return dict(models=27,panels=36,condition_outputs=36*180*3,per_panel=scores,scalar=certified,cross_stage=stage_scores,
                schedule_interventions=schedule_results,scalar_by_field=by_field,training_document_counts=dict(doc_counts),
                primary=[judge(certified,a,b,seeds) for a,b in (("cited","wrong_source"),("kd_adapted","kd_official"))],
                alias_transfer=aliases,interventions=mechanisms,example=example,
                scalar_witness_observations=sum(v["actual_scalar_checks"] for v in scalar["checkpoints"].values()),
                scalar_witness_batch_agreements=sum(v["scalar_equal_to_batch"] for v in scalar["checkpoints"].values()),
                sampled_scalar_outputs=sum(r["audited"] for r in evaluation["reports"].values()),
                sampled_scalar_batch_agreements=sum(r["matched"] for r in evaluation["reports"].values()),
                full_cli_matches={k:v["batch_equal"] for k,v in scalar["full_cli"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write outcomes.json after all source checks")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    scores = main(folder)
    path = folder / "outcomes.json"
    if args.write:
        path.write_bytes((json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    else:
        assert json.loads(path.read_bytes()) == scores
    print("Verified", scores["condition_outputs"], "model outputs,", scores["scalar_witness_observations"],
          "scalar witnesses and", len(scores["interventions"]), "source interventions", scores["primary"])
