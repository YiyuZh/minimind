"""Independently score raw model generations and compare all published native metrics."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
import zipfile

from real_train import read, save, sha

HERE = Path(__file__).resolve().parent
ORDERS = ("ranked","reversed","without_support")


def norm(text):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("empty or non-string")
    return unicodedata.normalize("NFC",text.strip())


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def score(row, order, generation):
    docs = row["passages"]
    labels = {chr(65+i):p["id"] for i,p in enumerate(docs)}
    mapping = row.get("answer_support_sets")
    linked = mapping is not None
    if not linked:
        mapping = {v:[row["support_ids"]] for v in row["answers"]}
    mapping = {norm(v):{frozenset(g) for g in groups} for v,groups in mapping.items()}
    all_groups = set.union(*mapping.values())
    all_sources = set().union(*all_groups)
    shown_docs = docs if order=="ranked" else docs[::-1] if order=="reversed" else [p for p in docs if p["id"] not in all_sources]
    shown = [p["id"] for p in shown_docs]
    assert shown == generation["displayed"] and 0 <= generation["output_tokens"] <= 48 and generation["input_tokens"]>0
    sufficient = any(g.issubset(shown) for g in all_groups)
    answer,ids = "",[]
    if generation["finish"]=="length":
        status = "length"
    else:
        raw = generation["raw"].strip()
        if raw.startswith("<think>"):
            _,marker,rest = raw.partition("</think>")
            raw = rest.strip() if marker else ""
        try:
            parsed = json.loads(raw,object_pairs_hook=unique)
            if not isinstance(parsed,dict) or not isinstance(parsed["sources"],list):
                raise ValueError("bad structure")
            value = norm(parsed["answer"])
            output_ids = [norm(v) for v in parsed["sources"]]
            if len(set(output_ids)) != len(output_ids):
                raise ValueError("duplicate citation")
            answer,ids,status = value,output_ids,"valid"
        except (KeyError,TypeError,ValueError,RecursionError):
            status = "invalid"
    visible = {k:v for k,v in labels.items() if v in shown}
    resolved = [visible[i] for i in ids if i in visible]
    unknown = sorted(i for i in ids if i not in visible)
    ref = frozenset(resolved)
    exact = status=="valid" and answer in mapping
    refusal = status=="valid" and answer==row["abstain"]
    cited = status=="valid" and not unknown and ref in all_groups
    joint = exact and not unknown and ref in mapping.get(answer,set())
    supported = exact and any(g.issubset(shown) for g in mapping[answer])
    empty = refusal and not ids
    expected = dict(exact_answer=exact,abstained=refusal,citation_status=status,cited_source_ids=resolved,unknown_source_ids=unknown,
                    citations_exact=cited,answer_and_sources_exact=joint,empty_source_abstention=empty,cited_labels=ids)
    if linked:
        expected["answer_supported_by_passages"] = supported
    assert expected == generation["native"],(row["id"],order,expected,generation["native"])
    copy = bool(answer) and not refusal and any(answer in unicodedata.normalize("NFC",doc["text"]) for doc in shown_docs)
    return dict(valid=status=="valid",length=status=="length",sufficient=sufficient,exact=exact,cited=cited,joint=joint,
                unknown=bool(unknown),crossed=exact and cited and not joint,empty=empty,refusal=refusal,copied=copy,
                nonrefusing=status=="valid" and not refusal,first_label=ids==["A"],value=answer,labels=ids)


def tally(results):
    return {k:sum(o[k] for o in results) for k in ("valid","length","sufficient","exact","cited","joint","unknown","crossed",
                                                     "empty","refusal","copied","nonrefusing","first_label")}


def metrics(cases, raw, model, plan, retained):
    observed = {r["id"]:{mode:score(r,mode,raw[r["id"]][mode]) for mode in ORDERS} for r in cases}
    assert set(observed)==set(raw)
    checked = set(plan["reviewed_ids"])
    held = [q for q,_,_ in plan["held"]["questions"]]
    full = plan["external_full_ids"]
    output = {"held":{},"whole":{},"reviewed":{}}
    for subset,ids in (("whole",full),("reviewed",sorted(checked))):
        for order in ORDERS:
            selected = [observed[q][order] for q in ids]
            output[subset][order] = dict(cases=len(ids),**tally(selected),
                empty_when_missing=sum(o["empty"] and not o["sufficient"] for o in selected))
    paired = Counter()
    reviewed_pairs = Counter()
    by_rank = {rank:Counter() for rank in (1,2,3)}
    for q,_,rank in plan["held"]["questions"]:
        a,b = ([observed[q+"-"+s][order] for order in ORDERS[:2]] for s in ("yes","missing"))
        assert all(o["sufficient"] for o in a) and not any(o["sufficient"] for o in b)
        ok = all(r["joint"] for r in a)
        refusals = all(r["empty"] for r in b)
        bits = dict(pairs=1,complete_pair=ok and refusals,joint_positive=ok,empty_missing=refusals,
                    exact_positive=all(r["exact"] for r in a),cited_positive=all(r["cited"] for r in a),
                    refused_positive=all(r["empty"] for r in a))
        paired.update(bits)
        if q in retained:
            reviewed_pairs.update(bits)
        by_rank[rank].update(bits)
    output["held"]["pairs"] = dict(paired)
    output["held"]["reviewed_subset"] = dict(reviewed_pairs)
    output["held"]["by_gold_rank"] = {str(k):dict(v) for k,v in by_rank.items()}
    for mode in ORDERS:
        for suffix in ("yes","missing"):
            output["held"].setdefault(mode,{})[suffix] = tally([observed[q+"-"+suffix][mode] for q in held])
        all_order = [v[mode] for v in observed.values()]
        native = model["summary"]["citations"][mode]
        expected = dict(conditions=len(cases),valid_json_response=sum(o["valid"] for o in all_order),
            length_limited=sum(o["length"] for o in all_order),cited_unseen_source=sum(o["unknown"] for o in all_order),
            complete_evidence=sum(o["sufficient"] for o in all_order),insufficient_evidence=sum(not o["sufficient"] for o in all_order),
            exact_sources=sum(o["cited"] and o["sufficient"] for o in all_order),answer_and_sources_exact=sum(o["joint"] for o in all_order),
            exact_answer_wrong_sources=sum(o["sufficient"] and o["exact"] and not o["joint"] for o in all_order),
            abstained_with_empty_sources=sum(not o["sufficient"] and o["empty"] for o in all_order),
            crossed_answer_and_sources=sum(o["crossed"] for o in all_order))
        assert expected==native,(mode,expected,native)
    native_pairs = model["summary"]["sufficiency"]["by_passage_count"]["3"]
    assert paired["pairs"]==native_pairs["pairs"]==48
    assert paired["complete_pair"]==native_pairs["grounded_answer_and_empty_refusal"]
    assert native_pairs["sufficient_answered"]==paired["exact_positive"]
    return output


def contrast(models, seeds, control, measure="pairs"):
    values = []
    for seed in seeds:
        before = models[f"{control}-{seed}"]["held"][measure]
        after = models[f"kd_adapted-{seed}"]["held"][measure]
        values.append(dict(seed=seed,before=before["complete_pair"],after=after["complete_pair"],
                     pairs=after["complete_pair"]-before["complete_pair"],
                     joint_positive=after["joint_positive"]-before["joint_positive"],
                     empty_missing=after["empty_missing"]-before["empty_missing"]))
    passed = (sum(v["pairs"]>=4 for v in values)>=2 and all(v["pairs"]>=0 and v["joint_positive"]>=-4 and
                                                               v["empty_missing"]>=-4 for v in values))
    return dict(seeds=values,passed=passed)


def verify_source_choice(artifacts, train, plan):
    results = read(artifacts/"source-choice.json")
    assert results["script_sha256"]==sha(artifacts/"source_choice.py") and set(results["models"])==set(train["runs"])
    empty = results["empty_token_id"]
    allowed = {empty,*results["nonempty_token_ids"]}
    summary = {}
    for tag,r in results["models"].items():
        assert r["weight"]==train["runs"][tag]["weight"]
        b = Counter()
        for q,_,_ in plan["held"]["questions"]:
            a,n = (r["cases"][q+"-"+k] for k in ("yes","missing"))
            diffs,correct = [],[]
            for order in ORDERS[:2]:
                yes,no = a[order],n[order]
                diffs.append(yes["margin"]>no["margin"])
                correct.append(yes["margin"]>0 and no["margin"]<0)
                b["citing_preferred_yes"] += yes["margin"]>0
                b["citing_preferred_missing"] += no["margin"]>0
                for z in (yes,no):
                    actual=z["observed_token"]
                    assert actual is None or actual in allowed
                    b.update(observations=1,canonical_observed=actual is not None,observed_empty=actual==empty,
                             matches_greedy_replay=actual is not None and actual==z["conditional_top"])
            b["positive_above_missing_both"] += all(diffs)
            b["correct_branch_both_orders"] += all(correct)
        assert dict(b)==r["counts"],(tag,b,r["counts"])
        summary[tag]=dict(b)
    return summary


def pretraining_transfer(artifacts):
    plan = read(artifacts/"pretrain-corpus-plan.json")
    result = read(artifacts/"pretrain-corpus.json")
    assert result["plan_sha256"] == sha(artifacts/"pretrain-corpus-plan.json")
    assert len({p["article"] for p in plan["rows"]}) == 128
    facts = {}
    with zipfile.ZipFile(artifacts/"pretrain-native.zip") as archive:
        assert archive.testzip() is None
        for tag,record in result["models"].items():
            raw = archive.read(tag+".json")
            assert hashlib.sha256(raw).hexdigest() == record["raw_sha256"]
            data = json.loads(raw)
            assert data["prefixes"] == record["prefixes"] and data["natural_end"]["documents"] == 0
            assert record["weight"] == plan["weights"][tag]
            by_position = {}
            for v in data["prefixes"]:
                assert v["gold_tokens"] == v["documents"]*plan["horizon"] == 2048
                assert sum(v["first_eos_by_step"]) == v["early_eos"]
                by_position[str(v["prefix_tokens"])] = dict(early_eos=v["early_eos"],mean_gold_nll=v["mean_gold_nll"])
            facts[tag] = by_position
    assert set(facts) == set(plan["weights"])
    return facts


def main(inputs, artifacts=HERE):
    plan = read(artifacts/"plan.json")
    assert read(inputs/"plan.json")==plan
    assert all(sha(inputs/n)==h for n,h in plan["files"].items())
    cases = [json.loads(line) for name in ("held.jsonl","full.jsonl") for line in (inputs/name).read_bytes().splitlines()]
    manifest = read(artifacts/"evaluation.json")
    train = read(artifacts/"training.json")
    assert sha(artifacts/"training.json")==manifest["signature"]["training_sha256"]
    source = read(artifacts/"source-labels.json")
    assert all(info["source_labels_sha256"]==sha(artifacts/"source-labels.json") for info in manifest["models"].values())
    for row in cases:
        assert source[row["id"]]["labels"]=={chr(65+i):p["id"] for i,p in enumerate(row["passages"])}
        assert source[row["id"]]["answers"] == list(row["answer_support_sets"] if "answer_support_sets" in row else row["answers"])
    old = read(HERE.parent/"retrieval_labels/corpus-generations.json")
    review = read(artifacts/"held-review.json")
    assert set(review["reviewed_ids"])=={q for q,_,_ in plan["held"]["questions"]} and review["held_sha256"]==plan["files"]["held.jsonl"]
    retained = set(review["retained_ids"])
    assert retained==set(review["reviewed_ids"])-set(review["excluded"])
    comparisons, models = {},{}
    previous = {"released-dense":"released-local","synthetic-student":"student-local"}
    with zipfile.ZipFile(artifacts/"generations.zip") as archive:
        assert archive.testzip() is None
        for tag,receipt in manifest["models"].items():
            data = archive.read(tag+".json")
            assert hashlib.sha256(data).hexdigest()==receipt["raw_sha256"]
            raw = json.loads(data)
            models[tag] = metrics(cases,raw,receipt,plan,retained)
            if tag in previous:
                same = Counter()
                for q in plan["previous_sample_ids"]:
                    for order in ORDERS:
                        a = old[previous[tag]][q][order]
                        b = raw[q][order]
                        if order in ORDERS[:2]:
                            assert a["prompt_sha256"] == b["prompt_sha256"]
                        same["compared"] += 1
                        if a["prompt_sha256"] == b["prompt_sha256"]:
                            same["same_prompt"] += 1
                            same["identical_generation"] += all(a[k]==b[k] for k in ("raw","finish","input_tokens","output_tokens"))
                comparisons[tag] = dict(same)
    assert len(models)==13
    with zipfile.ZipFile(artifacts/"training-traces.zip") as archive:
        for tag,receipt in train["runs"].items():
            raw_trace = archive.read(tag+".json")
            assert hashlib.sha256(raw_trace).hexdigest()==receipt["trace_sha256"]
            trace = json.loads(raw_trace)
            assert len(trace)==receipt["updates"]==plan["fit"]["updates"]
            assert sum(s["labels"] for s in trace)==receipt["effective_labels"]
    for seed in plan["seeds"]:
        blocks = [train["runs"][f"{arm}-{seed}"] for arm in ("ce","kd_official","kd_adapted")]
        assert all(len({v[key] for v in blocks})==1 for key in ("batch_order_sha256","input_sha256","label_sha256","effective_labels"))
        assert blocks[2]["teacher_sha256"]==train["runs"]["adapted-teacher"]["weight"]
    gates = {key:contrast(models,plan["seeds"],key) for key in ("ce","kd_official")}
    return dict(registration=manifest["signature"]["plan_sha256"],models=models,gates=gates,
                reviewed_pair_deltas={k:contrast(models,plan["seeds"],k,"reviewed_subset")["seeds"] for k in gates},
                previous_cli_replays=comparisons,pretraining_transfer=pretraining_transfer(artifacts),source_choice=verify_source_choice(artifacts,train,plan))


if __name__ == "__main__":
    destination = Path(sys.argv[2]) if len(sys.argv)>2 else HERE
    result = main(Path(sys.argv[1]),destination)
    output = destination/"outcomes.json"
    if output.exists():
        assert read(output)==result
    else:
        save(output,result)
    print(json.dumps({"gates":result["gates"],"previous":result["previous_cli_replays"]},ensure_ascii=False))
