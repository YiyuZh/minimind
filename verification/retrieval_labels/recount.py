"""Verify frozen fixtures, native trace controls and results using only the Python standard library."""
import argparse
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from label_plan import PANELS, SEEDS, digest, freeze, prior
from score_labels import MODES, observe, score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "retrieval_sufficiency"
SOURCE = HERE.parent / "retrieval_source"


def read(p):
    return json.loads(p.read_bytes())


def archived(z, name, expected):
    import gzip
    data = z.read(name)
    assert digest(data) == expected, name
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def read_cases(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def verify_training():
    plan = read(HERE/"plan.json")
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        dest = Path(tmp)
        freeze(dest, BASE/"plan.json")
        assert (dest/"plan.json").read_bytes() == (HERE/"plan.json").read_bytes()
        for name,hashval in plan["files"].items():
            assert prior.sha(HERE/name) == prior.sha(dest/name) == hashval
    base = read(BASE/"training.json")
    training = read(HERE/"training.json")
    s = training["signature"]
    assert s == dict(plan=prior.sha(HERE/"plan.json"), layout=prior.sha(HERE/"layout.json"),
                     baseline=prior.sha(BASE/"training.json"), driver=prior.sha(HERE/"label_train.py"),
                     teacher=base["runs"]["teacher-balanced"]["weight"], helper=prior.sha(SOURCE/"source_train.py"), native=prior.TRAINER)
    layout = read(HERE/"layout.json")
    assert layout["matched_native_rows"] == 5760 and 0 < layout["changed_target_ids"] < layout["changed_input_ids"]
    assert len(training["fits"]) == 7
    with ZipFile(HERE/"training-traces.zip") as new, ZipFile(BASE/"retrieval-traces.zip") as old:
        assert set(new.namelist()) == {tag+".json" for tag in training["fits"]}
        for tag, cell in training["fits"].items():
            name = cell["control"]
            ctrl = base["runs"][name]
            trace = archived(new,tag+".json",cell["trace_sha256"])
            back = archived(old,name+".json",ctrl["trace_sha256"])
            for k in ("batch_order_sha256","updates","effective_labels","parameters","arm","seed"):
                assert cell[k] == ctrl[k]
            if "kd" in tag:
                assert cell["teacher_sha256"] == ctrl["teacher_sha256"] == s["teacher"]
            for field in ("labels","step","lr"):
                assert [r[field] for r in trace] == [r[field] for r in back]
            assert len(trace) == cell["updates"] == 360
            assert sum(r["labels"] for r in trace) == cell["effective_labels"]
            if tag.startswith("replay"):
                assert cell["bitwise_equal_tensors"] == 91 and trace == back
                for k in ("input_sha256","label_sha256","trace_sha256"):
                    assert cell[k] == ctrl[k]
            else:
                assert all(cell[k] != ctrl[k] for k in ("input_sha256","label_sha256"))
    return base, training


def previous_error():
    registry = read(BASE/"evaluation.json")["panels"]
    counts = Counter()
    with ZipFile(BASE/"retrieval-reports.zip") as z:
        datasets = []
        for panel in ("main","new_ids"):
            key = "kd_balanced-73/"+panel
            cases = read_cases(BASE/("held-"+panel+".jsonl"))
            raw = archived(z,key.replace("/","-")+".json.gz",registry[key]["sha256"])["cases"]
            datasets.append(list(zip(cases,raw,strict=True)))
        example = None
        for (a,ra),(b,rb) in zip(*datasets,strict=True):
            if len(a["passages"])!=1 or a["passages"][0]["id"] not in a["support_ids"]:
                continue
            assert a["id"] == b["id"] and a["answers"] == b["answers"] and a["question"] == b["question"]
            x,y = observe(a,ra,"ranked",False), observe(b,rb,"ranked",False)
            counts.update({"cases":1,"original_value":x["exact"],"renamed_value":y["exact"],"original_joint":x["joint"],
                           "renamed_joint":y["joint"],"renamed_cites_A_E":bool(y["unknown"]) and set(y["unknown"])<=set("ABCDE")})
            if example is None:
                example = dict(question=b["question"],passages=b["passages"],raw=y["raw"])
    assert counts["cases"] == 48
    return {"counts":dict(counts),"example":example}


def decision(before, after):
    changes = []
    for seed in SEEDS:
        x,y = (block[seed]["bins"]["1"] for block in (before,after))
        metric = "grounded_answer_and_empty_refusal"
        values = (x[metric],y[metric],x["empty_on_missing"],y["empty_on_missing"])
        changes.append(dict(seed=seed, before=values[0], after=values[1], gain=values[1]-values[0],
                            empty_before=values[2], empty_after=values[3], empty_delta=values[3]-values[2]))
    return {"seeds":changes,"pass":sum(v["gain"]>=8 for v in changes)>=2 and all(v["gain"]>=0 and v["empty_delta"]>=-4 for v in changes)}


def main():
    baseline, fits = verify_training()
    plan = read(HERE/"plan.json")
    evidence = read(HERE/"evaluation.json")
    s = evidence["signature"]
    assert s["driver"] == prior.sha(HERE/"label_eval.py") and s["helper"] == prior.sha(SOURCE/"source_eval.py")
    assert s["plan"] == prior.sha(HERE/"plan.json") and s["training"] == prior.sha(HERE/"training.json")
    expected = {f"{family}-{obj}-{seed}/{panel}" for seed in SEEDS for family in ("original","wide")
                for obj in ("ce","kd") for panel in (("standard","expanded","novel") if obj=="ce" else (*PANELS,"local"))}
    assert set(evidence["panels"]) == expected and len(expected)==48
    assert set(evidence["local_prompt_sha256"]) == set(PANELS) and len(set(evidence["local_prompt_sha256"].values()))==1
    fixtures = {p:read_cases(HERE/("held-"+p+".jsonl")) for p in PANELS}
    details = {}
    replays = {}
    conditions = 0
    with ZipFile(HERE/"model-reports.zip") as reports, ZipFile(HERE/"native-replays.zip") as direct:
        assert set(reports.namelist()) == {k.replace("/","-")+".json.gz" for k in expected}
        assert set(evidence["direct"]) == {"original-kd-73/opaque","original-kd-73/local","wide-kd-73/novel"}
        assert set(direct.namelist()) == {k.replace("/","-")+".json.gz" for k in evidence["direct"]}
        for key in sorted(expected):
            tag,panel = key.split("/")
            family,obj,seed = tag.split("-")
            filepanel = "opaque" if panel == "local" else panel
            cases = fixtures[filepanel]
            if panel in ("standard","expanded"):
                cases = [c for c in cases if len(c["passages"])==1]
            rec = evidence["panels"][key]
            base_name = ("balanced_rekey-" if obj=="ce" else "kd_balanced-")+seed
            parent = baseline["runs"][base_name] if family=="original" else fits["fits"][tag]
            assert rec["weight"] == parent["weight"] and rec["cases"] == len(cases)
            fname = key.replace("/","-")+".json.gz"
            raw = archived(reports,fname,rec["sha256"])
            study = raw["study"]
            assert study["model"] == tag and study["source_cases_sha256"] == rec["source"] == plan["files"]["held-"+filepanel+".jsonl"]
            details[key] = score(cases,raw,panel)
            assert all(details[key]["bins"]["1"][k]==v for k,v in rec["one"].items())
            conditions += len(cases)*3
            if key in evidence["direct"]:
                dr = evidence["direct"][key]
                assert dr["batch_report"] == rec["sha256"]
                cli = archived(direct,fname,dr["sha256"])
                fixture = dr["fixture"]
                assert cli["settings"]["cases_sha256"] == plan["files"][fixture]
                subset = read_cases(HERE/fixture)
                assert len(subset) == 80 and (cli["settings"].get("retrieval_citation_labels")=="local") == (panel=="local")
                score(subset,cli,panel,audited=False)
                by_id = {row["id"]:row for row in raw["cases"]}
                same = Counter()
                for row in cli["cases"]:
                    for mode in MODES:
                        v = row["runs"][mode]
                        w = by_id[row["id"]]["runs"][mode]
                        equal = (v["raw"],v["finish"]) == (w["raw"],w["finish"])
                        if len(row["passages"])==1 and mode!="without_support":assert equal
                        same[mode] += equal
                assert same == dr["matching"]
                replays[key] = dict(same)
    assert conditions == 24192
    def pick(family,obj,panel):
        return {seed:details[f"{family}-{obj}-{seed}/{panel}"] for seed in SEEDS}
    gates = {obj:decision(pick("original",obj,"novel"),pick("wide",obj,"novel")) for obj in ("ce","kd")}
    gates["local"] = decision(pick("original","kd","opaque"),pick("original","kd","local"))
    return {"native":s["native"],"previous_single_record_diagnosis":previous_error(),"conditions":conditions,
            "scalar_comparisons":sum(v["scalar_comparisons"] for v in details.values()),"scalar_primary":96*len(details),
            "batch_differences":sum(v["batch_differences"] for v in details.values()),
            "primary_batch_differences":sum(v["primary_batch_differences"] for v in details.values()),
            "direct":replays,"gates":gates,"panels":details}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--write",type=Path,help="write the independently reconstructed outcomes to this file")
    opt = args.parse_args()
    out = main()
    if opt.write:
        prior.save(opt.write,out)
    else:
        assert read(HERE/"outcomes.json") == out
    print(json.dumps({k:v for k,v in out.items() if k!="panels"},ensure_ascii=False,indent=2))
