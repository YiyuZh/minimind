"""Freeze the identifier-coverage experiment and external-ID panels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_sufficiency"))
import sufficiency_plan as prior

FRESH = "澄渡 霁埭 菱埠 迭汀 椿塘 砾园".split()
BANDS = ("ABCDE", "FGHIJ", "KLMNO", "PQRST")
PANELS = ("standard", "expanded", "novel", "opaque")
PRIOR_PLAN = "45fdc309506085ade221b01c94b96bc3a6b78e553a6f21cae98f84d1d15a1581"
SEEDS = prior.SEEDS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rename(case, names):
    copy_case = dict(case)
    copy_case["passages"] = [{"id": names[d["id"]], "text": d["text"]} for d in case["passages"]]
    copy_case["support_ids"] = sorted(names[s] for s in case["support_ids"])
    return copy_case


def training_rows(epoch):
    old = prior.train_rows("balanced_rekey", epoch)
    wide = []
    for r in old:
        _, field, site, world = r["block"].split("-")
        band = BANDS[(int(site) + list(prior.FIELDS).index(field) + int(world[1:])*2 + epoch) % 4]
        mapping = dict(zip("ABCDE", band, strict=True))
        c = rename(r["case"], mapping)
        target = json.loads(r["label"])
        target["sources"] = [mapping[k] for k in target["sources"]]
        label = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
        assert target["sources"] == (c["support_ids"] if r["complete"] else [])
        assert c["answers"] == r["case"]["answers"] and c["question"] == r["case"]["question"]
        wide.append(dict(r, case=c, label=label))
    return old, wide


def held_rows():
    assert not set(FRESH).intersection(prior.TRAIN + prior.HELD)
    original = prior.HELD
    try:
        prior.HELD = FRESH
        native = prior.held_rows("main")
    finally:
        prior.HELD = original
    out = {}
    for panel in PANELS:
        rows = []
        for c in native:
            scope = "-".join(c["id"].split("-")[:3])
            if panel == "opaque":
                ids = ["records/" + digest((scope + "/" + x).encode())[:12] for x in "ABCDE"]
            else:
                ids = {"standard": "ABCDE", "expanded": "FGHIJ", "novel": "UVWXY"}[panel]
            rows.append(rename(c, dict(zip("ABCDE", ids, strict=True))))
        assert len(rows) == 240 and sum(len(c["passages"]) == 1 for c in rows) == 96
        out[panel] = rows
    return out


def freeze(folder, baseline_plan):
    folder.mkdir(exist_ok=True, parents=True)
    assert prior.sha(baseline_plan) == PRIOR_PLAN
    oldplan = json.loads(baseline_plan.read_bytes())
    train = []
    for epoch in range(3):
        narrow, wide = training_rows(epoch)
        assert digest(b"".join(map(prior.encode,narrow))) == oldplan["train"]["balanced_rekey"][epoch]["sha256"]
        targets = Counter(v for r in wide for v in json.loads(r["label"])["sources"])
        assert set(targets) == set("ABCDEFGHIJKLMNOPQRST")
        train.append({"rows":len(wide),"sha256":digest(b"".join(map(prior.encode,wide))),"source_targets":dict(sorted(targets.items()))})
    files = {}
    for name,rows in held_rows().items():
        variants = [("held-"+name+".jsonl",rows)]
        if name in ("opaque","novel"):
            variants.append(("cli-"+name+".jsonl",[r for r in rows if r["id"].split("-")[2] in ("00","03")]))
        for filename,subset in variants:
            path = folder / filename
            path.write_bytes(b"".join(map(prior.encode, subset)))
            files[filename] = prior.sha(path)
    result = dict(generator=prior.sha(Path(__file__)), baseline_plan=PRIOR_PLAN, old_generator=oldplan["generator"],
                  fit=oldplan["fit"], seeds=SEEDS, sites=FRESH, bands=BANDS, train=train, files=files,
                  design="Matched dense CE and same-teacher KD at seeds 42, 73 and 107. Retain the 24 training stems, target/refusal balance, 360 native updates, optimizer, block order, empty-thought choices and known trained teacher. Only the source labels change, from A-E to four disjoint alphabets ending at T. Check each native input length, the loss mask and every replaced input/target position against the original. Replay the original KD-73 tensors and trace.",
                  test="Six new stems, 48 complete/insufficient single-record pairs, 60 two-record pairs and 12 three-record pairs. Use all 240 rows on native U-Y for all 12 original and new students. All 12 also see the 96 one-record rows with A-E and F-J. On the six KD students, compare the 240 rows with opaque database keys to the same records with local A, B, ... labels determined by original rank. Local prompts must be identical under every external naming scheme. Keep labels stable under reverse and withdrawal, and decode only labels on the currently visible documents.",
                  primary="Register separately for CE and KD: on raw U-Y, require expanded training to improve grounded-answer-plus-empty-refusal in at least two paired seeds by >=8/48, no negative change, and <=4 fewer correct missing-row empty refusals in each seed. Apply the same rule to raw opaque keys vs prompt-local aliases on the three original KD checkpoints. Values and sources both count. Report all seeds even when the rule fails.",
                  secondary="Report raw value accuracy, unknown citations, correct empty refusals, identical-record query switches, multi-record exact value and selected sources under both orders, codebook transfer F-J, and the first source token probabilities conditional on the correct JSON opening. Keep one-record decoding scalar for every primary case. Multi-record choice requires actual generated sources. Separately measure the source baseline obtained by naming the first displayed document with the model's value. Local labels change presentation; they do not update weights or retrieve documents.")
    prior.save(folder/"plan.json", result)
    print("Frozen", prior.sha(folder/"plan.json"), files)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]), Path(sys.argv[2]))
