"""Freeze matched distillation inputs and independent two-axis retrieval questions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT))
from teacher_retrieval_cases import DEV, FIELDS, TEST, TRAIN, heldout, make_units, variants, write_jsonl

FRESH = ["棠渡", "梨汀", "槿溪", "栎坪"]
SEEDS = [42, 73, 107]
ARMS = ["ce", "native", "aligned", "reversed", "reference", "wrong_reference"]
TRAINER = "7b6a6be0b44bcd5f3ec2dc30709c99502c46042f"
BASE_EVAL = "f63c77ae11e4d43ac627477ed51d5ad00ad9f411"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    temp.replace(path)


def make_plan(out, retrieval):
    sys.path.insert(0, str(retrieval))
    from scripts.eval_retrieval import DEFAULT_INSTRUCTION, make_messages
    previous = json.loads((PARENT / "teacher_selection_observations.json").read_bytes())
    offered = {u["id"]: u for u in make_units("train", TRAIN)}
    selected = [offered[previous["strata"][k]["ranked"]] for k in sorted(previous["strata"])]
    assert len(selected) == 20
    out.mkdir(parents=True, exist_ok=True)
    examples, metadata = [], []
    for unit in selected:
        for side, world, order, case, docs, gold in variants(unit):
            chat = make_messages(case, docs, DEFAULT_INSTRUCTION) + [{"role": "assistant", "content": gold}]
            alternatives = FIELDS[unit["kind"]][1][unit["value_id"]]
            foil = alternatives[1 - (side ^ world)] if order != 2 else None
            metadata.append(dict(unit=unit["id"], kind=unit["kind"], side=side, world=world, order=order, gold=gold, foil=foil))
            examples.append({"conversations": chat})
    assert len(examples) == 200 and sum(r["foil"] is not None for r in metadata) == 160
    inputs = {"train.jsonl": write_jsonl(out / "train.jsonl", examples),
              "train-meta.jsonl": write_jsonl(out / "train-meta.jsonl", metadata)}
    assert inputs["train.jsonl"] == previous["signature"]["training_inputs"]["ranked"]
    assert not set(FRESH).intersection(TRAIN + DEV + TEST)
    units = make_units("test", FRESH)
    for i, unit in enumerate(units):
        j, index = divmod(i, len(FRESH))
        unit.update(id=f"binding-{unit['kind']}-{index}", value_id=(j+index+1)%4, layout=(j+index)%2, phrase=(j+index//2)%2)
    cases = heldout(units)
    for c in cases:
        if "pair_id" in c:
            uid, question, world = c["id"].rsplit("-", 2)
            c["query_pair_id"] = f"{uid}-{world}"
    assert len(cases) == 96 and len({c["query_pair_id"] for c in cases if "query_pair_id" in c}) == 40
    inputs["held.jsonl"] = write_jsonl(out / "held.jsonl", cases)
    plan = {"previous_evidence": "0ff3fdd74135ec2d3cd66bfa30c7fbf83bfd5279", "trainer": TRAINER, "reference_retrieval": BASE_EVAL,
            "plan_code_sha256": sha(Path(__file__)), "inputs": inputs, "official_weights": previous["signature"]["official_weights"],
            "training": {"seeds": SEEDS, "arms": ARMS, "updates": 40, "batch": 5, "length": 192, "epochs": 1, "temperature": 1.5,
                         "initial_learning_rate": 0.00002, "native_alpha": 0.5, "ce_alpha": 1, "mixed_precision": "bfloat16 student; native FP32 teacher"},
            "intervention": "Keep all examples, native CE targets, optimizer steps and all other teacher positions identical. On the 160 supported records find the first different tokenizer ID of the gold and competing entity answers (including EOS if one is a prefix). The conditional next-token prefix is identical up to this position. At this one label assign the larger of the two native teacher logits to gold (aligned) or to the other answer (reversed). Permuting these two logits preserves the probability mass of the pair and the full teacher entropy. Two positive controls place probability .9/.1 exclusively on gold/foil or foil/gold at this same position. No intervention at any of the 40 missing-evidence rows.",
            "native_controls": "Plain CE and native temperature-scaled full-label KL. Reproduce previous ranked-cohort native and CE parameter tensors for seeds 42 and 73; compare the 3rd seed to a direct native baseline by loss/weights when feasible. Verify minibatch IDs, renderings and actual labels match across arms within seed.",
            "held": "Four new site names, five fields including a two-source join, four balanced value pairs per field. 80 answerable rows, 40 changed-query and 40 changed-fact pairs, plus 16 missing-one-source rows. Same two retrieved passages and two orderings for every complete pair. All weights and cases kept; no held score selects treatment or checkpoint.",
            "primary": "Compare aligned to native on generated-exact query pairs in BOTH passage orders, out of 40, reported at each seed. Consider an alignment gain supported in this panel if at least two seeds improve by >=2 pairs, no seed regresses, and same-fact-change pairs plus incomplete-row abstentions each decline by <=2 in each seed. Also report every arm including deliberately reversed and fixed-mass supervision; do not count increased log odds alone as a generated success.",
            "diagnostics": "Count same emitted answer across changed query, evidence, order, complete short answers, incomplete refusals and exact eight-condition sites. Report signed complete-answer margins, first-divergent teacher gold/foil mass and sign at T=1.5, native student-vs-teacher margin derivative and predicted aligned vs reversed difference. No context claim from a one-token statistic.",
            "limits": "Synthetic lookup task, four new site names, one official teacher/student pair, three seeds, one 40-step schedule, 48-token greedy cap, short-answer exact match. Oracle controls use the known answer and a known distractor; this is a causal diagnostic, not a general-purpose teacher."}
    save(out / "plan.json", plan)
    print("frozen", sha(out / "plan.json"), inputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("retrieval", type=Path)
    args = cli.parse_args()
    make_plan(args.out.resolve(), args.retrieval.resolve())
