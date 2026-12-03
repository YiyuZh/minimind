"""Select and replay sentence-level two-premise questions from the pinned HotpotQA validation file."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
TOPIC = re.compile(
    r"\b(actor|actress|film|films|movie|movies|director|directed|album|band|novel|author|book|song|singer|music|musician|composer|opera|theater|theatre|playwright|television|series|sitcom|drama|football|basketball|soccer|baseball|hockey|rugby|tennis|cricket|stadium|olympic|sports|architect|painting|painted|museum)s?\b",
    re.I,
)
WORDS = re.compile(r"[a-z0-9]+")
STOP = set(
    "the a an in on at of to for and by as from is was with or who which what did has are that this his her it were when where other their".split()
)
VIEWS = {
    "both": ("bridge", "value", 0),
    "both_other": ("bridge", "value", 1),
    "answer_only": (1, "value", 0),
    "bridge_only": ("bridge", 2, 0),
    "neither": (1, 2, 0),
}


def hash_key(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def write_rows(path, rows):
    path.write_bytes(
        b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            for row in rows
        )
    )


def source(title, index, sentence):
    return {
        "title": title,
        "sentence_index": index,
        "text": title + " — " + sentence.strip(),
    }


def contains(answer, text):
    return re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text, re.I) is not None


def gold_sentences(row):
    ctx = dict(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
    refs = list(
        zip(
            row["supporting_facts"]["title"],
            row["supporting_facts"]["sent_id"],
            strict=True,
        )
    )
    if any(name not in ctx or not 0 <= idx < len(ctx[name]) for name, idx in refs):
        return ctx, []
    return ctx, [source(name, idx, ctx[name][idx]) for name, idx in dict.fromkeys(refs)]


def candidate(row):
    question = row["question"].strip()
    answer = row["answer"].strip()
    if (
        row["type"] != "bridge"
        or not TOPIC.search(question)
        or not 2 <= len(answer) <= 32
        or answer.casefold() in ("yes", "no")
    ):
        return
    ctx, gold = gold_sentences(row)
    if (
        len(gold) != 2
        or gold[0]["title"] == gold[1]["title"]
        or not 15 <= len(question) <= 180
    ):
        return
    if any(not 22 <= len(f["text"]) <= 260 for f in gold) or contains(answer, question):
        return
    bearing = [f for f in gold if contains(answer, f["text"])]
    if len(bearing) != 1:
        return
    value = bearing[0]
    if contains(value["title"], question):
        return
    bridge = next(f for f in gold if f != value)
    vocabulary = set(WORDS.findall(question.lower())) - STOP
    choices = []
    for title, sentences in ctx.items():
        if title in (bridge["title"], value["title"]):
            continue
        options = []
        for idx, sentence in enumerate(sentences):
            fact = source(title, idx, sentence)
            if 25 <= len(fact["text"]) <= 220 and not contains(answer, fact["text"]):
                terms = set(WORDS.findall(fact["text"].lower())) - STOP
                options.append(
                    (-len(vocabulary & terms), hash_key(title + "/" + str(idx)), fact)
                )
        if options:
            choices.append(min(options, key=lambda item: item[:2]))
    if len(choices) < 3:
        return
    distractors = [v[2] for v in sorted(choices, key=lambda item: item[:2])[:3]]
    return dict(
        id=row["id"],
        question=question,
        answer=answer,
        bridge=bridge,
        value=value,
        distractors=distractors,
    )


def load_dataset(parquet):
    import duckdb

    plan = json.loads((HERE / "protocol.json").read_bytes())
    assert hashlib.sha256(parquet.read_bytes()).hexdigest() == plan["dataset"]["sha256"]
    query = duckdb.connect(":memory:").execute(
        "SELECT id, question, answer, type, supporting_facts, context FROM read_parquet(?)",
        [str(parquet)],
    )
    keys = [field[0] for field in query.description]
    rows = [dict(zip(keys, row, strict=True)) for row in query.fetchall()]
    assert len(rows) == len({r["id"] for r in rows}) == 7405
    return rows


def candidates(rows):
    values = sorted(rows, key=lambda r: hash_key("minimind-joint-v1/" + r["id"]))
    return [c for row in values if (c := candidate(row)) is not None]


def as_span(fact):
    return {
        "source_id": f"hotpot/{fact['title']}#{fact['sentence_index']}",
        "start": 0,
        "text": fact["text"],
    }


def representations(row, view):
    facts = [
        row[name] if isinstance(name, str) else row["distractors"][name]
        for name in VIEWS[view]
    ]
    slots = sorted(range(3), key=lambda i: hash_key("rank/" + row["id"] + "/" + str(i)))
    ordered = [as_span(facts[i]) for i in slots]
    question = {
        "id": row["id"] + "/" + view,
        "question": row["question"],
        "answers": [row["answer"]],
        "passages": ordered,
        "abstain": "资料不足",
    }
    premises = [as_span(row[name]) for name in ("bridge", "value")]
    return dict(question, answer_span_sets={row["answer"]: [premises]}), dict(
        question, answer_spans={row["answer"]: premises}
    )


def build(items, review, work, product):
    sys.path.insert(0, str(product / "scripts"))
    from prepare_retrieval_spans import prepare
    from eval_retrieval import read_cases

    selected = []
    used = set()
    for index, item in enumerate(items, 1):
        if item["id"] in review["excluded"]:
            continue
        titles = {
            f["title"] for f in [item["bridge"], item["value"], *item["distractors"]]
        }
        if titles & used:
            continue
        assert item["id"] in review["admitted"], (index, item["id"])
        assert review["admitted"][item["id"]]["candidate"] == index
        selected.append(item)
        used.update(titles)
        if len(selected) == 56:
            break
    assert len(selected) == len(review["admitted"]) == 56
    work.mkdir(exist_ok=True, parents=True)
    write(work / "questions.json", selected)
    for tag, group, views in (
        ("train", selected[:32], ("both", "answer_only", "both_other", "bridge_only")),
        ("held", selected[32:], ("both", "answer_only", "bridge_only", "neither")),
    ):
        joint = []
        flat = []
        for item in group:
            for view in views:
                good, bad = representations(item, view)
                joint.append(good)
                flat.append(bad)
        for label, rows in (("joint", joint), ("flat", flat)):
            source_file = work / f"{tag}-{label}-spans.jsonl"
            write_rows(source_file, rows)
            dest = work / (tag + ".jsonl" if label == "joint" else tag + "-flat.jsonl")
            prepare(source_file, dest)
            assert len(read_cases(dest)[0]) == len(rows)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--product", type=Path)
    args = parser.parse_args()
    all_rows = load_dataset(args.parquet)
    items = candidates(all_rows)
    if args.review:
        build(
            items,
            json.loads(args.review.read_bytes()),
            args.output,
            args.product.resolve(),
        )
    else:
        write(args.output, items)
    print("eligible", len(items), "rows", len(all_rows))
