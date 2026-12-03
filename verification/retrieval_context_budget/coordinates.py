"""Recover annotated Unicode offsets from the original DRCD paragraphs for both frozen panels."""
import hashlib
import json
from pathlib import Path
import sys


def main(original, train, dev, output):
    file_digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    expected = json.loads((original / "plan.json").read_bytes())
    anchors = {}
    for split, raw, digest in (("train", train, "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a"),
                               ("held", dev, "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928")):
        assert file_digest(raw) == digest
        frozen = original / (split + ".jsonl")
        assert file_digest(frozen) == expected["files"][frozen.name]
        articles = json.loads(raw.read_bytes())["data"]
        docs = {"drcd/" + para["id"]: para for a in articles for para in a["paragraphs"]}
        questions = {q["id"]: q for para in docs.values() for q in para["qas"]}
        for row in map(json.loads, frozen.read_bytes().splitlines()):
            qid = row["sufficiency_pair_id"]
            result = anchors.setdefault(qid, {"origins": {}, "answer_spans": {}})
            parent = row["support_ids"][0]
            full = docs[parent]["context"]
            for value in row["answers"]:
                source_spans = []
                for original_answer in questions[qid]["answers"]:
                    raw_value = original_answer["text"]
                    if raw_value.strip() != value:
                        continue
                    start = original_answer["answer_start"] + len(raw_value) - len(raw_value.lstrip())
                    if full[start:start + len(value)] == value and start not in source_spans:
                        source_spans.append(start)
                assert source_spans, (qid, value)
                result["answer_spans"][value] = [{"source_id": parent, "start": start, "text": value} for start in sorted(source_spans)]
            for doc in row["passages"]:
                text = doc["text"].strip()
                body = docs[doc["id"]]["context"]
                start = body.index(text)
                assert body.find(text, start + 1) == -1
                old = result["origins"].setdefault(doc["id"], start)
                assert old == start
    assert len(anchors) == 240
    output.write_bytes((json.dumps(anchors, ensure_ascii=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    main(*(Path(v) for v in sys.argv[1:]))
