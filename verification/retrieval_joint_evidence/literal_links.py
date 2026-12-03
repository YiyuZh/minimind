"""Count literal links between articles with the reference answer visible to the annotator."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import ZipFile


def normalize(text):
    return unicodedata.normalize("NFC",text).casefold()


def mentions(value, text):
    return re.search(r"(?<!\w)" + re.escape(normalize(value)) + r"(?!\w)",normalize(text)) is not None


def classify(passages, answer):
    articles = []
    for p in passages:
        title, body = p["text"].split(" — ",1)
        articles.append((p["id"],title,body,p["text"]))
    hits = [a for a in articles if mentions(answer,a[3])]
    links = {frozenset((v[0], other[0])) for v in hits for other in articles
             if v[0] != other[0] and mentions(v[1],other[2])}
    return bool(hits), next(iter(links)) if len(links) == 1 else frozenset()


def score(cases):
    totals = defaultdict(Counter)
    per_question = defaultdict(list)
    for case in cases:
        qid, view = case["id"].split("/")
        answer = case["answers"][0]
        presence, pair = classify(case["passages"],answer)
        assert (presence,pair) == classify(case["passages"][::-1],answer)
        refs = case["answer_support_sets"][answer]
        assert len(refs) == 1 and len(refs[0]) == 2
        visible = {p["id"] for p in case["passages"]}
        gold = frozenset(refs[0]) if set(refs[0]).issubset(visible) else frozenset()
        totals[view].update(rows=1, references_complete=bool(gold), answer_visible=presence,
                            pair_proposed=bool(pair), correct_pair=bool(pair) and pair==gold,
                            wrong_pair=bool(pair) and pair!=gold)
        per_question[qid].append(pair==gold)
    return {"by_view":{k:dict(v) for k,v in totals.items()},
            "questions":len(per_question),"all_views_match_if_no_proposal_counts_as_empty":sum(all(v) for v in per_question.values())}


def main(archive, output):
    with ZipFile(archive) as z:
        data = {name:score(list(map(json.loads,z.read(name+".jsonl").splitlines()))) for name in ("train","held")}
    output.write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())
    print(data)


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
