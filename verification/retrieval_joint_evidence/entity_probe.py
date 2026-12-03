"""Replay two answer-aware source proposal rules on previously unused article titles."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

from literal_links import mentions
from prepare import candidates, load_dataset, representations

HERE = Path(__file__).resolve().parent
IGNORE = set("what which who whose whom when where why how was were is are did does do have has had a an the in on from at with by if both name whose of to as for and or he she it this that these they according during between before after".split())
WORD = re.compile(r"[A-Za-z][\w'’-]*")


def names(question):
    phrases = []
    previous_end = -1
    for match in WORD.finditer(question):
        token = match.group()
        if token[0].isupper() and token.casefold() not in IGNORE:
            if phrases and previous_end >= 0 and question[previous_end:match.start()].isspace():
                phrases[-1] += " " + token
            else:
                phrases.append(token)
            previous_end = match.end()
        else:
            previous_end = -1
    return [v for v in phrases if len(v) >= 3]


def propose(row, question_aware):
    answer = row["answers"][0]
    spans = row["passages"]
    anchors = names(row["question"])
    pairs = set()
    for hit in spans:
        if not mentions(answer,hit["text"]):
            continue
        title = hit["text"].split(" — ",1)[0]
        for other in spans:
            if hit == other or not mentions(title, other["text"].split(" — ",1)[1]):
                continue
            if question_aware and not any(mentions(a,other["text"]) and not mentions(a,hit["text"]) for a in anchors):
                continue
            pairs.add(frozenset((hit["source_id"],other["source_id"])))
    return next(iter(pairs)) if len(pairs)==1 else frozenset()


def main(parquet,output):
    panel = json.loads((HERE/"review.json").read_bytes())["admitted"]
    all_candidates = candidates(load_dataset(parquet))
    assert len(all_candidates)==766
    def titles(row):
        return {f["title"] for f in [row["bridge"], row["value"], *row["distractors"]]}
    reserved = set().union(*(titles(row) for row in all_candidates if row["id"] in panel))
    assert len(reserved)==280
    used, totals, partials = set(), defaultdict(lambda:defaultdict(Counter)), []
    overlaps = Counter()
    cohort = []
    for original in all_candidates[200:]:
        docs = titles(original)
        if docs & reserved:
            overlaps["original_panel_overlap"] += 1
            continue
        if docs & used:
            overlaps["earlier_audit_overlap"] += 1
            continue
        used.update(docs)
        cohort.append(original["id"])
        for view in ("both","answer_only","bridge_only","neither"):
            row,_ = representations(original,view)
            gold = {r["source_id"] for r in row["answer_span_sets"][original["answer"]][0]}
            for policy,aware in (("literal",False),("question_entity",True)):
                selected = propose(row,aware)
                assert selected == propose(dict(row,passages=row["passages"][::-1]),aware)
                eligible = gold.issubset({v["source_id"] for v in row["passages"]})
                totals[policy][view].update(rows=1, proposals=bool(selected), correct_published_pair=bool(selected) and selected==gold,
                                           other_proposals=bool(selected) and selected!=gold,
                                           omitted_published_pair=eligible and selected!=gold)
                if aware and selected and not eligible:
                    partials.append({"id":row["id"],"selected":sorted(selected)})
    assert len(used)==5*len(cohort)
    data = {"start_ordinal":201,"input_candidates":len(all_candidates)-200,"excluded":dict(overlaps),
            "distinct_article_titles":len(used),"questions":cohort,"results":totals,"question_entity_partial_proposals":partials}
    output.write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())
    print(len(cohort),len(used),{k:dict(x["both"]) for k,x in totals.items()},len(partials))


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:3]))
