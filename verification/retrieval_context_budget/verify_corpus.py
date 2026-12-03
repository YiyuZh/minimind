"""Recount full-dev coverage using the original annotations and recorded excerpt offsets."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"retrieval_labels"))
from corpus_retrieval import BM25


def main(dataset, directory):
    summary=json.loads((directory/"corpus-window-results.json").read_bytes())
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==summary["corpus_sha256"]
    content=gzip.decompress((directory/"corpus-window-cases.jsonl.gz").read_bytes())
    assert hashlib.sha256(content).hexdigest()==summary["records_sha256"]
    questions,docs={},{}
    for article in json.loads(dataset.read_bytes())["data"]:
        for p in article["paragraphs"]:
            parent="drcd/"+p["id"]
            docs[parent]=p["context"]
            for question in p["qas"]:
                questions[question["id"]]=(parent,question)
    index=BM25(docs)
    counts={m:Counter() for m in ("leading","query")}
    pairs=Counter()
    ids=set()
    for row in map(json.loads,content.splitlines()):
        qid=row["id"]
        assert qid not in ids
        ids.add(qid)
        parent,q=questions[qid]
        text=docs[parent]
        top=index.search(q["question"],3)
        assert row["rank"]==(top.index(parent)+1 if parent in top else None)
        spans,accepted=[],set()
        for response in q["answers"]:
            value=response["text"].strip()
            if not value or value not in text:
                continue
            accepted.add(value)
            start=response["answer_start"]+len(response["text"])-len(response["text"].lstrip())
            if start>=0 and text[start:start+len(value)]==value:
                spans.append((start,start+len(value),str(response["id"])=="1"))
        assert len(spans)==row["valid_annotations"]
        flags=[]
        for m,bins in counts.items():
            data=row[m]
            locations=data["gold_excerpt_locations"]
            assert bool(locations)==(parent in top)
            fragments=[]
            for loc in locations:
                lo,hi=loc["start"],loc["end"]
                assert 0<=lo<hi<=len(text)
                fragments.append(text[lo:hi])
                valid=[p for p in spans if lo<=p[0] and p[1]<=hi]
                assert bool(valid)==loc["covered"] and any(p[2] for p in valid)==loc["primary"]
            assert len(set(fragments))<=1
            literal=any(v in f for f in fragments for v in accepted)
            covered=bool(locations) and all(loc["covered"] for loc in locations)
            possible=any(loc["covered"] for loc in locations)
            assert literal==data["answer_string_in_gold_excerpt"] and covered==data["any_annotated_occurrence"]
            flags.append(covered)
            bins.update(questions=1,with_valid_offset=bool(spans),document_in_top3=bool(locations),
                        any_string_in_gold_excerpt=literal,any_annotated_occurrence=covered,
                        possible_annotated_occurrence=possible,primary_occurrence=bool(locations) and all(x["primary"] for x in locations),
                        multiple_possible_locations=len(locations)>1,ambiguous_offset_score=possible!=covered,
                        original_document_but_no_annotated_occurrence=bool(locations) and not covered)
        pairs[{(True,True):"both",(True,False):"leading_only",(False,True):"query_only",(False,False):"neither"}[tuple(flags)]]+=1
    assert ids==set(questions) and pairs==summary["paired"]
    assert all(all(summary["methods"][m][field]==v for field,v in bins.items()) for m,bins in counts.items())
    print("Recounted original source offsets for",len(ids),"questions",dict(pairs))


if __name__=="__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:3]))
