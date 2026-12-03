"""Measure evidence surviving the two 340-token windows throughout DRCD dev's ranked top three."""
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"retrieval_answer_sources"))
sys.path.insert(0,str(HERE.parent/"retrieval_labels"))
from budget_windows import select_views
from corpus_retrieval import BM25
from real_train import archive_tree, EVALUATOR, read, save, sha


def occurrences(text, excerpt):
    found=[]
    at=text.find(excerpt)
    while at!=-1:
        found.append(at)
        at=text.find(excerpt,at+1)
    return found


def main(root, study, corpus):
    assert sha(corpus)=="e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928"
    tree=archive_tree(root,"bound",EVALUATOR)
    import datasets
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    spec=importlib.util.spec_from_file_location("budget_api", tree/"scripts/eval_retrieval.py")
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    def messages(question, texts):
        return api.make_messages({"question":question,"abstain":"资料不足"},
            [{"id":chr(65+i),"text":text} for i,text in enumerate(texts)],api.CITATION_INSTRUCTION)
    data=read(corpus)
    article_count=len(data["data"])
    docs, questions={},{}
    for article in data["data"]:
        for p in article["paragraphs"]:
            pid="drcd/"+p["id"]
            docs[pid]=p["context"]
            for q in p["qas"]:
                assert q["id"] not in questions
                questions[q["id"]]=(pid,q)
    index=BM25(docs)
    aggregate={k:Counter() for k in ("leading","query")}
    changes=Counter()
    ranked_hash=hashlib.sha256()
    details=[]
    for number,(qid,(gold,q)) in enumerate(sorted(questions.items()),1):
        refs=[]
        answers=set()
        for ann in q["answers"]:
            value=ann["text"].strip()
            if value and value in docs[gold]:
                answers.add(value)
                at=ann["answer_start"]+len(ann["text"])-len(ann["text"].lstrip())
                if at>=0 and docs[gold][at:at+len(value)]==value:
                    refs.append((at,at+len(value),str(ann["id"])=="1"))
        assert answers
        ranked=index.search(q["question"],10)
        ranked_hash.update((json.dumps([qid,ranked],separators=(",",":"))+"\n").encode())
        top=ranked[:3]
        assert len(top)==3
        item={"id":qid,"rank":top.index(gold)+1 if gold in top else None,
              "valid_annotations":len(refs),"primary_annotation":any(primary for _,_,primary in refs)}
        for method in aggregate:
            kept,size=select_views(q["question"],[docs[p].strip() for p in top],340,tok,messages,method)
            assert size+48<=340
            row={"context_tokens":size,"documents_with_the_answer_string":sum(any(v in t for v in answers) for t in kept)}
            literal=False
            spans=[]
            if gold in top:
                text=kept[top.index(gold)].strip()
                literal=any(v in text for v in answers)
                for begin in occurrences(docs[gold],text):
                    end=begin+len(text)
                    spans.append({"start":begin,"end":end,"covered":any(begin<=l and h<=end for l,h,_ in refs),
                                  "primary":any(begin<=l and h<=end and primary for l,h,primary in refs)})
                assert spans
            certain=bool(spans) and all(x["covered"] for x in spans)
            possible=any(x["covered"] for x in spans)
            primary=bool(spans) and all(x["primary"] for x in spans)
            row.update(gold_excerpt_locations=spans,answer_string_in_gold_excerpt=literal,any_annotated_occurrence=certain,
                       possible_annotated_occurrence=possible,primary_occurrence=primary)
            item[method]=row
            aggregate[method].update(questions=1,with_valid_offset=bool(refs),document_in_top3=gold in top,
                any_string_in_gold_excerpt=literal,any_string_in_any_excerpt=bool(row["documents_with_the_answer_string"]),
                any_annotated_occurrence=certain,possible_annotated_occurrence=possible,primary_occurrence=primary,
                multiple_possible_locations=len(spans)>1,ambiguous_offset_score=certain!=possible,
                original_document_but_no_annotated_occurrence=gold in top and not certain)
        flags=tuple(item[m]["any_annotated_occurrence"] for m in aggregate)
        changes[{(False,False):"neither",(False,True):"query_only",(True,False):"leading_only",(True,True):"both"}[flags]]+=1
        details.append(item)
        if number%500==0:print("corpus questions",number,flush=True)
    assert len(details)==3524 and ranked_hash.hexdigest()=="643b3cdd044f17b583b0882cf93f4327fe17543a5e3b6de7f79f7a99dda59375"
    assert all(row["document_in_top3"]==3452 for row in aggregate.values())
    data=b"".join((json.dumps(row,separators=(",",":"))+"\n").encode() for row in details)
    archive=study/"corpus-window-cases.jsonl.gz"
    with archive.open("wb") as stream, gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0) as zipped:
        zipped.write(data)
    report={"corpus_sha256":sha(corpus),"ranked_ids_sha256":ranked_hash.hexdigest(),"script_sha256":sha(Path(__file__)),
            "selector_sha256":sha(HERE.parent/"retrieval_answer_sources/budget_windows.py"),"articles":article_count,
            "documents":len(docs),"methods":aggregate,"paired":changes,"records_sha256":hashlib.sha256(data).hexdigest(),
            "scope":"All original top-three BM25 passages for DRCD dev, clipped directly from full paragraphs without the 160-character prefilter used by the training experiment. Count registered extractive evidence in the annotated parent. A duplicated substring is counted as certainly covering the annotation only when all possible locations do. These are input-coverage measurements."}
    save(study/"corpus-window-results.json",report)
    print(json.dumps(aggregate),json.dumps(changes),flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
