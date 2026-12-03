"""Select candidate fresh questions from unused DRCD articles, before looking at model outputs."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
sys.path.insert(0, str(HERE.parent / "retrieval_labels"))
from budget_windows import select_views
from corpus_retrieval import BM25
from real_train import EVALUATOR, archive_tree, read, save, sha


def candidates(root, study):
    import datasets
    from transformers import AutoTokenizer
    tree=archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tree))
    from scripts.eval_retrieval import CITATION_INSTRUCTION, make_messages, _rank_label
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    data=study/"data"
    plan=read(data/"old-plan.json")
    assert sha(data/"DRCD_dev.json")==plan["dev_sha256"]
    docs,questions={},{}
    for a in read(data/"DRCD_dev.json")["data"]:
        for p in a["paragraphs"]:
            parent="drcd/"+p["id"];docs[parent]=p["context"]
            for q in p["qas"]:questions[q["id"]]=(a["id"],parent,q)
    excluded={v[1] for split in ("held","train") for v in plan[split]["questions"]}
    for qid in plan["previous_sample_ids"]+plan["external_full_ids"]:
        if qid in questions:excluded.add(questions[qid][0])
    index=BM25(docs)
    def messages(question, texts):
        return make_messages({"question":question,"abstain":"资料不足"},
               [{"id":_rank_label(i),"text":v} for i,v in enumerate(texts,1)],CITATION_INSTRUCTION)
    def excerpts(q, ids):
        raw=[docs[p] for p in ids]
        short,_=select_views(q,[x.strip() for x in raw],340,tok,messages,"query")
        display=[]
        for parent,text,sub in zip(ids,raw,short,strict=True):
            sub=sub.strip();at=text.index(sub)
            if text.find(sub,at+1)!=-1:return None
            display.append({"id":f"{parent}@{at}-{at+len(sub)}","text":sub,"parent":parent,"start":at})
        labelled=[{"id":_rank_label(i),"text":row["text"]} for i,row in enumerate(display,1)]
        for order in (labelled,labelled[::-1]):
            prompt=make_messages({"question":q,"abstain":"资料不足"},order,CITATION_INSTRUCTION)
            actual=tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,open_thinking=False)
            if len(actual)+48>340:return None
        return display
    orig=list(map(json.loads,gzip.decompress((data/"corpus-window-cases.jsonl.gz").read_bytes()).splitlines()))
    fixed=sorted(orig,key=lambda r:hashlib.sha256(("drcd-supervision-panel-v1/"+r["id"]).encode()).digest())
    result={}
    for rank,limit in ((3,10),(2,17),(1,40)):
        chosen=[]
        for item in fixed:
            if item["rank"]!=rank or not all(v["primary"] for v in item["query"]["gold_excerpt_locations"]):continue
            aid,parent,q=questions[item["id"]]
            if aid in excluded:continue
            primary=next((x for x in q["answers"] if str(x["id"])=="1"),None)
            if not primary or not 2<=len(primary["text"].strip())<=16:continue
            ranked=index.search(q["question"],4)
            assert ranked[rank-1]==parent
            positive=excerpts(q["question"],ranked[:3])
            negative=excerpts(q["question"],[p for p in ranked if p!=parent])
            if not positive or not negative:continue
            gold=positive[rank-1]
            all_answers={x["text"].strip() for x in q["answers"] if x["text"].strip()}
            if any(v in n["text"] for n in negative for v in all_answers):continue
            accept=[]
            for ann in [primary]+q["answers"]:
                v=ann["text"].strip()
                if not v:continue
                at=ann["answer_start"]+len(ann["text"])-len(ann["text"].lstrip())
                if docs[parent][at:at+len(v)]==v and gold["start"]<=at and at+len(v)<=gold["start"]+len(gold["text"]):
                    if v not in accept:accept.append(v)
            if primary["text"].strip() not in accept:continue
            chosen.append(dict(id=item["id"],article=aid,rank=rank,question=q["question"],answers=accept,positive=positive,negative=negative))
            if len(chosen)==limit:break
        result[str(rank)]=chosen
    save(study/"fresh-candidates.json",{"sha256":sha(data/"DRCD_dev.json"),"excluded_articles":sorted(excluded),"ranked":result})
    print({k:len(v) for k,v in result.items()},flush=True)


if __name__=="__main__":
    candidates(*(Path(v).resolve() for v in sys.argv[1:3]))
