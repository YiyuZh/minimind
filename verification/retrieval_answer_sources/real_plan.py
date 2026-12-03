"""Select disjoint DRCD training and evaluation articles and freeze paired BM25 evidence."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "retrieval_labels"
sys.path.insert(0, str(PREVIOUS))
from corpus_retrieval import BM25, terms

TRAIN_HASH = "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a"
DEV_HASH = "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928"
SEEDS = (42, 73, 107)
CAP = 160
ORDERS = ("ranked", "reversed", "without_support")
REFUSAL = "资料不足"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stable(value):
    return hashlib.sha256(value.encode()).digest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    p.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def jsonl(p, rows):
    p.write_bytes(b"".join((json.dumps(r, ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rows))


def normalized(text):
    return unicodedata.normalize("NFKC", "".join(text.split())).casefold()


def window(text, query_terms, idf):
    if len(text) <= CAP:
        return text
    starts = sorted(set(range(0,len(text)-CAP+1,CAP//2)) | {len(text)-CAP})
    def score(i):
        overlap = query_terms.intersection(terms(text[i:i+CAP]))
        return sum(idf[t] for t in sorted(overlap) if t in idf)
    start = max(starts,key=score)
    return text[start:start+CAP]


def catalog(articles, blocked_texts=frozenset(), blocked_questions=frozenset()):
    docs, qas = {}, {}
    for a in articles:
        for para in a["paragraphs"]:
            pid = "drcd/"+para["id"]
            if normalized(para["context"]) in blocked_texts:
                continue
            assert pid not in docs
            docs[pid] = para["context"]
            for q in para["qas"]:
                if normalized(q["question"]) in blocked_questions:
                    continue
                assert q["id"] not in qas
                qas[q["id"]] = (a["id"],pid,q)
    return docs,qas


def select(docs, qas, split, quotas, excluded):
    index = BM25(docs)
    idf = {t:math.log1p((len(docs)-len(p)+.5)/(len(p)+.5)) for t,p in index.postings.items()}
    counts = Counter()
    articles = set()
    choices = []
    ordered_ids = sorted(qas,key=lambda s:stable(split+"/"+s))
    # Reserve distinct articles for rare ranks before filling the dev rank-one quota.
    priorities = (3, 2, 1) if split == "dev" else (0,)
    for priority, qid in ((priority, qid) for priority in priorities for qid in ordered_ids):
        if priority and counts[priority] == quotas[priority-1]:
            continue
        article,gold,q = qas[qid]
        if article in articles or qid in excluded:continue
        counts["inspected"] += 1
        primary = next((a for a in q["answers"] if str(a["id"]) == "1"),None)
        if primary is None:continue
        target = primary["text"].strip()
        start = primary["answer_start"]
        if not 2<=len(target)<=16 or not isinstance(start,int) or start<0 or docs[gold][start:start+len(target)] != target:
            continue
        answers = sorted({a["text"].strip() for a in q["answers"] if a["text"].strip() and a["text"].strip() in docs[gold]})
        ranked = index.search(q["question"],4)
        if len(ranked)!=4 or gold not in ranked[:3]:continue
        rank = ranked.index(gold)+1
        if (priority and priority != rank) or counts[rank]>=quotas[rank-1]:continue
        negatives = [p for p in ranked if p!=gold]
        if any(v in docs[p] for p in negatives for v in answers):continue
        tokens = set(terms(q["question"]))
        clips = {p:window(docs[p],tokens,idf) for p in ranked}
        if target not in clips[gold]:continue
        answers = [target]+[v for v in answers if v!=target and v in clips[gold]]
        fields = dict(question=q["question"], answers=answers, support_ids=[gold], abstain=REFUSAL, sufficiency_pair_id=qid)
        def case(name, pids):
            return dict(fields,id=qid+"-"+name,passages=[{"id":p,"text":clips[p]} for p in pids])
        choices.append((qid,article,rank,case("yes",ranked[:3]),case("missing",negatives)))
        counts[rank]+=1;articles.add(article)
        if all(counts[i]==n for i,n in enumerate(quotas,1)):break
    assert tuple(counts[i] for i in (1,2,3))==quotas, (split,counts,quotas)
    choices.sort(key=lambda v:stable(split+"/order/"+v[0]))
    return choices, {"catalog_passages":len(docs),"catalog_questions":len(qas),"inspected":counts["inspected"],
                     "selected_by_rank":list(quotas),"questions":[[q,article,rank] for q,article,rank,_,_ in choices]}


def natural(docs,qas,registered,review):
    sample = {qid for group in registered["native_sample"].values() for qid in group}
    checked = set(review["cases"])
    ids = sorted(sample|checked)
    assert (len(ids),len(sample),len(checked))==(24,16,12)
    idx = BM25(docs);rows=[]
    for qid in ids:
        _,gold,q=qas[qid]
        ranked=idx.search(q["question"],3)
        answers=sorted({a["text"].strip() for a in q["answers"] if a["text"].strip() and a["text"].strip() in docs[gold]})
        linked={v:[[gold]] for v in answers}
        for pid,valid in review["cases"].get(qid,{}).get("supports_by_passage",{}).items():
            assert pid in ranked
            for answer in valid:linked[answer].append([pid])
        rows.append(dict(id=qid,question=q["question"],answer_support_sets=linked,abstain=REFUSAL,
                         passages=[dict(id=p,text=docs[p]) for p in ranked]))
    return rows,sample,checked


def main(trainfile, devfile, output):
    assert sha(trainfile)==TRAIN_HASH and sha(devfile)==DEV_HASH
    tr,dev=(read(p)["data"] for p in (trainfile,devfile))
    docs,qas=catalog(dev)
    ids = {a["id"] for a in dev};titles={normalized(a["title"]) for a in dev}
    disjoint=[a for a in tr if a["id"] not in ids and normalized(a["title"]) not in titles]
    tdocs,tqas=catalog(disjoint,{normalized(t) for t in docs.values()},{normalized(x[2]["question"]) for x in qas.values()})
    assert not set(tdocs).intersection(docs)
    reg=read(PREVIOUS/"corpus-results.json");review=read(PREVIOUS/"corpus-relevance.json")
    full,sample,checked=natural(docs,qas,reg,review)
    train,tm=select(tdocs,tqas,"train",(96,48,48),set())
    test,dm=select(docs,qas,"dev",(24,12,12),sample|checked)
    output.mkdir(exist_ok=True,parents=True)
    for name,items in (("train",train),("held",test)):
        jsonl(output/(name+".jsonl"),[case for row in items for case in row[3:]])
    jsonl(output/"full.jsonl",full)
    plan=dict(source="DRCKnowledgeTeam/DRCD@b944790de5af02c5fbb7cd9cb1473d27d169eebf",train_sha256=TRAIN_HASH,dev_sha256=DEV_HASH,
              generator_sha256=sha(Path(__file__)),ranker_sha256=sha(PREVIOUS/"corpus_retrieval.py"),review_sha256=sha(PREVIOUS/"corpus-relevance.json"),
              train_articles_total=len(tr),train_articles_after_dev_exclusion=len(disjoint),train=tm,held=dm,
              external_full_ids=sorted(sample|checked),previous_sample_ids=sorted(sample),reviewed_ids=sorted(checked),window_characters=CAP,
              files={n:sha(output/n) for n in ("train.jsonl","held.jsonl","full.jsonl")},
              fit=dict(epochs=2,updates=192,batch_size=4,length=904,lr=.00012,warmup_ratio=.05,temperature=1.5),
              seeds=SEEDS,teacher_seed=42,
              design="Train one real-passage CE MoE teacher. Compare dense CE, KD from the released MoE, and KD from the adapted teacher with identical student starts, questions, chat tokens, targets, batches, seeds and update budgets. Each question contributes one real ranked top-three positive and its three highest other paragraphs. Missing examples have no accepted answer string in any of the three full paragraphs. The 160-character excerpts maximize query-term IDF overlap before inspecting answers. Select a positive only when its primary answer is still present. Training articles, paragraphs and questions are disjoint from dev.",
              primary="On 48 held questions require the exact value with its own sources in both document orders, and empty-source refusal on the matched missing case in both orders. For adapted KD against official KD, and separately against CE, require at least four more complete pairs in two of three seeds, no negative change, and at most four fewer correct positive cases or empty refusals in any seed.",
              secondary="Use the same native greedy CLI for complete outputs. Measure recognized values, source selection, refusals, format validity, first-source position and value copying. Evaluate all weights on 24 full-paragraph BM25 questions, including 12 reviewed alternative-source cases. The 16 previously sampled questions and the reviewed 12 overlap in four. Document source IDs are resolved through stable prompt-local labels.")
    save(output/"plan.json",plan)
    print("Frozen",sha(output/"plan.json"),tm["inspected"],dm["inspected"],plan["files"],flush=True)


if __name__=="__main__":
    main(*(Path(p) for p in sys.argv[1:4]))
