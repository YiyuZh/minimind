"""Measure answer-blind per-passage windows before training; no model logits enter selection."""
from collections import Counter
import math
from pathlib import Path
import re
import sys

from real_train import archive_tree,EVALUATOR,TRAINER,read,save,sha

TOKEN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+|[a-z0-9]+")
RESERVE = 48


def terms(text):
    from unicodedata import normalize
    output = set()
    for group in TOKEN.findall(normalize("NFKC",text).casefold()):
        if group.isascii() or len(group)==1:
            output.add(group)
        else:
            output.update(group[i:i+2] for i in range(len(group)-1))
    return output


def clip(text, offsets, budget, rank_terms, idf, method):
    if len(offsets)<=budget:
        return text
    starts = [0] if method=="leading" else list(range(0,len(offsets),8))+[max(0,len(offsets)-budget)]
    best = None
    for begin in starts:
        end = min(begin+budget,len(offsets))
        if end<=begin:
            continue
        # Byte fallback tokens can share a character offset. Slice the original Unicode text.
        part = text[offsets[begin][0]:offsets[end-1][1]]
        score = sum(idf[t] for t in sorted(rank_terms.intersection(terms(part)))) if method=="query" else 0
        signature = (score,len(part),-begin)
        if best is None or signature>best[0]:
            best = (signature,part)
    return best[1] if best else ""


def select_views(question, passages, limit, tokenizer, make_prompt, method):
    def render(strings):
        messages = make_prompt(question,strings)
        text = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,open_thinking=False)
        return len(tokenizer.encode(text,add_special_tokens=False))
    full = render(passages)
    if full+RESERVE<=limit:
        return passages,full
    empty = render([""]*len(passages))
    budget = (limit-RESERVE-empty)//len(passages)
    if budget<=0:
        raise ValueError("question and source labels exceed the context budget")
    offsets = [tokenizer(t,add_special_tokens=False,return_offsets_mapping=True).offset_mapping for t in passages]
    qterms = terms(question)
    doc_terms = [terms(t) for t in passages]
    idf = {t:math.log1p((len(passages)+.5)/(sum(t in d for d in doc_terms)+.5)) for t in qterms}
    while budget>0:
        kept = [clip(t,off,budget,qterms,idf,method) for t,off in zip(passages,offsets,strict=True)]
        actual = render(kept)
        if actual+RESERVE<=limit:
            return kept,actual
        budget -= max(1, math.ceil((actual+RESERVE-limit)/len(passages)))
    raise ValueError("unable to fit nonempty records")


def main(root,study):
    from importlib import util
    tr = archive_tree(root,"projection",TRAINER)
    ev = archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tr))
    import datasets
    from transformers import AutoTokenizer
    from dataset.lm_dataset import SFTDataset,post_processing_chat
    tok = AutoTokenizer.from_pretrained(str(tr/"model"),local_files_only=True)
    spec = util.spec_from_file_location("grounded_evaluator",ev/"scripts/eval_retrieval.py")
    api = util.module_from_spec(spec)
    spec.loader.exec_module(api)
    ds=SFTDataset.__new__(SFTDataset)
    ds.tokenizer=tok
    ds.bos_id=tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    ds.eos_id=tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    def messages(question,texts):
        docs=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)]
        return api.make_messages(dict(question=question,abstain="资料不足"),docs,api.CITATION_INSTRUCTION)
    plan=read(study/"inputs/plan.json")
    result={}
    for subset in ("train","held"):
        filepath=study/"inputs"/(subset+".jsonl")
        assert sha(filepath)==plan["files"][filepath.name]
        cases,digest = api.read_cases(filepath)
        panel={}
        for limit in (340,512,768,904):
            ds.max_length=limit
            for method in ("leading","query"):
                total=Counter()
                by_rank=Counter()
                for case in cases:
                    original=[p["text"] for p in case["passages"]]
                    retained,size=select_views(case["question"],original,limit,tok,messages,method)
                    assert all(part and part in whole for part,whole in zip(retained,original,strict=True))
                    visible=[p["id"] for p in case["passages"]]
                    src=case["support_ids"][0]
                    positive=src in visible
                    rank=visible.index(src) if positive else None
                    answer=case["answers"][0] if positive else case["abstain"]
                    labels=[chr(65+rank)] if positive else []
                    import json
                    footer=json.dumps(dict(sources=labels,answer=answer),ensure_ascii=False,separators=(",",":"))
                    chat=messages(case["question"],retained)
                    rendered=post_processing_chat(ds.create_chat_prompt(chat+[dict(role="assistant",content=footer)]),remove_empty_think=True)
                    ids=tok.encode(rendered,add_special_tokens=False)
                    full=ds.generate_labels(ids[:limit])
                    ended=len(ids)<=limit and full[-len(ds.eos_id):]==ds.eos_id
                    seen=positive and answer in retained[rank]
                    total.update(rows=1,positive=positive,full_target=ended,available_for_answer=limit-size,
                                 all_labels_and_question=all(f"[{chr(65+i)}] " in chat[-1]["content"] for i in range(3)) and case["question"] in chat[-1]["content"],
                                 positive_target_and_named_source_value=positive and ended and seen)
                    if seen and ended:
                        by_rank[str(rank+1)]+=1
                panel[f"{method}-{limit}"]=dict(**total,value_by_positive_rank=by_rank)
        result[subset]=panel
    save(study/"budget-windows.json",dict(reserved_completion_tokens=RESERVE,strategy="Equal token budgets for three documents; leading prefix versus maximum overlap of question terms. Passage windows see only the question, the displayed text and tokenizer.",panels=result))
    for k,v in result.items():
        print(k,[(n,item["positive_target_and_named_source_value"],item["full_target"]) for n,item in v.items()],flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
