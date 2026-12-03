"""Compare native data windows on exactly the same ranked evidence, question and completion."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
import re
import sys

from real_train import archive_tree,EVALUATOR,TRAINER,save

WINDOW = "a067e2512c1178e6ccca67f3e0a9433c4e2fe18d"


def module(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


def main(root,study):
    tr = archive_tree(root,"projection",TRAINER)
    ev = archive_tree(root,"bound",EVALUATOR)
    window = archive_tree(root,"window",WINDOW)
    sys.path.insert(0,str(tr))
    import datasets
    from transformers import AutoTokenizer
    from dataset.lm_dataset import SFTDataset
    patched = module(window/"dataset/lm_dataset.py","candidate_dataset").SFTDataset
    helpers = module(ev/"scripts/eval_retrieval.py","native_retrieval")
    tok = AutoTokenizer.from_pretrained(str(tr/"model"),local_files_only=True)
    rows = [json.loads(line) for line in (study/"inputs/train.jsonl").read_bytes().splitlines()]
    raw,reference = [],[]
    for row in rows:
        labels = {p["id"]:chr(65+i) for i,p in enumerate(row["passages"])}
        shown = [dict(p,id=labels[p["id"]]) for p in row["passages"]]
        names = [labels[p] for p in row["support_ids"] if p in labels]
        value = row["answers"][0] if names else row["abstain"]
        response = json.dumps(dict(sources=names,answer=value),ensure_ascii=False,separators=(",",":"))
        messages = helpers.make_messages(row,shown,helpers.CITATION_INSTRUCTION)+[dict(role="assistant",content=response)]
        raw.append(json.dumps(dict(conversations=messages),ensure_ascii=False,separators=(",",":")))
        reference.append((names,value,response))
    path = study/"inputs/window-conversations.jsonl"
    path.write_bytes(("\n".join(raw)+"\n").encode())
    summary = {}
    records = {}
    for label,cls in (("current",SFTDataset),("pr888",patched)):
        ds = cls(str(path),tok,max_length=904)
        table = {}
        base = {}
        records[label] = {}
        for limit in (904,340,512,768):
            ds.max_length = limit
            total = Counter()
            by_rank = {k:Counter() for k in "ABC"}
            details = {}
            for i,(names,gold,response) in enumerate(reference):
                random.seed(42)
                x,y = ds[i]
                ids,tgt = x.tolist(),y.tolist()
                actual = [v for v in tgt if v!=-100]
                if limit==904:
                    base[i] = actual
                header = next((j for j,t in enumerate(ids) if t==ds.bos_id[0] and ids[j:j+len(ds.bos_id)]==ds.bos_id),len(ids))
                prefix = tok.decode(ids[:header],skip_special_tokens=False)
                question = rows[i]["question"] in prefix
                complete_label = actual==base[i]
                marks = list(re.finditer(r"(?:^|\n)\[([ABC])\] ",prefix))
                texts = {m.group(1):prefix[m.end():(marks[j+1].start() if j+1<len(marks) else len(prefix))].split("\n问题：")[0]
                         for j,m in enumerate(marks)}
                full_source = bool(names and names[0] in texts and gold in texts[names[0]])
                positive = bool(names)
                if limit==904:
                    assert complete_label and actual and question and (not positive or full_source)
                entry = dict(rows=1,positive=positive,full_question=question,any_target=bool(actual),complete_target=complete_label,
                             positive_with_complete_target=positive and complete_label,
                             positive_target_and_named_source_value=positive and complete_label and full_source,
                             positive_target_without_named_source_value=positive and complete_label and not full_source,
                             positive_target_without_value_anywhere=positive and complete_label and gold not in prefix,
                             all_three_source_labels=len(texts)==3)
                total.update(entry)
                if positive:
                    by_rank[names[0]].update(entry)
                details[rows[i]["id"]] = {k:bool(entry[k]) for k in ("full_question","any_target","complete_target",
                                      "positive_target_and_named_source_value","positive_target_without_named_source_value","all_three_source_labels")}
            table[str(limit)]=dict(total=total,by_original_rank=by_rank)
            records[label][str(limit)]=details
        summary[label]=table
    assert records["current"]["904"]==records["pr888"]["904"]
    result=dict(comparison_commit=WINDOW,ranked_rows=len(rows),seed=42,orders=["ranked"],summary=summary)
    save(study/"window-comparison.json",result)
    print("window evidence at 340:",{k:v["340"]["total"] for k,v in summary.items()})


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
