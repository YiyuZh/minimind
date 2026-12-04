"""Audit literal row selection against official SQLite answers, including cases outside a single-key lookup."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tarfile
import unicodedata

import prepare
import examples


def words(value):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",str(value)).casefold()))


def literal_hit(question,rows):
    query=" "+words(question)+" "
    found=[]
    for i,row in enumerate(rows):
        for value in row:
            if not isinstance(value,str):continue
            phrase=words(value)
            if sum(c.isalpha() for c in phrase)<2:continue
            if " "+phrase+" " in query:
                found.append(i)
                break
    return found[0] if len(found)==1 else None


def corpus(data,split):
    tables={t["id"]:t for t in prepare.read_jsonl(data/(split+".tables.jsonl"))}
    questions=prepare.read_jsonl(data/(split+".jsonl"))
    db=sqlite3.connect((data/(split+".db")).resolve().as_uri()+"?mode=ro",uri=True)
    counts=Counter(); examples=[]
    for i,q in enumerate(questions):
        t=tables[q["table_id"]];sql=q["sql"];sel=sql["sel"];conds=sql["conds"]
        if len(t["rows"])<2:continue
        if not conds:
            if sql["agg"]!=0:
                # Every original row participates in this published aggregate.
                counts["aggregate_whole_table"]+=1
                pos=literal_hit(q["question"],t["rows"])
                if pos is not None:
                    counts["aggregate_scope_wrongly_shrunk"]+=1
                    assert re.fullmatch(r"[0-9]+(?:-[0-9]+)+",t["id"])
                    tb="table_"+t["id"].replace("-","_")
                    op=("","MAX","MIN","COUNT","SUM","AVG")[sql["agg"]]
                    col=f"col{sel}"
                    single=f'SELECT {col} AS v FROM "{tb}" ORDER BY rowid LIMIT 1 OFFSET ?'
                    cell=db.execute(single,(pos,)).fetchone()[0]
                    original=t["rows"][pos][sel]
                    same=str(cell).casefold()==str(original).casefold()
                    if not same:
                        try:same=float(cell)==float(str(original).replace(",",""))
                        except (ValueError,TypeError):pass
                    if same:
                        full=db.execute(f'SELECT {op}({col}) FROM "{tb}"').fetchone()[0]
                        narrowed=db.execute(f'SELECT {op}(v) FROM ({single})',(pos,)).fetchone()[0]
                        counts["aggregate_values_crosschecked"]+=1
                        counts["aggregate_answer_changed"]+=full!=narrowed
                    if sum(x["kind"]=="whole-table aggregate" for x in examples)<2:
                        examples.append(dict(kind="whole-table aggregate",split=split,index=i,table=t["id"],row=pos,original_rows=len(t["rows"])))
            continue
        if sql["agg"]!=0 or len(conds)!=1 or conds[0][1]!=0:continue
        k,_,value=conds[0]
        if t["types"][k]!="text" or sel==k:continue
        value=str(value).lower()
        gold=[j for j,r in enumerate(t["rows"]) if str(r[k]).lower()==value]
        if len(gold)!=1:continue
        j=gold[0]
        assert re.fullmatch(r"[0-9]+(?:-[0-9]+)+",t["id"])
        tb="table_"+t["id"].replace("-","_")
        found=db.execute(f'SELECT col{sel} FROM "{tb}" WHERE col{k}=?',(value,)).fetchall()
        if len(found)!=1:continue
        counts["one_source_record"]+=1
        for label,view in (("all_fields",t["rows"]),("known_key",[[r[k]] for r in t["rows"]])):
            pos=literal_hit(q["question"],view)
            if pos is None:
                counts[label+"_kept_whole_table"]+=1
            elif pos==j:
                counts[label+"_right_singleton"]+=1
            else:
                counts[label+"_wrong_singleton"]+=1
                if sum(x["kind"]==label for x in examples)<3:
                    examples.append(dict(kind=label,split=split,index=i,table=t["id"],chosen=pos,correct=j,
                                         correct_value=str(t["rows"][j][sel])[:80],chosen_value=str(t["rows"][pos][sel])[:80]))
    db.close()
    return dict(counts=dict(counts),examples=examples)


def replay_plan(selected):
    cases={}
    for r in selected["test"]:
        # The only input to the heuristic is the user question and the returned payload.
        raw=r["rows"][:2]
        measured={tag:messages for tag,messages,_,_ in examples.test_examples(r)}
        for reverse in (False,True):
            order=[1,0] if reverse else [0,1]
            for swap in (False,True):
                projected=[dict(raw[j]) for j in order]
                if swap:
                    k=r["answer_column"]
                    projected[0][k],projected[1][k]=projected[1][k],projected[0][k]
                tag=("swapped" if swap else "original")+("-second" if reverse else "-first")
                choice=literal_hit(r["question"],[list(row.values()) for row in projected])
                if choice is None:match=tag
                elif order[choice]==0:
                    match="filtered-"+("swapped" if swap else "original")
                    expected=dict(raw[0])
                    expected[r["answer_column"]]=r["other_value"] if swap else r["value"]
                    assert projected[choice]==expected
                else:
                    match="unmeasured-wrong-singleton"
                if match in measured:
                    forwarded=projected if choice is None else [projected[choice]]
                    assert json.dumps(examples.history(r,forwarded),ensure_ascii=False)==json.dumps(measured[match],ensure_ascii=False)
                cases.setdefault(r["index"],{})[tag]=match
    return cases


if __name__=="__main__":
    folder,output=map(Path,sys.argv[1:])
    with (folder/"data.tar.bz2").open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==prepare.SHA256
    with tarfile.open(folder/"data.tar.bz2",mode="r|bz2") as t:
        for e in t:
            if e.isfile() and e.name in ("data/dev.db","data/dev.jsonl","data/dev.tables.jsonl"):
                with t.extractfile(e) as f:(folder/Path(e.name).name).write_bytes(f.read())
    selected=prepare.select(folder)
    report={split:corpus(folder,split) for split in ("dev","test")}
    report["public_study_replay_plan"]=replay_plan(selected)
    report["source"]=prepare.URL
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    for k in ("dev","test"):print(k,report[k]["counts"])
    print("replay",Counter(tag for mp in report["public_study_replay_plan"].values() for tag in mp.values()))
