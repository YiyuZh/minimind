"""Select natural one-filter WikiSQL questions and verify which record the original SQLite query retrieves."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import tarfile
from urllib.request import Request,urlopen

REVISION="cffb423077756d04c1bac5bcd45167c86903fbcb"
URL=f"https://raw.githubusercontent.com/salesforce/WikiSQL/{REVISION}/data.tar.bz2"
SHA256="755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"
TABLE_SPLITS=("train","test")
SELECTION="minimind-table-record-v1"


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def integer(value):
    text=str(value).strip()
    return int(text) if re.fullmatch(r"(?:0|[1-9][0-9]{0,3})",text) else None


def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    archive=folder/"data.tar.bz2"
    if not archive.exists():
        with urlopen(Request(URL,headers={"User-Agent":"MiniMind public table QA study"}),timeout=65) as response:
            archive.write_bytes(response.read())
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==SHA256
    names={tag+s for tag in TABLE_SPLITS for s in (".jsonl",".tables.jsonl",".db")}
    with tarfile.open(archive,mode="r|bz2") as reader:
        for entry in reader:
            name=entry.name.removeprefix("data/")
            if name in names and entry.isfile():
                path=folder/name
                with reader.extractfile(entry) as raw:
                    path.write_bytes(raw.read())


def read_jsonl(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def analyze(folder,split):
    questions=read_jsonl(folder/(split+".jsonl"))
    tables={t["id"]:t for t in read_jsonl(folder/(split+".tables.jsonl"))}
    db=sqlite3.connect((folder/(split+".db")).resolve().as_uri()+"?mode=ro",uri=True)
    pools=[]
    totals=Counter()
    pools_by_table=set()
    for i,q in enumerate(questions):
        totals["public_questions"]+=1
        sql=q["sql"]; conds=sql["conds"]; sel=sql["sel"]; t=tables[q["table_id"]]
        if sql["agg"]!=0 or len(conds)!=1 or conds[0][1]!=0:continue
        key,_,val=conds[0]
        if sel==key or t["types"][key]!="text":continue
        if len(t["header"])!=len(set(t["header"])):continue
        # The predicate's literal text must occur in the actual English question.
        val=str(val).strip().casefold()
        if not val or val not in q["question"].casefold():continue
        rows=t["rows"]
        matched=[j for j,r in enumerate(rows) if str(r[key]).strip().casefold()==val]
        if len(matched)!=1:continue
        j=matched[0]; ans=integer(rows[j][sel])
        if ans is None:continue
        assert re.fullmatch(r"[0-9]+(?:-[0-9]+)+",t["id"])
        table="table_"+t["id"].replace("-","_")
        db_result=db.execute(f'SELECT col{sel} FROM "{table}" WHERE col{key} = ?', (str(conds[0][2]).lower(),)).fetchall()
        if len(db_result)!=1:continue
        try:
            if float(db_result[0][0])!=ans:continue
        except (TypeError,ValueError):continue
        totals["oracle_unique_integer_rows"]+=1
        first=integer(rows[0][sel])
        totals["first_row_is_target"]+=j==0
        totals["first_row_value_matches"]+=first==ans
        totals["wrong_first_row_same_value"]+=j!=0 and first==ans
        totals["value_shared_with_wrong_row"]+=any(k!=j and integer(r[sel])==ans for k,r in enumerate(rows))
        if max(len(str(t["header"][c])) for c in (sel,key))>48 or not (1<=len(val)<=48):continue
        if len(q["question"])>190 or not q["question"].strip():continue
        numbers_in_q={int(s) for s in re.findall(r"(?<![A-Za-z0-9])[0-9]{1,4}(?![A-Za-z0-9])",q["question"])}
        if ans in numbers_in_q:continue
        candidates=[]
        for k,r in enumerate(rows):
            n=integer(r[sel]); name=str(r[key]).strip()
            if k==j or n is None or n==ans or n in numbers_in_q or not name or len(name)>48:continue
            if name.casefold() in q["question"].casefold():continue
            candidates.append((digest(f"{SELECTION}/{split}/{i}/{k}"),k,name,n))
        candidates.sort()
        if not candidates:continue
        _,k,other,n=candidates[0]
        second=next((item for item in candidates[1:] if item[2].casefold()!=other.casefold() and item[3]!=n),None)
        if second is None:continue
        def projected(idx):
            return {t["header"][key]:str(rows[idx][key]).strip(),t["header"][sel]:integer(rows[idx][sel])}
        pools.append(dict(split=split,index=i,table=t["id"],question=q["question"].strip(),
                          filter_column=t["header"][key],answer_column=t["header"][sel],
                          row_ids=[j,k,second[1]],rows=[projected(j),projected(k),projected(second[1])],
                          value=ans,other_value=n))
        pools_by_table.add(t["id"])
    db.close()
    totals["eligible_two_independent_distractors"]=len(pools)
    totals["eligible_tables"]=len(pools_by_table)
    return sorted(pools,key=lambda r:digest(f"{SELECTION}/{split}/{r['index']}")),dict(totals)


def choose(pool,n,forbidden_tables=(),forbidden_answers=()):
    rows=[]; used=set(forbidden_tables)
    for r in pool:
        if r["table"] in used or r["value"] in forbidden_answers or r["other_value"] in forbidden_answers:continue
        used.add(r["table"]);rows.append(r)
        if len(rows)==n:return rows
    raise ValueError(f"Only {len(rows)} eligible for {n}")


def select(folder):
    train_pool,train_stats=analyze(folder,"train")
    test_pool,test_stats=analyze(folder,"test")
    train=choose(train_pool,64)
    for i,r in enumerate(train):
        r["absent"]=i%4==3
    positive={r["value"] for r in train if not r["absent"]}
    test=choose(test_pool,32,{r["table"] for r in train},positive)
    return dict(source=URL,archive_sha256=SHA256,algorithm=SELECTION,census={"train":train_stats,"test":test_stats},
                train=train,test=test)


def manifest(sel):
    return dict(source=sel["source"],archive_sha256=sel["archive_sha256"],algorithm=SELECTION,census=sel["census"],
                examples={split:[{k:r[k] for k in ("table","index","row_ids")} for r in sel[split]] for split in TABLE_SPLITS},
                selected_sha256=digest(json.dumps(sel,sort_keys=True,ensure_ascii=False,separators=(",",":"))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    fetch(args.folder)
    result=select(args.folder)
    args.output.write_text(json.dumps(manifest(result),indent=2)+"\n",encoding="utf8")
    print(result["census"],"selected",len(result["train"]),len(result["test"]),flush=True)
