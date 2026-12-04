"""Reproduce the supervision boundary using native datasets, a frozen upstream and labelled public text."""
import argparse
from collections import Counter
import contextlib
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import datasets
import torch
from transformers import AutoTokenizer
import dataset.lm_dataset as fixed

BASE = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
DATA = "913a714cf00e7a36f6e71a807dadce034eafdf84"
HUMAN = "b9453e8f1865df0a0057a1383767caa400acfbcf"
GZ_HASH = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
SYSTEM = {"role":"system","content":"Complete the Python function body. Preserve its indentation."}
original = types.ModuleType("upstream_lm_dataset")
code = subprocess.check_output(["git","show",BASE+":dataset/lm_dataset.py"],cwd=ROOT)
exec(compile(code,"upstream/dataset/lm_dataset.py","exec"),original.__dict__)


def download(url, path, start=None, stop=None, size=None):
    for attempt in range(3):
        try:
            headers = {"User-Agent":"MiniMind training supervision check"}
            if start is not None:
                headers["Range"] = f"bytes={start}-{stop}"
            with urlopen(Request(url,headers=headers),timeout=55) as response:
                if start is not None:
                    assert response.status==206 and response.headers["Content-Range"]==f"bytes {start}-{stop}/{size}"
                data = response.read()
            if start is not None:
                assert len(data)==stop-start+1
            path.write_bytes(data)
            return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt+1)


def rows_file(path,rows):
    with path.open("w",encoding="utf8",newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
    return path


def conv(prompt,answer):
    return [SYSTEM,{"role":"user","content":prompt},{"role":"assistant","content":answer}]


def sized(module,path,tok,kind,width):
    cls = module.SFTDataset if kind=="sft" else module.DPODataset
    return cls(str(path),tok,max_length=width)


def sample(ds,i,keep):
    with patch.object(random,"random",return_value=0.1 if keep else 0.9), patch.object(random,"choice",side_effect=lambda values:values[0]):
        return ds[i]


def equal(lhs,rhs):
    if isinstance(lhs,dict):
        return lhs.keys()==rhs.keys() and all(torch.equal(lhs[k],rhs[k]) for k in lhs)
    return all(torch.equal(a,b) for a,b in zip(lhs,rhs))


def check_human(tok,tmp):
    url=f"https://raw.githubusercontent.com/openai/human-eval/{HUMAN}/data/HumanEval.jsonl.gz"
    raw=download(url,tmp/"human.gz")
    assert hashlib.sha256(raw).hexdigest()==GZ_HASH
    rows=[json.loads(l) for l in gzip.decompress(raw).splitlines()]
    path=rows_file(tmp/"human-sft.jsonl",[{"conversations":conv(r["prompt"],r["canonical_solution"])} for r in rows])
    old,new=[sized(m,path,tok,"sft",1024) for m in (original,fixed)]
    stats=Counter()
    details=[]
    for i,r in enumerate(rows):
        before=sample(old,i,False)
        after=sample(new,i,False)
        assert not before[1].ne(-100).any()
        ids,labels=after
        targets=labels[labels!=-100].tolist()
        expected=r["canonical_solution"].lstrip("\n")+tok.eos_token+"\n"
        assert targets==tok(expected,add_special_tokens=False).input_ids
        visible=int(ids.ne(tok.pad_token_id).sum())
        assert visible<1024
        prompt=old.create_chat_prompt(conv(r["prompt"],r["canonical_solution"]))
        bare=original.post_processing_chat(prompt,remove_empty_think=True)
        split_at=bare.index(tok.bos_token+"assistant\n")+len(tok.bos_token+"assistant\n")
        prefix=tok(bare[:split_at],add_special_tokens=False).input_ids
        assert ids[:visible].tolist()==prefix+targets and tok.decode(ids[:visible])==bare
        assert equal(sample(old,i,True),sample(new,i,True))
        random.seed(70000+i)
        ox,oy=old[i]
        random.seed(70000+i)
        nx,ny=new[i]
        stats["default_old_empty"]+=int(not oy.ne(-100).any())
        stats["default_new_empty"]+=int(not ny.ne(-100).any())
        stats["targets_restored"]+=len(targets)
        details.append({"id":r["task_id"],"tokens_before":int(before[0].ne(tok.pad_token_id).sum()),
                        "tokens_after":visible,"targets_before":0,"targets_after":len(targets)})
    assert len(rows)==164 and stats["default_new_empty"]==0
    return dict(rows=len(rows),sha256=GZ_HASH,url=url,**stats,items=details)


def public_rows(tmp,filename,size,width,windows):
    all_rows=[]
    receipt=[]
    url=f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{DATA}/{filename}"
    for i in range(windows):
        start=i*(size-width)//(windows-1)
        stop=start+width-1
        raw=download(url+f"?download=true&mm_indent_check={start}",tmp/f"{filename}-{start}.bin",start,stop,size)
        lines=raw.split(b"\n")[int(bool(start)):(-1 if stop<size-1 else None)]
        rows=[json.loads(s) for s in lines if s.strip()]
        all_rows.extend(rows)
        receipt.append(dict(start=start,end=stop,rows=len(rows),sha256=hashlib.sha256(raw).hexdigest()))
    return all_rows,receipt


def instruction_data(tok,tmp):
    revision="2f78ddc5c682ed6738ad092bbbfa59ba915afcb0"
    source=f"https://raw.githubusercontent.com/sahil280114/codealpaca/{revision}/data/rosetta_alpaca.json"
    raw=download(source,tmp/"rosetta.json")
    digest=hashlib.sha256(raw).hexdigest()
    assert digest=="bcc6be09c5366dbb5d0d943318de7e86bd224ea0eca3a0bcb6efbfb6d714013f"
    rows=json.loads(raw)
    header=tok.bos_token+"assistant\n"
    end=tok.eos_token+"\n"
    role=tok(header,add_special_tokens=False).input_ids
    affected=[]
    for i,row in enumerate(rows):
        body=row["output"].lstrip("\n")
        if not body or not body[0].isspace():continue
        if tok(header+body+end,add_special_tokens=False).input_ids[:len(role)]==role:continue
        prompt=row["instruction"]+("\n"+row["input"] if row.get("input") else "")
        affected.append((i,[{"role":"user","content":prompt},{"role":"assistant","content":row["output"]}]))
    assert len(rows)==7969 and len(affected)==43
    path=rows_file(tmp/"instruction-sft.jsonl",[{"conversations":messages} for _,messages in affected])
    widths={}
    for width in (340,768,1024):
        before,after=[sized(m,path,tok,"sft",width) for m in (original,fixed)]
        count=Counter()
        for i,(_,messages) in enumerate(affected):
            x0,y0=sample(before,i,False)
            x1,y1=sample(after,i,False)
            targets=tok(messages[-1]["content"].lstrip("\n")+end,add_special_tokens=False).input_ids
            actual=y1[y1.ne(-100)].tolist()
            count["upstream_nonempty"]+=bool(y0.ne(-100).any())
            count["fixed_nonempty"]+=bool(actual)
            count["fixed_complete"]+=actual==targets
            assert actual==targets[:len(actual)]
        assert count["upstream_nonempty"]==0 and count["fixed_complete"]>0
        widths[width]=dict(count)
    return dict(rows=len(rows),affected=[i for i,_ in affected],widths=widths,source=source,file_sha256=digest)


def public_controls(tok,tmp):
    stats={}
    for kind,filename,size,width,windows in [
        ("sft","sft_t2t_mini.jsonl",1739201170,128*1024,8),
        ("dpo","dpo.jsonl",53653322,64*1024,6),
    ]:
        rows,ranges=public_rows(tmp,filename,size,width,windows)
        path=rows_file(tmp/filename,rows)
        old,new=[sized(m,path,tok,kind,340 if kind=="sft" else 1024) for m in (original,fixed)]
        matches=[sum(equal(sample(old,i,k),sample(new,i,k)) for i in range(len(rows))) for k in (False,True)]
        assert matches==[len(rows)]*2,(kind,matches,len(rows))
        stats[kind]=dict(rows=len(rows),exact_matches_for_each_think_branch=matches,ranges=ranges)
        if kind=="sft":
            prompts=[original.post_processing_chat(old.create_chat_prompt(row["conversations"]),remove_empty_think=True) for row in rows[:160]]
            assert len(prompts)>30
            timings={"old":[],"fixed":[]}
            calls={"old":lambda s:tok(s),"fixed":lambda s:fixed._encode_chat(tok,s)}
            for f in calls.values():
                for s in prompts[:10]: f(s)
            for pass_id in range(6):
                for method in (("old","fixed") if pass_id%2==0 else ("fixed","old")):
                    start=time.perf_counter()
                    for s in prompts:calls[method](s)
                    timings[method].append(time.perf_counter()-start)
            stats["timing"]=dict(prompts=len(prompts),seconds=timings,
                                 ratio=statistics.median(timings["fixed"])/statistics.median(timings["old"]))
    return stats


def boundaries(tok,tmp):
    msgs=[SYSTEM,{"role":"user","content":"Row one?"},{"role":"assistant","content":"first"},
          {"role":"user","content":"Row two?"},{"role":"assistant","content":"    return 23"},
          {"role":"tool","content":"table 41"},{"role":"assistant","content":"\t  result finally"}]
    p=rows_file(tmp/"rounds.jsonl",[{"conversations":msgs}])
    old,new=[sized(m,p,tok,"sft",512) for m in (original,fixed)]
    x,y=sample(new,0,False)
    decoded=tok.decode(y[y!=-100].tolist(),skip_special_tokens=False)
    end=tok.eos_token+"\n"
    assert decoded==end.join(["first","    return 23","\t  result finally",""])
    assert "return 23" not in tok.decode(sample(old,0,False)[1][sample(old,0,False)[1]!=-100].tolist())
    header=tok.bos_token+"assistant\n"
    variants=["","answer"," 答案","  答案","    return x"," \n  follow"," \ttext",
              "\treturn x","\r\n  code","　答案","       line\n  row","    ","    @decorator","    SELECT amount"]
    edge_checks=0
    for s in variants:
        user=tok.bos_token+"user\nA\n  user indentation"+end
        bare=user+header+s+end
        expected=tok(user+header,add_special_tokens=False).input_ids+tok(s+end,add_special_tokens=False).input_ids
        for side,pad in itertools.product(("left","right"),repeat=2):
            tok.truncation_side,tok.padding_side=side,pad
            for limit in (1,len(expected)//2,len(expected)-1,len(expected),len(expected)+5):
                encoded=fixed._encode_chat(tok,bare,truncation=True,padding="max_length",max_length=limit).input_ids
                oracle=expected[-limit:] if side=="left" else expected[:limit]
                fill=[tok.pad_token_id]*(limit-len(oracle))
                assert encoded==(fill+oracle if pad=="left" else oracle+fill),(repr(s),side,pad,limit)
                edge_checks+=1
    tok.truncation_side=tok.padding_side="right"
    d=rows_file(tmp/"preference.jsonl",[dict(chosen=conv("value?","    return 23"),rejected=conv("value?","    return 41"))])
    db,da=[sized(m,d,tok,"dpo",96) for m in (original,fixed)]
    before,after=sample(db,0,False),sample(da,0,False)
    for arm,num in (("chosen",23),("rejected",41)):
        assert before["mask_"+arm].sum().item()==0
        active=after["mask_"+arm].bool()
        assert tok.decode(after["y_"+arm][active].tolist())==f"    return {num}"+end
    return dict(encoding_controls=edge_checks,multiturn_decoded=decoded,dpo_pair={
        arm:[before["mask_"+arm].sum().item(),after["mask_"+arm].sum().item()] for arm in ("chosen","rejected")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True)
    with tempfile.TemporaryDirectory() as scratch:
        root=Path(scratch)
        result=dict(upstream=BASE,dataset=DATA,edges=boundaries(tok,root),
                    body_labels=check_human(tok,root),public_controls=public_controls(tok,root),
                    public_instruction_data=instruction_data(tok,root))
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("PASS",result["body_labels"]["rows"],"bodies,",result["edges"]["encoding_controls"],"boundary controls",
          [(k,v["rows"]) for k,v in result["public_controls"].items() if "rows" in v],flush=True)
