"""Match native SFT lengths, then rank candidate training families using the frozen teacher."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from teacher_retrieval_cases import EVALUATOR, FIELDS, variants, write_jsonl


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path, value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    temp.replace(path)


def main(root):
    root=root.resolve()
    tree=root/"trees"/("retrieval-final-"+EVALUATOR[:8])
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from scripts.eval_retrieval import make_messages, DEFAULT_INSTRUCTION, score_continuations
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    from eval_llm import init_model
    torch.set_num_threads(2)
    work=root/"results"/"teacher-selection"
    inputs=work/"inputs"
    plan=read(inputs/"plan.json")
    source=inputs/"train-units.jsonl"
    assert sha(source)==plan["files"]["train"]
    pool=[json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    by_id={u["id"]:u for u in pool}
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    encode=lru_cache(maxsize=65536)(lambda text:tuple(tok.encode(text,add_special_tokens=False)))
    ds=SFTDataset.__new__(SFTDataset)
    ds.tokenizer,ds.max_length=tok,192
    ds.bos_id=list(encode(tok.bos_token+"assistant\n"))
    ds.eos_id=list(encode(tok.eos_token+"\n"))
    cohorts=defaultdict(lambda:defaultdict(list))
    prompts,records={},{}
    for unit in pool:
        signature=[]
        items=[]
        batch_prompts=[]
        for side,world,order,case,docs,gold in variants(unit):
            m=make_messages(case,docs,DEFAULT_INSTRUCTION)
            conversation=m+[{"role":"assistant","content":gold}]
            items.append({"conversations":conversation})
            rendered=ds.create_chat_prompt(conversation)
            for retained in (False,True):
                text=post_processing_chat(rendered,remove_empty_think=not retained)
                suffix=gold+tok.eos_token+"\n"
                assert text.endswith(suffix)
                prefix=text[:-len(suffix)]
                ids=encode(text)
                assert ids==encode(prefix)+encode(gold)+encode(tok.eos_token+"\n")
                assert len(ids)<=ds.max_length and tok(text).input_ids==list(ids)
                padded=list(ids)+[tok.pad_token_id]*(ds.max_length-len(ids))
                labels=ds.generate_labels(padded)[1:]
                signature.append((len(ids),sum(t!=-100 for t in labels)))
                assert labels[len(encode(prefix))-1:len(encode(prefix))-1+len(encode(gold))]==list(encode(gold))
                if order<2:
                    batch_prompts.append((side,world,order,retained,prefix))
        key=(unit["kind"],unit["value_id"])
        cohorts[key][tuple(signature)].append(unit["id"])
        prompts[unit["id"]]=batch_prompts
        records[unit["id"]]=items
    eligible={}
    controls={}
    rng=random.Random(1202)
    for stratum,buckets in sorted(cohorts.items()):
        signature,keys=min(buckets.items(),key=lambda x:(-len(x[1]),x[0]))
        name=f"{stratum[0]}-{stratum[1]}"
        eligible[name]=dict(units=sorted(keys),signature=signature)
        assert len(keys)>=2,(name,len(keys))
        controls[name]=rng.choice(sorted(keys))
    selection={"plan_sha256":sha(inputs/"plan.json"),"eligible":eligible,"controls_drawn_before_scoring":controls}
    save(work/"match.json",selection)
    print("matched before teacher",sum(len(e["units"]) for e in eligible.values()),"/",len(pool),flush=True)
    expected=read(root/"results/retrieval-checkpoints/native-trial.json")["official_weight_sha256"]
    weights=root/"weights"
    assert sha(weights/"full_sft_768_moe.pth")==expected["full_sft_768_moe.pth"]
    args=SimpleNamespace(load_from=str(tree/"model"),save_dir=str(weights),weight="full_sft",hidden_size=768,
                         num_hidden_layers=8,use_moe=1,inference_rope_scaling=False,device="cuda",lora_weight="None")
    teacher,_=init_model(args)
    teacher.eval()
    per_unit={}
    cache=work/"scalar-scores"
    cache.mkdir(exist_ok=True)
    stamp={"plan":selection["plan_sha256"], "teacher":expected["full_sft_768_moe.pth"], "runner":sha(Path(__file__))}
    for group in eligible.values():
        for uid in group["units"]:
            unit=by_id[uid]
            choices=FIELDS[unit["kind"]][1][unit["value_id"]]
            dst=cache/(uid+".json")
            if dst.exists():
                rec=read(dst)
                assert rec["stamp"]==stamp and rec["id"]==uid and len(rec["cells"])==16
                per_unit[uid]=rec["cells"]
                continue
            cells={}
            for side,world,order,retained,prefix in prompts[uid]:
                key=f"{side}{world}{order}{int(retained)}"
                result=score_continuations(teacher,tok,"cuda",prefix,choices)
                assert "scores" in result and len(result["scores"])==2
                cells[key]=result["scores"]
            save(dst,{"id":uid,"stamp":stamp,"cells":cells})
            per_unit[uid]=cells
            if len(per_unit)%50==0:
                print("scalar native teacher scores",len(per_unit),flush=True)
    metrics={}
    for uid,cells in per_unit.items():
        margins={}
        for key,entries in cells.items():
            correct=int(key[0])^int(key[1])
            margins[key]=entries[correct]["log_probability"]-entries[1-correct]["log_probability"]
        shifts=[]
        for side in (0,1):
            for order in (0,1):
                shifts.append(sum(weight*(margins[f"{side}0{order}{r}"]+margins[f"{side}1{order}{r}"])/2
                                  for r,weight in ((0,.8),(1,.2))))
        metrics[uid]={"strict":min(margins.values())>0, "worst_shift":min(shifts),"shifts":shifts,
                      "correct_cells":sum(v>0 for v in margins.values()), "min_margin":min(margins.values())}
    primary={k:min(g["units"],key=lambda u:(not metrics[u]["strict"],-metrics[u]["worst_shift"],u)) for k,g in eligible.items()}
    proof={**selection,"teacher_weight_sha256":expected["full_sft_768_moe.pth"], "native_candidate_scores":per_unit,
           "metrics":metrics,"ranked":primary,"scoring":"unmodified native score_continuations, single sequence per forward","training_files":{}}
    for label,choices in (("ranked",primary),("random",controls)):
        rows=[example for k in sorted(eligible) for example in records[choices[k]]]
        assert len(rows)==200 and sum(r["conversations"][-1]["content"]=="资料不足" for r in rows)==40
        proof["training_files"][label]=write_jsonl(inputs/(label+"-train.jsonl"),rows)
    for a,b in zip((r for k in sorted(eligible) for r in records[primary[k]]),
                   (r for k in sorted(eligible) for r in records[controls[k]]),strict=True):
        assert a["conversations"][-1]==b["conversations"][-1]
    save(work/"selection.json",proof)
    print("strict",sum(m["strict"] for m in metrics.values()),"positive worst",sum(m["worst_shift"]>0 for m in metrics.values()),
          "matched",len(metrics),"shared",sum(primary[k]==controls[k] for k in primary),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
