"""Freeze document-disjoint native pretraining inputs and outcomes before any training run."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter


WIDTH = 340
SOURCE_SHA = "ab8f794b49f9a542784f831bf39b398e4ef89c71f590ecd446ae7767e78f7acd"
WEIGHT_SHA = "0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"
PARENT = "2d2c963c9b41c14f9a9d2173ba15800b9af7213e"
GROUPS = ("natural","long","extended")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


def main(sample,tree,out):
    from transformers import AutoTokenizer
    assert digest(sample.read_bytes())==SOURCE_SHA
    tokenizer=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    special=set(tokenizer.all_special_ids)
    out.mkdir(parents=True,exist_ok=True)
    docs={}
    previous={"cut":[],"natural":[]}
    for raw in sample.read_text(encoding="utf-8").splitlines():
        txt=json.loads(raw)["text"]
        key=digest(txt.encode())
        if key in docs:continue
        tokens=tuple(tokenizer.encode(txt,add_special_tokens=False))
        docs[key]=(txt,tokens)
        if len(tokens)>64:
            g="cut" if len(tokens)>338 else "natural"
            if g!="cut" or tokens[338] not in special:previous[g].append(key)
    old={k for rows in previous.values() for k in sorted(rows)[:144]}
    groups={g:[] for g in GROUPS}
    seen={docs[k][1] for k in old}
    for key,(_,ids) in docs.items():
        if key in old or len(ids)<16 or special.intersection(ids) or ids in seen:continue
        seen.add(ids)
        group="natural" if len(ids)<=338 else ("extended" if len(ids)>677 else "long")
        groups[group].append(key)
    total=sum(map(len,groups.values()))
    train_counts={g:320*len(v)//total for g,v in groups.items()}
    remainders=sorted(groups,key=lambda g:(-(320*len(groups[g])%total),g))
    for g in remainders[:320-sum(train_counts.values())]:train_counts[g]+=1
    held_counts={"natural":48,"long":32,"extended":16}
    splits={"train":[],"held":[]}
    for g,v in groups.items():
        v.sort(key=lambda k:digest(("minimind-window-transfer-v1/"+k).encode()))
        a,b=train_counts[g],held_counts[g]
        assert len(v)>=a+b and a>0
        for split,keys in (("train",v[:a]),("held",v[a:a+b])):
            splits[split].extend({"sha256":k,"length":len(docs[k][1]),"band":g} for k in keys)
    assert not ({x["sha256"] for x in splits["train"]}&{x["sha256"] for x in splits["held"]})
    ordered={k:sorted(v,key=lambda z:digest(("minimind-window-order/"+z["sha256"]).encode())) for k,v in splits.items()}
    files={}
    for split,rows in ordered.items():
        payload="".join(json.dumps({"text":docs[row["sha256"]][0]},ensure_ascii=False)+"\n" for row in rows).encode()
        (out/(split+".jsonl")).write_bytes(payload)
        files[split]=digest(payload)
    shingles={ids[i:i+32] for r in ordered["train"] for ids in (docs[r["sha256"]][1],) for i in range(len(ids)-31)}
    overlap=sum(any(ids[i:i+32] in shingles for i in range(len(ids)-31)) for r in ordered["held"] for ids in (docs[r["sha256"]][1],))
    plan={"source_sha256":SOURCE_SHA,"official_weight_sha256":WEIGHT_SHA,"parent":PARENT,"width":WIDTH,
          "excluded_previous_document_hashes":len(old),"eligible":{g:len(v) for g,v in groups.items()},
          "train_counts":train_counts,"held_counts":held_counts,"held_documents_sharing_a_32_token_span":overlap,
          "rows":ordered,"files":files,"seeds":[17,42,73],"arms":["PP","PT","TT","TP"],
          "training":"Official 64M Dense pretraining checkpoint. Two native epochs, 320 documents/epoch, 8 per batch, accumulation 1, 80 AdamW updates, BF16 autocast, learning rate 1e-5, native cosine schedule, deterministic algorithms. P=prefix, T=suffix. PP/PT share the first-epoch inputs; TT/TP share the other first epoch. Natural documents are identical across arms.",
          "primary":"PT versus PP at fixed seed: true EOS negative log likelihood on the 48 long held documents and content NLL on the final 32 tokens of those documents. Lower is better. Report all three seeds and the official starting checkpoint.",
          "guards":"Whole held-corpus next-token NLL, short EOS NLL, prefix boundary next-token NLL/accuracy/EOS probability, middle content beyond two end windows. Actual early EOS in 16 greedy tokens for long prefixes with at least 16 true content tokens remaining.",
          "controls":"TT and TP distinguish coverage from which side was seen last. Compare the candidate default to the parent with seed 42 at both epochs. Check an actual interrupted-and-resumed run. Per-document losses, counts and generation fingerprints are retained.",
          "scoring":"FP32 native checkpoint at inference. Causal windows with a 170-token stride after the first window score each held shifted target exactly once. Only real document boundaries carry EOS or BOS. Equal document and token-weighted summaries are distinguishable. Select no checkpoint or sampling setting using held outcomes.",
          "limits":"Sampling describes the eight frozen official byte ranges. Held documents are disjoint from these continued-training runs. Original official pretraining may already have seen these texts. This experiment tests two passes and a 340-token window; interior rotation beyond two epochs is separately verified."}
    write_json(out/"plan.json",plan)
    print("frozen",digest((out/"plan.json").read_bytes()),train_counts,held_counts,"overlap32",overlap,flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
