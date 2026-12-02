"""Freeze an independent confirmation panel for restoring genuine endings to the loss."""
import hashlib
import json
from pathlib import Path
import sys

from cross_plan import band, dump, sha, SOURCE, PRIOR
from cross_train import PLAN_SHA, file_sha


def main(root, tree):
    from transformers import AutoTokenizer
    base=root/"results/pretrain-context-study"
    out=base/"confirmation/inputs"
    out.mkdir(parents=True,exist_ok=True)
    p1=base/"inputs/plan.json"
    prev=root/"results/pretrain-window-study/inputs/plan.json"
    sample=root/"validation-inputs/pretrain-sample.jsonl"
    assert file_sha(p1)==PLAN_SHA and file_sha(prev)==PRIOR and file_sha(sample)==SOURCE
    first=json.loads(p1.read_bytes())
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    docs={}
    groups={"natural":[],"cut":[]}
    markers=set(tok.all_special_ids)
    for line in sample.read_text("utf8").splitlines():
        text=json.loads(line)["text"]
        h=sha(text.encode())
        if h in docs:
            continue
        ids=tuple(tok.encode(text,add_special_tokens=False))
        docs[h]=(text,ids)
        if len(ids)>64:
            b="cut" if len(ids)>338 else "natural"
            if b=="natural" or ids[338] not in markers:
                groups[b].append(h)
    excluded={key for keys in groups.values() for key in sorted(keys)[:144]}
    excluded.update(r["sha256"] for rows in json.loads(prev.read_bytes())["rows"].values() for r in rows)
    first_keys={r["sha256"] for rows in (first["train"],first["held"]) for r in rows}
    excluded.update(first_keys)
    assert len(excluded)==1040
    used={docs[k][1] for k in excluded}
    shared={ids[i:i+32] for k in first_keys for ids in (docs[k][1],) for i in range(len(ids)-31)}
    candidates={g:[] for g in ("short","near","long","extended")}
    for h,(_,ids) in docs.items():
        g=band(len(ids))
        if not g or ids in used or h in excluded or markers.intersection(ids):
            continue
        used.add(ids)
        candidates[g].append(h)
    held=[]
    rejected=0
    for g,count in (("short",48),("near",32),("long",48),("extended",16)):
        keep=[]
        for k in sorted(candidates[g],key=lambda h:sha(("minimind-end-confirm-v1/"+h).encode())):
            ids=docs[k][1]
            if any(ids[i:i+32] in shared for i in range(len(ids)-31)):
                rejected+=1
                continue
            keep.append({"sha256":k,"length":len(ids),"band":g})
            if len(keep)==count:
                break
        assert len(keep)==count,(g,len(keep))
        held.extend(keep)
    held.sort(key=lambda r:sha(("end-order/"+r["sha256"]).encode()))
    payload="".join(json.dumps({"text":docs[r["sha256"]][0]},ensure_ascii=False)+"\n" for r in held).encode()
    (out/"held.jsonl").write_bytes(payload)
    plan={"first_plan_sha256":PLAN_SHA,"sample_sha256":SOURCE,"training_file_sha256":first["files"]["train"],
          "excluded_documents":len(excluded),"shared_32_token_span_rejections":rejected,"held":held,
          "held_sha256":sha(payload),"seeds":first["seeds"],"prefix_lengths":first["prefix_lengths"],"horizon":16,
          "controls":["official","fixed","mixed"],"new_arms":["restore","double","restore_double"],
          "training":"Reuse the same 192 training documents, batches, seeds, optimizer, starting weights and mixed native widths. Restore changes each clipped near-ending document by replacing its last previously supervised content target with its true EOS after all real intervening text. All earlier supervised positions retain identical true contexts. Double makes each genuine EOS count twice and redistributes one unit over that row's other supervised targets. Every counted target retains positive weight. The total loss weight and count per update match mixed. Run the full factorial on mixed: neither, restore, double, both.",
          "registered_primary":"On the 144 fresh documents, restore_double versus the original fixed widths is the single primary comparison. Require early EOS reduction at prefix 339 of at least 20 percentage points in EACH seed, and mean short EOS NLL delta <=0.10, near EOS delta <=0.15 and whole continuous NLL delta <=0.05 nats. Evaluate every intervention even if this fails. Fixed and mixed logit weights are reused unchanged.",
          "guards":"Native greedy 16 steps at nine lengths, matched reference NLL, EOS top1 on gold future contexts, natural ends on 48 short/32 near docs, all-target continuous NLL. Original official pretrain scored independently. No selection from the new held set. The first held panel served as development evidence for this follow-up."}
    dump(out/"plan.json",plan)
    print("frozen-confirmation",file_sha(out/"plan.json"),"rows",len(held),"skipped shingle",rejected,flush=True)


if __name__=="__main__":
    main(*[Path(s).resolve() for s in sys.argv[1:]])
