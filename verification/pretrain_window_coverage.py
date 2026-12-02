"""Count distinct true document targets exposed by two prefix windows or by a prefix and suffix."""
import hashlib
import json
import os
from pathlib import Path
import sys


def main(sample,tree,path):
    tree=tree.resolve()
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    sys.path.insert(0,str(tree))
    import datasets
    from dataset.lm_dataset import PretrainDataset
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    right=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True,truncation_side="right")
    left=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True,truncation_side="left")
    report={"sample_sha256":hashlib.sha256(sample.read_bytes()).hexdigest(),"lengths":{}}
    for name,file in (("loader",tree/"dataset/lm_dataset.py"),("tokenizer",tree/"model/tokenizer.json")):
        raw=file.read_bytes()
        report[name+"_sha256"]=hashlib.sha256(raw).hexdigest()
        report[name+"_lf_sha256"]=hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()
    for size in (340,768):
        prefix=PretrainDataset(str(sample),right,max_length=size)
        suffix=PretrainDataset(str(sample),left,max_length=size)
        sums={k:0 for k in ("rows","valid_content_targets","valid_eos_targets","fixed_unique_content",
                            "mixed_unique_content","fixed_eos_docs","mixed_eos_docs","fixed_total_supervised",
                            "mixed_total_supervised","docs_with_unseen_middle_after_mixed")}
        for i,row in enumerate(prefix.samples):
            content=right.encode(row["text"],add_special_tokens=False)
            complete=[right.bos_token_id,*content,right.eos_token_id]
            valid={j for j,t in enumerate(complete) if j and t!=right.pad_token_id}
            sets=[]
            for data,start in ((prefix,0),(suffix,max(0,len(complete)-size))):
                expected=complete[start:start+size]
                inp,labels=data[i]
                assert inp.tolist()==expected+[right.pad_token_id]*(size-len(expected))
                assert labels.tolist()==[t if t!=right.pad_token_id else -100 for t in expected]+[-100]*(size-len(expected))
                positions={start+j for j in range(1,len(expected)) if labels[j].item()!=-100}
                assert positions.issubset(valid)
                sets.append(positions)
            first,last=sets
            eos=len(complete)-1
            content_positions=valid-{eos}
            mixed=first|last
            sums["rows"]+=1
            sums["valid_content_targets"]+=len(content_positions)
            sums["valid_eos_targets"]+=eos in valid
            sums["fixed_unique_content"]+=len(first&content_positions)
            sums["mixed_unique_content"]+=len(mixed&content_positions)
            sums["fixed_eos_docs"]+=eos in first
            sums["mixed_eos_docs"]+=eos in mixed
            sums["fixed_total_supervised"]+=2*len(first)
            sums["mixed_total_supervised"]+=len(first)+len(last)
            sums["docs_with_unseen_middle_after_mixed"]+=bool(content_positions-mixed)
        report["lengths"][str(size)]=sums
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(report["lengths"],flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
