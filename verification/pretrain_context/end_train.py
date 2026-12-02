"""Test genuine-end target replacement and a row-balanced EOS loss, using the original trainer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from cross_plan import dump
from cross_train import combine, file_sha, tensor_sha, train


def execute(args, study, first, confirmation):
    import datasets
    import torch
    import torch.nn.functional as F
    sys.path.insert(0,str(args.tree))
    from model.model_minimind import MiniMindForCausalLM
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(args.tree/"model"),local_files_only=True)
    work=study/"confirmation/fit/arms"/args.variant
    (work/"inputs").mkdir(parents=True,exist_ok=True)
    data=work/"inputs/train.jsonl"
    source=study/"inputs/train.jsonl"
    if not data.exists():
        shutil.copyfile(source,data)
    assert file_sha(data)==confirmation["training_file_sha256"]
    eligible={}
    seen={}
    for idx,(meta,line) in enumerate(zip(first["train"],data.read_text("utf8").splitlines(),strict=True)):
        body=tok.encode(json.loads(line)["text"],add_special_tokens=False)
        seq=[tok.bos_token_id,*body,tok.eos_token_id]
        widths=(296,384) if meta["band"] in ("long","extended") else (340,)
        for width in widths:
            crop=seq[:width]
            key=tuple(crop+[tok.pad_token_id]*(400-len(crop)))
            seen.setdefault(key,set()).add(idx)
            if meta["band"]=="near" and len(seq)>340:
                eligible[key]=seq
    assert eligible and all(len(seen[k])==1 for k in eligible)
    restore=args.variant in ("restore","restore_double")
    double=args.variant in ("double","restore_double")
    loader=torch.utils.data.DataLoader
    native_forward=MiniMindForCausalLM.forward
    batches=[]
    loss_checks=[]
    native_reduction=[]
    def ending_loader(*params,collate_fn,**kwargs):
        def collate(items):
            x,y=collate_fn(items)
            replaced=0
            before=y[:,1:].ne(-100).sum(1)
            for row in range(len(x)):
                seq=eligible.get(tuple(x[row].tolist()))
                if restore and seq is not None:
                    end=len(seq)-1
                    assert 340<=end<400 and y[row,339].item()==seq[339] and y[row,end].item()==-100
                    x[row,:end+1]=torch.tensor(seq)
                    y[row,339]=-100
                    y[row,end]=tok.eos_token_id
                    replaced+=1
            after=y[:,1:].ne(-100).sum(1)
            assert torch.equal(before,after)
            batches.append({"targets":int(after.sum()),"eos":int(y[:,1:].eq(tok.eos_token_id).sum()),
                "restored":replaced,"input_and_labels":combine([tensor_sha(x),tensor_sha(y)])})
            return x,y
        return loader(*params,collate_fn=collate,**kwargs)
    def balanced_forward(self,input_ids,labels=None,**kwargs):
        out=native_forward(self,input_ids,labels=labels,**kwargs)
        if labels is None:
            return out
        shifted=labels[:,1:].contiguous()
        logits=out.logits[:,:-1,:].contiguous().float()
        nll=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),shifted.reshape(-1),ignore_index=-100,reduction="none").reshape_as(shifted)
        valid=shifted.ne(-100)
        ends=shifted.eq(tok.eos_token_id)
        num=valid.sum(1)
        has=ends.any(1)
        assert (ends.sum(1)<=1).all() and (num>2).all()
        eos_total=(nll*ends).sum(1)
        other_total=(nll*(valid & ~ends)).sum(1)
        correction=((eos_total-other_total/(num-1))*has).sum()/num.sum()
        native_loss=out.loss
        out.loss=native_loss+correction
        with torch.no_grad():
            # Check the explicit weights with a separate FP64 reduction for every batch.
            w=torch.ones_like(nll,dtype=torch.float64)
            w=torch.where(has[:,None],1.-1./(num[:,None].double()-1),w)
            w=torch.where(ends,2.,w)*valid
            assert torch.allclose(w.sum(1),num.double(),atol=1e-9,rtol=0) and w[valid].min()>0
            ordinary=nll.double().sum().item()/num.sum().item()
            weighted=(nll.double()*w).sum().item()/num.sum().item()
            # Preserve the native mean reduction. Validate only the added correction
            # against explicit weights and record the native reduction difference separately.
            error=abs((weighted-ordinary)-correction.item())
            assert error<2e-5,error
            loss_checks.append(error)
            native_reduction.append(abs(native_loss.item()-ordinary))
        return out
    torch.utils.data.DataLoader=ending_loader
    if double:
        MiniMindForCausalLM.forward=balanced_forward
    train(SimpleNamespace(root=args.root,tree=args.tree,arm="mixed",seed=args.seed),work,first)
    folder=work/"trials"/("mixed-"+str(args.seed))
    inner=json.loads((folder/"result.json").read_bytes())
    original=json.loads((study/"matrix.json").read_bytes())["trials"]["mixed-"+str(args.seed)]
    # All unmodified sampler rows and positions must match the previously trained mixed control.
    assert inner["batches"]==original["batches"] and len(batches)==48
    assert len(loss_checks)==(48 if double else 0)
    for observed,base in zip(batches,original["batches"],strict=True):
        assert observed["targets"]==base["n"] and observed["eos"]==base["true_eos"]+observed["restored"]
    assert sum(i["restored"] for i in batches)==(2*len(eligible) if restore else 0)
    record={k:inner[k] for k in ("seed","sha256","duration_seconds","peak_cuda_allocated","peak_cuda_reserved","peak_process_rss")}
    record.update({"variant":args.variant,"batches":batches,"eligible_clipped_ends_per_epoch":len(eligible),
        "maximum_weight_correction_reference_error":max(loss_checks) if double else None,
        "maximum_native_mean_vs_per_token_fp64_error":max(native_reduction) if double else None})
    dump(folder/"actual.json",record)


def main(args):
    study=args.root/"results/pretrain-context-study"
    path=study/"confirmation/inputs/plan.json"
    first=json.loads((study/"inputs/plan.json").read_bytes())
    conf=json.loads(path.read_bytes())
    assert conf["first_plan_sha256"]==file_sha(study/"inputs/plan.json")
    if args.variant:
        execute(args,study,first,conf)
        return
    base=study/"confirmation"
    receipt={"confirmation_plan_sha256":file_sha(path),"first_matrix_sha256":file_sha(study/"matrix.json"),
             "runner_sha256":file_sha(Path(__file__)),"trials":{}}
    (base/"fit").mkdir(exist_ok=True)
    stamp=base/"fit/configuration.json"
    sig={k:v for k,v in receipt.items() if k!="trials"}
    if stamp.exists():
        assert sig==json.loads(stamp.read_bytes())
    else:
        dump(stamp,sig)
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",HF_HUB_OFFLINE="1",
             TOKENIZERS_PARALLELISM="false",PYTHONIOENCODING="utf8")
    for seed in conf["seeds"]:
        for arm in conf["new_arms"]:
            folder=base/"fit/arms"/arm/"trials"/("mixed-"+str(seed))
            folder.mkdir(parents=True,exist_ok=True)
            record=folder/"actual.json"
            if not record.exists():
                with (folder/"run.log").open("w",encoding="utf8") as f:
                    p=subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(args.root),str(args.tree),
                                      "--variant",arm,"--seed",str(seed)],env=env,stdout=f,stderr=subprocess.STDOUT)
                if p.returncode:
                    raise RuntimeError((folder/"run.log").read_text("utf8",errors="replace")[-2600:])
            row=json.loads(record.read_bytes())
            assert file_sha(folder/"step_768.pth")==row["sha256"]
            receipt["trials"][arm+"-"+str(seed)]=row
            print(arm,seed,"verified",row["duration_seconds"],flush=True)
    dump(base/"matrix.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=lambda v:Path(v).resolve())
    p.add_argument("tree",type=lambda v:Path(v).resolve())
    p.add_argument("--variant",choices=["restore","double","restore_double"])
    p.add_argument("--seed",type=int)
    main(p.parse_args())
