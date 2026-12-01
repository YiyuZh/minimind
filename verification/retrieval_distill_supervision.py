"""Measure the native CE/KL directions at the first visible answer token before training."""
import hashlib
import json
from pathlib import Path
import random
import sys


def main(root):
    tree=root/"trees"/"retrieval-final-e1483d12"
    sys.path.insert(0,str(tree))
    from dataset.lm_dataset import SFTDataset
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    from trainer.train_distillation import distillation_loss
    from transformers import AutoTokenizer
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    tokenizer=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    path=root/"validation-inputs"/"retrieval-train-order-17.jsonl"
    data=SFTDataset(str(path),tokenizer,max_length=160)
    native=json.loads((root/"results"/"retrieval-checkpoints"/"native-trial.json").read_text(encoding="utf-8"))
    def load(name,moe):
        p=root/"weights"/name
        with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==native["official_weight_sha256"][name]
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=moe))
        model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
        return model.to("cuda").eval()
    student=load("full_sft_768.pth",False)
    teacher=load("full_sft_768_moe.pth",True)
    rows=[]
    for i in range(len(data)):
        ids,labels=data[i]
        gold=data.samples[i]["conversations"][-1]["content"]
        target=tokenizer.encode(gold,add_special_tokens=False)
        suffix=target+[tokenizer.eos_token_id]
        ys=labels.tolist()
        starts=[j for j in range(1,len(ys)-len(suffix)+1) if ys[j:j+len(suffix)]==suffix]
        assert len(starts)==1,(i,gold,starts)
        rows.append((ids,starts[0],target[0],gold))
    details=[]
    checked=False
    temperature=1.5
    for pos in range(0,len(rows),8):
        batch=rows[pos:pos+8]
        ids=torch.stack([x[0] for x in batch]).cuda()
        contexts=torch.tensor([x[1]-1 for x in batch],device="cuda")
        gold_ids=torch.tensor([x[2] for x in batch],device="cuda")
        ix=torch.arange(len(batch),device="cuda")
        with torch.no_grad():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                st=student(ids).logits[ix,contexts].float()
            te=teacher(ids).logits[ix,contexts].float()
            st1,te1=st.softmax(-1),te.softmax(-1)
            stt,tet=(st/temperature).softmax(-1),(te/temperature).softmax(-1)
            ce=st1[ix,gold_ids]-1
            kl=temperature*(stt[ix,gold_ids]-tet[ix,gold_ids])
        if not checked:
            s=st[:1].detach().requires_grad_(True)
            actual_ce=torch.autograd.grad(F.cross_entropy(s,gold_ids[:1]),s)[0][0,gold_ids[0]]
            actual_kl=torch.autograd.grad(distillation_loss(s,te[:1],temperature),s)[0][0,gold_ids[0]]
            torch.testing.assert_close(ce[0],actual_ce)
            torch.testing.assert_close(kl[0],actual_kl)
            checked=True
        for j,(_,start,token,expected) in enumerate(batch):
            details.append({"line":pos+j+1,"gold":expected,"answer_token_position":start,"gold_token_id":token,
                            "dense_gold_probability":st1[j,token].item(),"teacher_gold_probability":te1[j,token].item(),
                            "teacher_argmax_is_gold":te[j].argmax().item()==token,"d_ce":ce[j].item(),"d_kl":kl[j].item(),
                            "d_mixture":((ce[j]+kl[j])/2).item()})
    groups={}
    for name,wanted in (("answer_available",False),("missing",True)):
        selected=[r for r in details if (r["gold"]=="资料不足")==wanted]
        n=len(selected)
        groups[name]={"positions":n,"kl_opposes_ce_on_gold":sum(r["d_kl"]>0 for r in selected),
                      "mixed_gradient_decreases_gold_logit":sum(r["d_mixture"]>0 for r in selected),
                      "teacher_argmax_is_gold":sum(r["teacher_argmax_is_gold"] for r in selected),
                      "mean_teacher_gold_probability":sum(r["teacher_gold_probability"] for r in selected)/n,
                      "mean_dense_gold_probability":sum(r["dense_gold_probability"] for r in selected)/n}
    assert len(details)==160 and checked
    out={"temperature":temperature,"alpha":0.5,"model_state":"before updates","groups":groups,
         "method":"First visible gold answer token identified with its complete answer and EOS inside the actual supervised labels. The gradient is for the corresponding student logit before averaging over supervised positions. Teacher forward is fp32; student uses bf16 autocast, matching the native trainer. One row is checked against autograd for native CE and distillation_loss.",
         "details":details}
    (root/"results"/"retrieval-final-e1483d12"/"teacher-supervision.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(groups,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
