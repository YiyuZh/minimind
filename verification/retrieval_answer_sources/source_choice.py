"""Locate the first empty-list versus visible-source decision in the trained native checkpoints."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import zipfile

from real_train import archive_tree,EVALUATOR,read,save,sha


def main(root,study):
    tree=archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    encode=lambda text:tok.encode(text,add_special_tokens=False)
    candidates=[encode(json.dumps({"sources":ids,"answer":"资料不足"},ensure_ascii=False,separators=(",",":")))
                for ids in ([],["A"],["B"],["C"])]
    cut=next(i for i,v in enumerate(zip(*candidates)) if len(set(v))>1)
    common=candidates[0][:cut]
    empty=candidates[0][cut]
    cited=sorted({v[cut] for v in candidates[1:]})
    assert empty not in cited and common
    cases=read(study/"reports/ce-42.json")["cases"][:96]
    sample=[(q["id"],order,q["runs"][order]["prompt"]) for q in cases for order in ("ranked","reversed")]
    assert len(set(c["id"] for c in cases))==96
    trains=read(study/"training.json")["runs"]
    result={"evaluator":EVALUATOR,"study":"Post-hoc fixed-prefix diagnostic on all ten trained models and all 48 held question pairs. For the compact JSON serialization used in training, compare the mass of distinct first nonempty-list tokens to the first empty-list token after their shared prefix. A margin above zero favors citing a displayed source at this decision. The full JSON may generate another token or use another serialization.",
            "script_sha256":sha(Path(__file__)),"prefix_token_ids":common,"empty_token_id":empty,"nonempty_token_ids":cited,
            "prefix_text":tok.decode(common),"comparison_tokens":{"empty":tok.decode([empty]),"nonempty":[tok.decode([t]) for t in cited]},"models":{}}
    cache=[torch.tensor([encode(text)+common],device="cuda") for _,_,text in sample]
    for tag,fit in trains.items():
        weight=study/"weights"/tag/("trial_768_moe.pth" if fit["moe"] else "trial_768.pth")
        assert sha(weight)==fit["weight"]
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=fit["moe"]))
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
        model=model.half().to("cuda").eval()
        raw=read(study/"raw"/(tag+".json"))
        metrics={}
        by_kind={key:[] for key in ("yes","missing")}
        counts=Counter()
        with torch.inference_mode():
            for (qid,order,prompt),ids in zip(sample,cache,strict=True):
                g=raw[qid][order]
                assert hashlib.sha256(prompt.encode()).hexdigest()==g["prompt_sha256"]
                logits=model(ids,attention_mask=torch.ones_like(ids),logits_to_keep=1).logits[0,-1].float()
                margin=(logits[cited].logsumexp(dim=0)-logits[empty]).item()
                actual=encode(g["raw"])
                canonical=len(actual)>cut and actual[:cut]==common and actual[cut] in [empty,*cited]
                observed=actual[cut] if canonical else None
                top=int(logits.argmax())
                counts["observations"]+=1
                counts["canonical_observed"]+=canonical
                counts["observed_empty"]+=canonical and observed==empty
                counts["matches_greedy_replay"]+=canonical and observed==top
                by_kind[qid.rsplit("-",1)[1]].append(margin)
                metrics.setdefault(qid,{})[order]=dict(margin=round(margin,7),observed_token=observed,conditional_top=top)
        diffs=[]
        for yes in [c["id"] for c in cases if c["id"].endswith("-yes")]:
            a=metrics[yes]
            b=metrics[yes[:-3]+"missing"]
            gains=[a[o]["margin"]-b[o]["margin"] for o in a]
            diffs.extend(gains)
            counts["positive_above_missing_both"]+=all(x>0 for x in gains)
            counts["correct_branch_both_orders"]+=all(a[o]["margin"]>0 and b[o]["margin"]<0 for o in a)
        counts["citing_preferred_yes"]=sum(x>0 for x in by_kind["yes"])
        counts["citing_preferred_missing"]=sum(x>0 for x in by_kind["missing"])
        result["models"][tag]=dict(weight=fit["weight"],counts=dict(counts),median_margin={k:median(v) for k,v in by_kind.items()},
                                  median_paired_shift=median(diffs),cases=metrics)
        del model
        torch.cuda.empty_cache()
        print(tag,dict(counts),flush=True)
    save(study/"source-choice.json",result)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
