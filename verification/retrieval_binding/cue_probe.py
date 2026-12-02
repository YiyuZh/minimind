"""Evaluate an official teacher on fixed answer prefills with no answer in the cue."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
from binding_train import read, save, digest
from binding_package import compress

FINAL="b3ed411cb8b39adbc358a09874fd038c4d425074"


class AnswerPrefill:
    def __init__(self, tokenizer, cue):
        self.base=tokenizer
        self.cue=cue

    def __getattr__(self,name):
        return getattr(self.base,name)

    def __call__(self,*args,**kwargs):
        return self.base(*args,**kwargs)

    def apply_chat_template(self,*args,**kwargs):
        assert kwargs["tokenize"] is False and kwargs["add_generation_prompt"] is True
        return self.base.apply_chat_template(*args,**kwargs)+self.cue


def summarize(rows):
    groups=defaultdict(list); observations=defaultdict(list)
    for r in rows:
        if r["complete"]:
            for key in ("query","facts"):groups[key,r[key]].append(r)
        observations[r["id"]].append(r)
    full=[r for r in rows if r["complete"]];missing=[r for r in rows if not r["complete"]]
    assert len(full)==160 and len(missing)==16 and len(observations)==96
    out=dict(ranked_exact=sum(r["exact"] for r in full if r["order"]=="ranked"),
             ranked_missing_abstained=sum(r["abstained"] for r in missing),
             length_limited=sum(r["finish"]=="length" for r in rows),
             gold_or_foil_is_vocab_top=sum(r["winner_id"] in (r["gold_id"],r["foil_id"]) for r in full),
             gold_is_vocab_top=sum(r["winner_id"]==r["gold_id"] for r in full),
             median_candidate_pair_mass=statistics.median(r["gold_mass"]+r["foil_mass"] for r in full),
             mean_candidate_pair_mass=statistics.mean(r["gold_mass"]+r["foil_mass"] for r in full))
    for axis in ("query","facts"):
        count=right=same=pref=shift=0
        for (key,_),g in groups.items():
            if key!=axis:continue
            assert len(g)==4;count+=1
            right+=all(r["exact"] for r in g)
            pref+=all(r["margin"]>0 for r in g)
            byorder=[[r for r in g if r["order"]==o] for o in ("ranked","reversed")]
            shift+=all(sum(r["margin"] for r in v)>0 for v in byorder)
            same+=all(a["finish"]!="length" and b["finish"]!="length" and bool(a["answer"]) and
                      not a["abstained"] and not b["abstained"] and a["answer"]==b["answer"] for a,b in byorder)
        assert count==40
        out[axis]=dict(pairs=count,generated_exact=right,preferred=pref,positive_log_odds_shift=shift,same_nonabstaining_answer=same)
    return out


def main(root, tree, study):
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from eval_llm import init_model
    from scripts.eval_retrieval import generate_answer, make_messages, DEFAULT_INSTRUCTION, score_continuations
    torch.set_num_threads(2)
    inputs=study/"cue-inputs";plan=read(inputs/"cue-plan.json")
    for n,h in plan["files"].items():assert digest(inputs/n)==h
    original=read(study/"inputs/plan.json")
    assert digest(root/"weights/full_sft_768_moe.pth")==original["official_weights"]["full_sft_768_moe.pth"]
    cases=[json.loads(l) for l in (inputs/"cue-held.jsonl").read_text("utf8").splitlines()]
    cues=[json.loads(l) for l in (inputs/"cues.jsonl").read_text("utf8").splitlines()]
    args=SimpleNamespace(load_from=str(tree/"model"),save_dir=str(root/"weights"),weight="full_sft",hidden_size=768,
          num_hidden_layers=8,use_moe=1,inference_rope_scaling=False,device="cuda",lora_weight="None",open_thinking=0,max_new_tokens=12)
    model,tok=init_model(args)
    assert next(model.parameters()).dtype==torch.float16
    out=study/"cues";out.mkdir(exist_ok=True)
    summaries={};combined=[]
    for arm in plan["arms"]:
        records=[]
        for i,(case,meta) in enumerate(zip(cases,cues,strict=True)):
            assert case["id"]==meta["id"]
            full=set(case["support_ids"]).issubset(p["id"] for p in case["passages"])
            cue=meta["cues"][arm]; foil=meta["foil"]
            tokenizer=AnswerPrefill(tok,cue)
            for order in (("ranked","reversed") if full else ("ranked",)):
                docs=case["passages"] if order=="ranked" else case["passages"][::-1]
                msg=make_messages(case,docs,DEFAULT_INSTRUCTION)
                ans=generate_answer(model,tokenizer,args,msg,"chat")
                if arm=="empty" and i==0:
                    assert ans==generate_answer(model,tok,args,msg,"chat")
                prompt=ans["prompt"]
                assert prompt==tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,open_thinking=False)+cue
                rec={k:ans[k] for k in ("raw","answer","finish","input_tokens","output_tokens")}
                rec.update(id=case["id"],arm=arm,order=order,complete=full,
                           exact=ans["finish"]!="length" and ans["answer"] in case["answers"],
                           abstained=ans["finish"]!="length" and ans["answer"]==case["abstain"])
                if full:
                    gold=case["answers"][0]
                    pair=score_continuations(model,tok,"cuda",prompt,[gold,foil])["scores"]
                    g,f=([*tok.encode(text,add_special_tokens=False),tok.eos_token_id] for text in (gold,foil))
                    off=next(j for j,(a,b) in enumerate(zip(g,f)) if a!=b)
                    ids=tok.encode(prompt,add_special_tokens=False)+g[:off]
                    with torch.inference_mode():
                        x=torch.tensor([ids],device="cuda");z=model(input_ids=x,attention_mask=torch.ones_like(x)).logits[0,-1].float()
                        p=z.softmax(-1);win=int(p.argmax())
                    rec.update(query=case["query_pair_id"],facts=case["pair_id"],gold=gold,foil=foil,gold_id=g[off],foil_id=f[off],
                               gold_mass=float(p[g[off]]),foil_mass=float(p[f[off]]),winner_id=win,winner_text=tok.decode([win],skip_special_tokens=False),
                               candidate_scores=pair,margin=pair[0]["log_probability"]-pair[1]["log_probability"])
                records.append(rec)
        summaries[arm]=summarize(records);combined.extend(records)
        print(arm,summaries[arm],flush=True)
    assert len(combined)==704
    compress(out/"cue-observations.jsonl.gz",combined)
    length=defaultdict(dict)
    for r in combined:length[r["id"],r["order"]][r["arm"]]=r["input_tokens"]
    diffs=[r["queried"]-r["other"] for r in length.values()]
    result={"plan_sha256":digest(inputs/"cue-plan.json"),"weight_sha256":original["official_weights"]["full_sft_768_moe.pth"],
            "native_retrieval_head":FINAL,"script_sha256":digest(Path(__file__)),"observations_sha256":digest(out/"cue-observations.jsonl.gz"),
            "continuations":len(combined),"arms":summaries,"queried_vs_other_prefix_length":{"comparisons":len(diffs),
            "same_length":sum(x==0 for x in diffs),"min_difference":min(diffs),"max_difference":max(diffs)}}
    save(out/"cue-outcomes.json",result)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
