"""Independently recompute the selection, the cross-order results and the comparisons."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from statistics import median

from teacher_retrieval_cases import variants


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def dump(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


def line(f,row):
    f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")


def main(work, evaluator, out):
    sys.path.insert(0,str(evaluator.resolve()))
    from scripts.eval_retrieval import DEFAULT_INSTRUCTION, make_messages, score_changed_answers
    matrix=read(work/"matrix.json")
    select=read(work/"selection.json")
    extras=read(work/"extras.json")
    plan=read(work/"inputs/plan.json")
    assert matrix["signature"]["selection"]==sha(work/"selection.json")
    assert matrix["signature"]["plan"]==select["plan_sha256"]==sha(work/"inputs/plan.json")
    units={r["id"]:r for r in (json.loads(s) for s in (work/"inputs/train-units.jsonl").read_text("utf-8").splitlines())}
    assert len(units)==480 and len(select["eligible"])==20 and len(matrix["runs"])==8
    result={"plan":plan,"signature":matrix["signature"],"label_checks":matrix["label_checks"],"strata":{},"results":{}}
    rng=random.Random(1202)
    source_effects=defaultdict(lambda:defaultdict(list))
    allscores=out/"teacher_selection_candidate_scores.jsonl"
    with allscores.open("w",encoding="utf-8",newline="\n") as stream:
        for k,g in sorted(select["eligible"].items()):
            random_uid=rng.choice(g["units"]); assert random_uid==select["controls_drawn_before_scoring"][k]
            calculated={}
            for uid in g["units"]:
                native=select["native_candidate_scores"][uid]
                margins={}
                for cell,prob in native.items():
                    side,world,order,retained=map(int,cell)
                    idx=side^world
                    margins[(side,world,order,retained)]=prob[idx]["log_probability"]-prob[1-idx]["log_probability"]
                assert len(margins)==16
                # Use A-versus-B log odds in fixed candidate order when changing just one input.
                odds={(s,w,o,r):(v if (s ^ w)==0 else -v) for (s,w,o,r),v in margins.items()}
                domain="join" if units[uid]["kind"]=="join" else "single"
                for retained in (0,1):
                    effects=source_effects[f"{domain}-retained{retained}"]
                    for w in (0,1):
                        for s in (0,1):
                            a,b=(odds[(s,w,o,retained)] for o in (0,1))
                            effects["order_absolute_change"].append(abs(a-b))
                            effects["order_same_winner"].append(a*b>0)
                        for o in (0,1):
                            a,b=(odds[(s,w,o,retained)] for s in (0,1))
                            effects["entity_absolute_change"].append(abs(a-b))
                            effects["entity_same_winner"].append(a*b>0)
                shifts=[sum(w*sum(margins[(side,world,order,retained)] for world in (0,1))/2
                            for retained,w in ((0,.8),(1,.2))) for side in (0,1) for order in (0,1)]
                strict=all(v>0 for v in margins.values())
                val=min(shifts)
                assert strict==select["metrics"][uid]["strict"] and abs(val-select["metrics"][uid]["worst_shift"])<1e-9
                calculated[uid]=(strict,val)
                line(stream,{"id":uid,"stratum":k,"unit":units[uid],"native_candidate_scores":native,
                             "strict":strict,"mean_margin_by_query_and_order":shifts,"worst_mean_margin":val})
            winner=min(calculated,key=lambda u:(not calculated[u][0],-calculated[u][1],u))
            assert winner==select["ranked"][k]
            result["strata"][k]={"matched":len(calculated),"strict_passes":sum(s for s,_ in calculated.values()),
                 "positive_worst_shift":sum(v>0 for _,v in calculated.values()),"ranked":winner,"random":random_uid,
                 "ranked_worst":calculated[winner][1],"random_worst":calculated[random_uid][1]}
    for arm in ("random","ranked"):
        rows=[]
        for s in result["strata"].values():
            for _,_,_,case,docs,answer in variants(units[s[arm]]):
                messages=make_messages(case,docs,DEFAULT_INSTRUCTION)+[{"role":"assistant","content":answer}]
                rows.append({"conversations":messages})
        payload="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
        assert hashlib.sha256(payload).hexdigest()==select["training_files"][arm]
    replies=out/"teacher_selection_answers.jsonl"
    report_count=0
    with replies.open("w",encoding="utf-8",newline="\n") as stream:
        models={**matrix["official"],**matrix["runs"],**{k:{"test":v} for k,v in extras["reports"].items()}}
        for tag,meta in models.items():
            datasets=("test",) if tag in extras["reports"] else (("dev","test") if tag in matrix["official"] else ("test","previous"))
            for dataset in datasets:
                path=work/"reports"/(tag+"-"+dataset+".json")
                assert sha(path)==meta[dataset]["report_sha256"]
                report=read(path); report_count+=1
                cases={r["id"]:r for r in report["cases"]}
                assert len(cases)==len(report["cases"])
                cache={}
                questions=defaultdict(dict)
                scored_by_case={}
                free={mode:{"pairs":0,"both_finished":0,"same_answer":0,"same_non_abstention":0,
                            "both_exact":0,"exactly_one_exact":0} for mode in ("ranked","reversed")}
                for pair in report["candidate_scores"]:
                    choices=tuple(pair["candidates"])
                    for mode in ("ranked","reversed"):
                        responses=[cases[cid]["runs"][mode] for cid in pair["case_ids"]]
                        counter=free[mode]
                        counter["pairs"]+=1
                        counter["both_exact"]+=all(x["exact_answer"] for x in responses)
                        counter["exactly_one_exact"]+=sum(x["exact_answer"] for x in responses)==1
                        if all(x["finish"]!="length" for x in responses):
                            counter["both_finished"]+=1
                            same=responses[0]["answer"]==responses[1]["answer"]
                            counter["same_answer"]+=same
                            counter["same_non_abstention"]+=same and not responses[0]["abstained"]
                        for i,cid in enumerate(pair["case_ids"]):
                            item=pair[mode][i]
                            cache[cases[cid]["runs"][mode]["prompt"],choices]=item
                            scored_by_case.setdefault(cid,{})[mode]={"candidates":choices, **item}
                            if dataset in ("dev","test") and "scores" in item:
                                uid,suffix=cid.rsplit("-q",1);side,world=suffix.split("-w")
                                a,b=[s["log_probability"] for s in item["scores"]]
                                winner=None if a==b else choices[int(b>a)]
                                questions[uid,mode,world][side]=(winner,cases[cid]["answers"][0])
                previous=report["summary"]["candidate_preferences"]
                score_changed_answers(report,lambda prompt,c:cache[(prompt,tuple(c))])
                assert report["summary"]["candidate_preferences"]==previous
                full=[r for r in cases.values() if r["support_ids"] and set(r["support_ids"]).issubset(r["found_support_ids"])]
                def joint(r):
                    return r["runs"]["ranked"]["exact_answer"] and r["runs"]["reversed"]["exact_answer"] and r["runs"]["without_support"]["abstained"]
                primary=sum(joint(r) for r in full)
                cross=report["summary"]["paired_orders"]
                if tag in extras["reports"]:
                    assert report["summary"]==meta[dataset]["summary"]
                else:
                    assert primary==meta[dataset]["primary"] and len(full)==meta[dataset]["complete"]
                    assert cross["generated_exact"]==meta[dataset]["worlds_and_orders_exact"]
                qctrl={"comparisons":len(questions),"same_winner":0,"both_correct":0,"both_wrong_switched":0,"tied":0}
                for q in questions.values():
                    assert set(q)=={"0","1"} and q["0"][1]!=q["1"][1]
                    if any(w is None for w,_ in q.values()):qctrl["tied"]+=1
                    elif q["0"][0]==q["1"][0]:qctrl["same_winner"]+=1
                    elif all(w==gold for w,gold in q.values()):qctrl["both_correct"]+=1
                    else:qctrl["both_wrong_switched"]+=1
                assert sum(qctrl[k] for k in qctrl if k!="comparisons")==qctrl["comparisons"]
                data={"complete":len(full),"primary":primary,"paired_orders":cross,"asked_entity":qctrl,"free_generation_pairs":free,
                      "answerable":report["summary"]["answerable"],"partial":report["summary"]["missing_in_top_k"],
                      "retrieval":report["summary"]["retrieval"],"input_sha256":report["settings"]["cases_sha256"]}
                result["results"].setdefault(tag,{})[dataset]=data
                for r in cases.values():
                    line(stream,{"checkpoint":tag,"dataset":dataset,"id":r["id"],"runs":{
                        mode:{k:v[k] for k in ("source_ids","raw","answer","finish","exact_answer","abstained")} for mode,v in r["runs"].items()},
                        "candidate_scores":scored_by_case.get(r["id"])})
    assert report_count==23
    assert result["results"]["teacher-repeat"]["test"]==result["results"]["teacher"]["test"]
    strata=list(result["strata"].values())
    result["selection_counts"]={"offered":len(units),"matched":sum(s["matched"] for s in strata),
        "strict_passes":sum(s["strict_passes"] for s in strata),"positive_worst_shift":sum(s["positive_worst_shift"] for s in strata),
        "overlap":sum(s["ranked"]==s["random"] for s in strata),"ranked_median_worst":median(s["ranked_worst"] for s in strata),
        "random_median_worst":median(s["random_worst"] for s in strata)}
    result["controlled_changes_in_teacher_log_odds"]={
        k:{"comparisons_per_factor":len(v["order_absolute_change"]),
           "median_absolute_order_change":median(v["order_absolute_change"]),
           "median_absolute_entity_change":median(v["entity_absolute_change"]),
           "same_winner_after_order_change":sum(v["order_same_winner"]),
           "same_winner_after_entity_change":sum(v["entity_same_winner"])} for k,v in source_effects.items()}
    result["interaction"]={}
    for d in ("test","previous"):
        for seed in (42,73):
            samples=result["results"]
            deltas={obj:samples[f"ranked-{obj}-s{seed}"][d]["primary"]-samples[f"random-{obj}-s{seed}"][d]["primary"] for obj in ("kd","ce")}
            result["interaction"][f"{d}-{seed}"]={**deltas,"kd_minus_ce":deltas["kd"]-deltas["ce"]}
    result["student_checkpoints"]={k:{"sha256":v["weight_sha256"],"updates":v["updates"],"logged_losses":v["logged_losses"]} for k,v in matrix["runs"].items()}
    result["report_count"]=report_count
    result["extra_evaluation"]={"head":extras["evaluation_head"],"teacher_replay":extras["teacher_replay"],
            "pretraining_weight_sha256":extras["reports"]["pretrain-plain"]["weight_sha256"],
            "scope":"Secondary comparison after the eight training trajectories were fixed."}
    result["public_sha256"]={f.name:sha(f) for f in (allscores,replies)}
    dump(out/"teacher_selection_observations.json",result)
    print(result["selection_counts"],result["interaction"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
