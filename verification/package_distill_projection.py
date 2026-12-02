"""Check real CUDA trajectories, regenerated replies and per-case teacher preference groupings."""
import hashlib
import json
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main(extra, scope, out):
    files=list(extra.glob("precision-transfer-*.json"))
    assert len(files)==1
    proof = read(files[0])
    bench = read(out/"distill_projection_cuda.json")
    assert proof["candidate"] == bench["candidate"] and len(proof["trajectories"]) == 2
    assert all(t["default"]["matches_frozen_native_weights"] for t in proof["trajectories"].values())
    assert set(proof["upstream_models"]) == {"dense-sft","moe-sft","pretrain-chat","pretrain-plain"}
    names = ["official-"+name for name in proof["upstream_models"]]
    names += [f"trajectory_after_{order}-{ds}" for order in (42,17) for ds in ("transfer","previous")]
    reply_file=out/"distill_projection_training_answers.jsonl"
    teacher_wins = set()
    with reply_file.open("w",encoding="utf-8",newline="\n") as stream:
        for name in names:
            r=read(extra/(name+".json"))
            if name.startswith("official-"):
                assert r["summary"] == proof["upstream_models"][name.removeprefix("official-")]
            else:
                prefix,ds=name.split("-")
                order=prefix.split("_")[-1]
                reference=read(scope/(f"o{order}_s42_all-"+ds+".json"))
                meta=proof["trajectories"][order]["after"][ds]
                assert r["settings"]["cases_sha256"] == reference["settings"]["cases_sha256"]
                equal=0
                for new,old in zip(r["cases"],reference["cases"],strict=True):
                    assert new["id"]==old["id"]
                    for mode,x in new["runs"].items():
                        y=old["runs"][mode]
                        assert x["prompt"]==y["prompt"] and x["source_ids"]==y["source_ids"]
                        equal+=(x["answer"],x["finish"])==(y["answer"],y["finish"])
                assert equal==meta["same_reply_and_finish_as_baseline"] and r["summary"]==meta["summary"]
            pairs={}
            for entry in r["candidate_scores"]:
                for mode in ("ranked","reversed"):
                    outcomes=[]
                    for i,w in enumerate(entry[mode]):
                        probs=[s["log_probability"] for s in w["scores"]]
                        outcomes.append(probs[i]>probs[1-i])
                        pairs.setdefault(entry["case_ids"][i],{})[mode]={"candidates":entry["candidates"],"logp":probs}
                    if name=="official-moe-sft" and mode=="ranked" and all(outcomes):
                        teacher_wins.add(entry["pair_id"])
            for row in r["cases"]:
                runs={m:{k:x[k] for k in ("source_ids","raw","answer","finish","exact_answer","abstained")}
                      for m,x in row["runs"].items()}
                stream.write(json.dumps({"checkpoint":name,"id":row["id"],"runs":runs,"pair_scores":pairs.get(row["id"])},
                                        ensure_ascii=False)+"\n")
    scope_matrix=read(scope/"matrix.json")
    conditioned={}
    for key in scope_matrix["runs"]:
        r=read(scope/(key+"-transfer.json"))
        counts={m:{"eligible":0,"both_generated_exact":0,"both_preferred":0} for m in ("teacher_switch","other")}
        by_id={row["id"]:row for row in r["cases"]}
        for entry in r["candidate_scores"]:
            group=counts["teacher_switch" if entry["pair_id"] in teacher_wins else "other"]
            group["eligible"]+=1
            group["both_generated_exact"]+=all(by_id[i]["runs"]["ranked"]["exact_answer"] for i in entry["case_ids"])
            group["both_preferred"]+=all(w["scores"][i]["log_probability"]>w["scores"][1-i]["log_probability"]
                                         for i,w in enumerate(entry["ranked"]))
        assert counts["teacher_switch"]["eligible"]==len(teacher_wins)
        conditioned[key]=counts
    proof.update(teacher_preferred_both_worlds_ranked=sorted(teacher_wins),student_results_by_teacher_preference=conditioned,
                 answers_sha256=hashlib.sha256(reply_file.read_bytes()).hexdigest())
    dest=out/"distill_projection_precision_transfer.json"
    dest.write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("teacher switched",len(teacher_wins),"/20; checked",len(names),"reports")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
