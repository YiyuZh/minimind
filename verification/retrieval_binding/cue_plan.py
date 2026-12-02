"""Freeze a separate teacher-prefill diagnostic before scoring its new questions."""
from pathlib import Path
import re
import sys
from binding_plan import FIELDS, save, sha, write_jsonl, heldout, make_units, FRESH, TRAIN, DEV, TEST

NAMES=["榛埠","桑渡","柳岬","榉湾"]
ARMS=["empty","neutral","queried","other"]


def subject(question):
    a=re.fullmatch(r"请查(.+?)的(.+?)，只给登记值。",question)
    b=re.fullmatch(r"按记录，(.+?)的(.+?)是什么？",question)
    assert a or b
    return (a or b).groups()


def freeze(out):
    assert len(set(NAMES))==4 and not set(NAMES).intersection(FRESH+TRAIN+DEV+TEST)
    units=make_units("test",NAMES)
    for i,u in enumerate(units):
        field,site=divmod(i,4)
        u.update(id=f"cue-{u['kind']}-{site}",value_id=(field+site+2)%4,layout=(field+site+1)%2,phrase=(field+site//2+1)%2)
    cases=heldout(units)
    for c in cases:
        if "pair_id" in c:
            uid,q,world=c["id"].rsplit("-",2)
            c["query_pair_id"]=uid+"-"+world
    by_id={c["id"]:c for c in cases}
    cues=[]
    for case in cases:
        rid=case["id"].split("-no-")[0]
        uid,side,world=rid.rsplit("-",2);other=by_id[f"{uid}-q{1-int(side[1:])}-{world}"]
        target,field=subject(case["question"]); wrong,other_field=subject(other["question"])
        assert wrong!=target and field==other_field
        labels={"empty":"","neutral":"根据资料，答案是","queried":f"根据资料，{target}的{field}是","other":f"根据资料，{wrong}的{field}是"}
        assert not any(value in cue for cue in labels.values() for value in (case["answers"][0],other["answers"][0]))
        cues.append({"id":case["id"],"cues":labels,"foil":other["answers"][0]})
    out.mkdir(exist_ok=True,parents=True)
    hashes={"cue-held.jsonl":write_jsonl(out/"cue-held.jsonl",cases),"cues.jsonl":write_jsonl(out/"cues.jsonl",cues)}
    assert len(cases)==96 and len({r["query_pair_id"] for r in cases if "query_pair_id" in r})==40
    save(out/"cue-plan.json",{"code_sha256":sha(Path(__file__)),"files":hashes,"names":NAMES,"arms":ARMS,"weight":"official full_sft_768_moe",
        "reason":"Post-training diagnostic fixed after the 160 training-prefix calibration observed consistent non-answer top tokens.",
        "schedule":"Separate four fresh site names and all five original fields. Score canonical whole continuations including EOS and greedily generate up to 12 tokens after each exact assistant prefill. Both orders on 80 fully supported cases, ranked order on 16 partial joins. All 704 continuations reported. The empty arm is the original chat prompt. The neutral cue names no entity. Queried and other cues name opposite entities and the same field, neither contains either answer.",
        "reading":"Compare required vs competing subject cues on exactly the same input, documents and canonical candidates. Primary readout: number of changed-question pairs with four exact generated suffixes. Also record four correct candidate rankings, fact pairs, ranked answers, same completed answer, top-of-vocabulary and the probability mass of both first divergent tokens. A higher answer-token probability alone does not establish entity binding. This is a prompted teacher diagnostic, with no additional student training."})
    print("cue plan",sha(out/"cue-plan.json"),hashes)


if __name__=="__main__":
    freeze(Path(sys.argv[1]).resolve())
