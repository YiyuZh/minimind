"""Check every training trace and quantify the teacher's next-token contrast."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

from binding_train import digest, read, save

MODES = ["ce","native","aligned","reversed","reference","wrong_reference"]


def submeasure(rows):
    """Signed descent of the two-logit contrast for T^2 KL, before averaging."""
    pairs=[r["teacher_gold"]+r["teacher_foil"] for r in rows]
    native_descent=[1.5*(r["teacher_gold"]-r["teacher_foil"]-r["student_gold"]+r["student_foil"]) for r in rows]
    gaps=[abs(r["teacher_gold"]-r["teacher_foil"]) for r in rows]
    return {"observations":len(rows), "teacher_prefers_gold":sum(r["teacher_gold"]>r["teacher_foil"] for r in rows),
            "teacher_prefers_foil":sum(r["teacher_gold"]<r["teacher_foil"] for r in rows),
            "teacher_ties":sum(r["teacher_gold"]==r["teacher_foil"] for r in rows),
            "median_pair_mass":statistics.median(pairs), "mean_pair_mass":statistics.mean(pairs),
            "median_abs_gap":statistics.median(gaps),"mean_abs_gap":statistics.mean(gaps),
            "median_gold_conditional":statistics.median(r["teacher_gold"]/p for r,p in zip(rows,pairs,strict=True)),
            "native_kl_pushes_gold_over_foil":sum(v>0 for v in native_descent),
            "native_kl_pushes_foil_over_gold":sum(v<0 for v in native_descent),
            "mean_native_contrast_descent":statistics.mean(native_descent),
            "mean_aligned_minus_reversed_kl_descent_at_same_student":3*statistics.mean(gaps)}


def numerical_contrast(row):
    p=[row["student_gold"],row["student_foil"]]
    q=[row["used_gold"],row["used_foil"]]
    # The other classes can be aggregated because the two varied logits do not change them.
    rest=max(0.,1-sum(q))
    q=[*q,rest]
    inv=1/sum(q)
    q=[v*inv for v in q]
    logits=[1.5*math.log(v) for v in [*p,1-sum(p)]]
    def cross_entropy(delta):
        z=[(logits[0]+delta)/1.5,(logits[1]-delta)/1.5,logits[2]/1.5]
        logsum=math.log(sum(math.exp(v) for v in z))
        return -2.25*sum(v*(t-logsum) for v,t in zip(q,z))
    h=1.e-5
    finite=(cross_entropy(-h)-cross_entropy(h))/(2*h)
    expected=1.5*(q[0]-q[1]-p[0]+p[1])
    return abs(finite-expected)


def analyze(study, proofs, out):
    import hashlib
    matrix=read(study/"training.json")
    plan=read(study/"inputs/plan.json")
    assert matrix["signature"]["plan_sha256"]==digest(study/"inputs/plan.json")
    meta=[json.loads(s) for s in (study/"inputs/train-meta.jsonl").read_text("utf8").splitlines()]
    result={"training_plan_sha256":matrix["signature"]["plan_sha256"],"seeds":{},"reference_comparisons":matrix["references"],
            "method":"Native full-vocabulary probability at T=1.5 on the first differing canonical answer ID; missing-source rows untouched. Per-label derivative before multiplying the KL coefficient and dividing by all active labels."}
    maximum=0.; checks=0
    with zipfile.ZipFile(proofs) as z:
        assert read(study/"training.json")==json.loads(z.read("training.json"))
        for seed in plan["training"]["seeds"]:
            native_teacher = None
            baseline_layout = None
            by_seed={}
            for mode in MODES:
                tag=f"{mode}-{seed}"
                rec=matrix["runs"][tag]
                trace=z.read(f"traces/{tag}-teacher.jsonl"); layout=z.read(f"traces/{tag}-layout.jsonl")
                assert hashlib.sha256(trace).hexdigest()==rec["trace_sha256"]
                assert hashlib.sha256(layout).hexdigest()==rec["layout_sha256"]
                if baseline_layout is None: baseline_layout=layout
                assert baseline_layout==layout
                batches=[json.loads(s) for s in trace.splitlines()]
                assert len(batches)==40 and sum(b["active_labels"] for b in batches)==rec["active_labels"]
                rows=[r for b in batches for r in b["choices"]]
                assert sorted(r["index"] for r in rows)==[i for i,v in enumerate(meta) if v["foil"] is not None]
                teacher=[(r["index"],r["gold_id"],r["foil_id"],r["teacher_gold"],r["teacher_foil"]) for r in rows]
                if native_teacher is None: native_teacher=teacher
                assert teacher==native_teacher
                for r in rows:
                    q=[r["teacher_gold"],r["teacher_foil"]]
                    target={"ce":q,"native":q,"aligned":sorted(q,reverse=True),"reversed":sorted(q),
                            "reference":[.9,.1],"wrong_reference":[.1,.9]}[mode]
                    assert all(math.isclose(r[k],v,abs_tol=2e-7,rel_tol=2e-5) for k,v in zip(["used_gold","used_foil"],target))
                    maximum=max(maximum,numerical_contrast(r));checks+=1
                if mode=="native":
                    by_seed["all"]=submeasure(rows)
                    by_kind=defaultdict(list)
                    for row in rows: by_kind[meta[row["index"]]["kind"]].append(row)
                    by_seed["fields"]={k:submeasure(v) for k,v in by_kind.items()}
            result["seeds"][str(seed)]=by_seed
    assert checks==18*160 and maximum<2e-7
    result["choice_position_checks"]=checks
    result["finite_difference_max_abs_error"]=maximum
    save(out,result)
    for s,x in result["seeds"].items():print(s,x["all"])
    print("checked",checks,"max contrast error",maximum)


if __name__=="__main__":
    analyze(*(Path(v).resolve() for v in sys.argv[1:4]))
