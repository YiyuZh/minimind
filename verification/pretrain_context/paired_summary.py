"""Paired document bootstrap of the two registered comparisons, conditional on the three seeds."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import sys

from cross_plan import dump


def summarize_panel(path, candidate, seeds):
    needed={arm+"-"+str(seed) for arm in ("fixed",candidate) for seed in seeds}
    groups=defaultdict(dict)
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            if r["model"] in needed:
                groups[r["sha256"]][r["model"]]=r
    values=defaultdict(lambda:defaultdict(list))
    for by_model in groups.values():
        assert set(by_model)==needed
        a=[by_model["fixed-"+str(seed)] for seed in seeds]
        b=[by_model[candidate+"-"+str(seed)] for seed in seeds]
        band=a[0]["band"]
        n=a[0]["tokens"]
        assert all(r["tokens"]==n for r in a+b)
        values["all_nll_delta"][band].append((sum(v["nll_sum"]-u["nll_sum"] for u,v in zip(a,b))/len(seeds),n))
        if band in ("short","near"):
            values[band+"_eos_delta"][band].append((sum(v["end_nll"]-u["end_nll"] for u,v in zip(a,b))/len(seeds),1))
        else:
            delta=sum(int(u["prefixes"]["339"]["eos_step"] is not None)-int(v["prefixes"]["339"]["eos_step"] is not None)
                      for u,v in zip(a,b))/len(seeds)
            values["early_339_rate_drop"][band].append((delta,1))
    summary={}
    for name,strata in values.items():
        rng=random.Random(20261202)
        def metric(samples):
            return sum(x[0] for x in samples)/sum(x[1] for x in samples)
        actual=metric([x for s in strata.values() for x in s])
        boot=[]
        for _ in range(10000):
            draw=[x for s in strata.values() for x in rng.choices(s,k=len(s))]
            boot.append(metric(draw))
        boot.sort()
        summary[name]={"estimate":actual,"percentile_95":[boot[249],boot[9749]],"documents":sum(map(len,strata.values()))}
    return summary


if __name__=="__main__":
    d=Path(sys.argv[1])
    dump(d/"paired-intervals.json",{n:summarize_panel(d/f,c,[19,47,83]) for n,f,c in
        (("discovery_mixed","observations.jsonl.gz","mixed"),("confirmation_restore_double","confirmation-observations.jsonl.gz","restore_double"))})
