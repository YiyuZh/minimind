"""Recount paired source rotations and answer log probabilities from the recorded native logits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def panel(rows):
    out = {}
    if not rows:
        return {"questions":0}
    out["questions"] = len(rows)
    for field in ("original_labels_both","right_source_all_six","same_label_all_six","same_original_rank_all_six",
                  "correct_label_lowest_answer_nll_all_six","positive_mean_nll_advantage"):
        out[field] = sum(p[field] for p in rows)
    for field in ("mean_nll_correct","mean_nll_wrong","nll_advantage"):
        out[field] = mean(p[field] for p in rows)
    return out


def summarize(generations, clauses):
    grouped = defaultdict(list)
    for row in generations:
        grouped[row["case"]].append(row)
    assert len(generations)==576 and len(grouped)==96
    results = {}
    for method in ("leading","query"):
        stats = {}
        for case, entries in grouped.items():
            if not case.startswith(method+"/"):
                continue
            assert len(entries)==6 and len({(r["order"],r["rotation"]) for r in entries})==6
            qid=case.split("/",1)[1].removesuffix("-yes")
            good, first, labels, ranks, nll_right, nll_wrong, lowest = [], [], [], [], [], [], []
            for r in entries:
                gold="ABC".index(r["gold_label"])
                assert gold==(r["gold_rank"]-1+r["rotation"])%3
                vals = r["label_logits"]
                best = [i for i,x in enumerate(vals) if x==max(vals)]
                hit=best==[gold]
                good.append(hit)
                if r["rotation"]==0:
                    first.append(hit)
                winner = best[0] if len(best)==1 else None
                labels.append(winner)
                ranks.append((winner-r["rotation"])%3 if winner is not None else None)
                loss=r["answer_nll"]
                right=loss[r["gold_label"]]
                wrong=[x for k,x in loss.items() if k!=r["gold_label"]]
                nll_right.append(right)
                nll_wrong.append(mean(wrong))
                lowest.append(right<min(wrong))
            advantage=mean(nll_wrong)-mean(nll_right)
            stats[qid]={"span":entries[0]["visible"],"original_labels_both":all(first),"right_source_all_six":all(good),
                        "same_label_all_six":None not in labels and len(set(labels))==1,
                        "same_original_rank_all_six":None not in ranks and len(set(ranks))==1,
                        "correct_label_lowest_answer_nll_all_six":all(lowest),"positive_mean_nll_advantage":advantage>0,
                        "mean_nll_correct":mean(nll_right),"mean_nll_wrong":mean(nll_wrong),"nll_advantage":advantage}
        assert len(stats)==48
        results[method]={"all_48":panel(list(stats.values())),"span":panel([v for v in stats.values() if v["span"]]),
                         "clipped":panel([v for v in stats.values() if not v["span"]]),
                         "reviewed_clause":panel([v for q,v in stats.items() if q in clauses and clauses[q]["covers"][method]])}
    return results


def main(directory):
    native=json.loads((directory/"evaluation.json").read_bytes())["models"]
    reviewed=json.loads((directory/"relation-quotes.json").read_bytes())["questions"]
    fingerprints={}
    result={}
    with ZipFile(directory/"source-probe.zip") as z:
        receipts=json.loads(z.read("receipts.json"))
        assert set(receipts["models"])==set(native) and len(native)==17
        for model,info in receipts["models"].items():
            b=z.read(model+".json")
            assert hashlib.sha256(b).hexdigest()==info["sha256"] and native[model]["weight"]==info["weight"]
            records=json.loads(b)
            for r in records:
                key=(r["case"],r["order"],r["rotation"])
                assert fingerprints.setdefault(key,r["prompt_sha256"])==r["prompt_sha256"]
            result[model]=summarize(records,reviewed)
    assert len(fingerprints)==576
    (directory/"probe-outcomes.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    main(parser.parse_args().directory)
