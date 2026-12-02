"""Replay the public CLI against the independent per-document GPU measurements."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cross_plan import dump
from cross_train import file_sha


CANDIDATE = "3e1580580531bfecaaeddff42010f1661cdf8f0e"


def main(root, tree):
    study=root/"results/pretrain-context-study"
    outcomes=json.loads((study/"outcomes.json").read_bytes())
    plan=json.loads((study/"inputs/plan.json").read_bytes())
    matrix=json.loads((study/"matrix.json").read_bytes())
    corpus=(study/"inputs/held.jsonl").read_text("utf8").splitlines()
    assert len(corpus)==len(plan["held"])
    env=dict(os.environ,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2")
    cli=tree/"scripts/eval_pretrain_boundaries.py"
    summary={"candidate":CANDIDATE,"cli_source_lf_sha256":hashlib.sha256(cli.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
             "outcomes_sha256":file_sha(study/"outcomes.json"),"models":{}}
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        temp=Path(tmp)
        for name in ("long","near","short"):
            lines=[l for m,l in zip(plan["held"],corpus,strict=True) if (m["band"] in ("long","extended") if name=="long" else m["band"]==name)]
            (temp/(name+".jsonl")).write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")
        for model in ("official","fixed-47","mixed-47"):
            weights=root/"weights/pretrain_768.pth" if model=="official" else study/"trials"/model/"step_768.pth"
            digest=plan["official_weight_sha256"] if model=="official" else matrix["trials"][model]["sha256"]
            assert file_sha(weights)==digest
            observed={}
            for cohort in ("long","near","short"):
                # For the 2 natural cohorts, length 500 exceeds every document.
                lengths=plan["prefix_lengths"] if cohort=="long" else [500]
                command=[sys.executable,"-B",str(cli),"--data_path",str(temp/(cohort+".jsonl")),
                         "--weight_path",str(weights),"--tokenizer_path",str(tree/"model"),
                         "--prefix_lengths",*map(str,lengths),"--horizon","16","--batch_size","8",
                         "--end_max_tokens","1" if cohort=="long" else "500","--max_docs","144","--device","cuda"]
                raw=subprocess.check_output(command,text=True,env=env)
                actual=json.loads(raw)
                ref=outcomes["models"][model]
                assert actual["rows_with_boundary_markers_skipped"]==0
                if cohort=="long":
                    assert actual["documents_read"]==64 and actual["natural_end"]["documents"]==0
                    errors=[]
                    for p in actual["prefixes"]:
                        gold=ref["prefixes"][str(p["prefix_tokens"])]
                        assert (p["documents"],p["gold_tokens"],p["early_eos"])==(gold["docs"],gold["gold_tokens"],gold["early_eos"])
                        assert p["first_eos_by_step"]==gold["first_eos_by_step"]
                        assert p["gold_context_eos_top1_by_step"]==gold["forced_eos_top1_by_step"]
                        errors.append(abs(p["mean_gold_nll"]-gold["mean_gold_nll"]))
                    assert max(errors)<2e-5
                    observed[cohort]={"documents":64,"lengths":len(lengths),"stop_histograms_and_forced_top1_matched":True,
                                      "max_mean_nll_error":max(errors)}
                else:
                    end=actual["natural_end"]
                    gold=ref["natural"][cohort]
                    error=abs(end["mean_eos_nll"]-gold["eos_nll"])
                    assert end["documents"]==gold["docs"] and end["eos_top1"]==gold["eos_top1"] and error<2e-5
                    observed[cohort]={"documents":end["documents"],"eos_top1_matched":True,"mean_nll_error":error}
            summary["models"][model]=observed
            print(model,observed,flush=True)
    dump(study/"cuda-cli.json",summary)


if __name__=="__main__":
    main(*[Path(s).resolve() for s in sys.argv[1:]])
