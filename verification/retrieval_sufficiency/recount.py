"""Verify the complete paired retrieval, distillation and native pretraining evidence."""
import argparse
import json
from pathlib import Path

import recount_retrieval
import recount_pretraining


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    ret = recount_retrieval.verify(folder)
    pre = recount_pretraining.verify(folder)
    result = {"retrieval":ret, "pretraining":pre}
    out = folder/"outcomes.json"
    if args.write:
        out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    else:
        assert json.loads(out.read_bytes()) == result
    print("Verified", ret["conditions"], "retrieval generations,", pre["free_conditions"], "cloze generations,",
          pre["primary_scalar"], "primary scalar cloze completions, and ten 144-document retention checks.")
    print("Retrieval", {k:v["pass"] for k,v in ret["gates"].items()}, "pretraining",pre["quality_gate"],pre["retention_gate"])
