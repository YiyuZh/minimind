"""Apply the preregistered ending-replay comparison on the second, unused held panel."""
import json
from pathlib import Path
import sys

from cross_plan import dump, sha
from cross_train import file_sha
from cross_eval import evaluate, summarize


CONFIRM_SHA = "81c67d6fcef9a7a40bc6f76f73f31e9f64263e9121b7817340262092b9d2eb93"


def main(root, tree):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    study=root/"results/pretrain-context-study"
    conf=study/"confirmation"
    pf=conf/"inputs/plan.json"
    assert file_sha(pf)==CONFIRM_SHA
    plan=json.loads(pf.read_bytes())
    first=json.loads((study/"inputs/plan.json").read_bytes())
    m1=json.loads((study/"matrix.json").read_bytes())
    m2=json.loads((conf/"matrix.json").read_bytes())
    assert m2["confirmation_plan_sha256"]==CONFIRM_SHA
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    data=conf/"inputs/held.jsonl"
    assert file_sha(data)==plan["held_sha256"]
    rows=[]
    for meta,line in zip(plan["held"],data.read_text("utf8").splitlines(),strict=True):
        text=json.loads(line)["text"]
        body=tok.encode(text,add_special_tokens=False)
        assert sha(text.encode())==meta["sha256"] and len(body)==meta["length"] and set(body).isdisjoint(tok.all_special_ids)
        rows.append((meta,[tok.bos_token_id,*body,tok.eos_token_id]))
    weights={"official":(root/"weights/pretrain_768.pth",first["official_weight_sha256"])}
    for seed in plan["seeds"]:
        for arm in ("fixed","mixed",*plan["new_arms"]):
            name=arm+"-"+str(seed)
            if arm in ("fixed","mixed"):
                weights[name]=(study/"trials"/name/"step_768.pth",m1["trials"][name]["sha256"])
            else:
                weights[name]=(conf/"fit/arms"/arm/"trials"/("mixed-"+str(seed))/"step_768.pth",m2["trials"][name]["sha256"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
    result={"plan_sha256":CONFIRM_SHA,"matrix_sha256":file_sha(conf/"matrix.json"),"scorer_sha256":file_sha(Path(__file__)),
            "shared_evaluator_sha256":file_sha(Path(__file__).with_name("cross_eval.py")),"models":{}}
    raw=conf/"observations.jsonl"
    with torch.inference_mode(),raw.open("w",encoding="utf8",newline="\n") as f:
        for name,(path,digest) in weights.items():
            assert file_sha(path)==digest
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            measures=evaluate(model,rows,tok,plan["prefix_lengths"],plan["horizon"])
            for r in measures:
                f.write(json.dumps({"model":name,**r},separators=(",",":"),allow_nan=False)+"\n")
            value=summarize(measures,plan["prefix_lengths"],plan["horizon"])
            result["models"][name]=value
            print(name,"early339",value["prefixes"]["339"]["early_eos"],"short/near EOS",
                  round(value["natural"]["short"]["eos_nll"],4),round(value["natural"]["near"]["eos_nll"],4),flush=True)
    result["observations_sha256"]=file_sha(raw)
    comparisons={}
    for arm in ("mixed",*plan["new_arms"]):
        deltas=[]
        for seed in plan["seeds"]:
            a=result["models"]["fixed-"+str(seed)]
            b=result["models"][arm+"-"+str(seed)]
            deltas.append({"seed":seed,"early_339_rate_drop":(a["prefixes"]["339"]["early_eos"]-b["prefixes"]["339"]["early_eos"])/64,
                "short_eos_delta":b["natural"]["short"]["eos_nll"]-a["natural"]["short"]["eos_nll"],
                "near_eos_delta":b["natural"]["near"]["eos_nll"]-a["natural"]["near"]["eos_nll"],
                "all_nll_delta":b["all_nll"]-a["all_nll"]})
        passed=all(x["early_339_rate_drop"]>=.20 for x in deltas) and all(
            sum(x[k] for x in deltas)/3<=t for k,t in (("short_eos_delta",.10),("near_eos_delta",.15),("all_nll_delta",.05)))
        comparisons[arm]={"per_seed":deltas,"met_numeric_cutoffs":passed}
    result["comparisons_to_fixed"]=comparisons
    result["registered_primary_passed"]=comparisons["restore_double"]["met_numeric_cutoffs"]
    dump(conf/"outcomes.json",result)


if __name__=="__main__":
    main(*[Path(x).resolve() for x in sys.argv[1:]])
