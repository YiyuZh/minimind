"""Replay primary greedy decisions and locate EOS before or after the first divergence from gold."""
import json
from pathlib import Path
import sys

from cross_plan import dump, sha
from cross_train import file_sha


def main(root, tree):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(tree))
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    study=root/"results/pretrain-context-study"
    original=json.loads((study/"inputs/plan.json").read_bytes())
    matrices=[json.loads((d/"matrix.json").read_bytes()) for d in (study,study/"confirmation")]
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=MiniMindForCausalLM(MiniMindConfig()).float().cuda().eval()
    result={"prefix_length":339,"horizon":16,"script_sha256":file_sha(Path(__file__)),"panels":{}}
    with torch.inference_mode():
        for panel,folder in (("discovery",study),("confirmation",study/"confirmation")):
            plan=json.loads((folder/"inputs/plan.json").read_bytes())
            gold={}
            lines=(folder/"inputs/held.jsonl").read_text("utf8").splitlines()
            for r,line in zip(plan["held"],lines,strict=True):
                if r["band"] in ("long","extended"):
                    text=json.loads(line)["text"]
                    assert sha(text.encode())==r["sha256"]
                    gold[r["sha256"]]=[tok.bos_token_id,*tok.encode(text,add_special_tokens=False)]
            keys=list(gold)
            selection=["official","fixed-47","mixed-47","long_context-47"] if panel=="discovery" else ["official","fixed-47","mixed-47","restore_double-47"]
            recorded={name:{} for name in selection}
            with (folder/"observations.jsonl").open(encoding="utf8") as f:
                for line in f:
                    row=json.loads(line)
                    if row["model"] in recorded and row["sha256"] in gold:
                        recorded[row["model"]][row["sha256"]]=row["prefixes"]["339"]
            result["panels"][panel]={}
            for name in selection:
                if name=="official":
                    path,digest=root/"weights/pretrain_768.pth",original["official_weight_sha256"]
                elif name=="restore_double-47":
                    path,digest=study/"confirmation/fit/arms/restore_double/trials/mixed-47/step_768.pth",matrices[1]["trials"][name]["sha256"]
                else:
                    path,digest=study/"trials"/name/"step_768.pth",matrices[0]["trials"][name]["sha256"]
                assert file_sha(path)==digest and len(recorded[name])==len(keys)==64
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
                s={"documents":64,"stopped_after_gold_prefix":0,"stopped_after_divergence":0,
                   "continued_16":0,"full_reference_span":0,"gold_context_also_prefers_eos_at_actual_stop":0,
                   "leading_reference_token_histogram":[0]*17}
                for i in range(0,64,8):
                    part=keys[i:i+8]
                    ids=torch.tensor([gold[k][:339] for k in part],device="cuda")
                    pred=model.generate(inputs=ids,max_new_tokens=16,eos_token_id=tok.eos_token_id,
                                        do_sample=False,use_cache=True,repetition_penalty=1.)[:,339:].tolist()
                    for key,reply in zip(part,pred):
                        step=reply.index(tok.eos_token_id)+1 if tok.eos_token_id in reply else None
                        if step is not None:
                            reply=reply[:step]
                        ref=recorded[name][key]
                        assert step==ref["eos_step"] and sha(json.dumps(reply,separators=(",",":")).encode())==ref["generated_ids_sha256"]
                        matches=0
                        for actual,expected in zip(reply,gold[key][339:355]):
                            if actual!=expected:
                                break
                            matches+=1
                        s["leading_reference_token_histogram"][matches]+=1
                        if step is not None:
                            s["stopped_after_gold_prefix" if matches==step-1 else "stopped_after_divergence"]+=1
                            s["gold_context_also_prefers_eos_at_actual_stop"]+=ref["forced_eos_top1"][step-1]
                        else:
                            s["continued_16"]+=1
                            s["full_reference_span"]+=matches==16
                result["panels"][panel][name]=s
                print(panel,name,s["stopped_after_gold_prefix"],s["stopped_after_divergence"],s["continued_16"],flush=True)
    dump(study/"greedy-trace.json",result)


if __name__=="__main__":
    main(*[Path(s).resolve() for s in sys.argv[1:]])
