"""Run the public checkpoint CLI and compare its JSON to scalar native CE and greedy outputs."""
import json
import os
from pathlib import Path
import subprocess
import sys


def run(tree, work):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(27)
    model=MiniMindForCausalLM(MiniMindConfig(hidden_size=64,num_hidden_layers=1)).float().eval()
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    work.mkdir(parents=True,exist_ok=True)
    checkpoint=work/"tiny.pth"
    torch.save(model.state_dict(),checkpoint)
    texts=["","7","小河流过山谷，岸边有一排树。"*5,"窗外下雨。"*4,"1234","3"+tok.eos_token+"4"]
    data=work/"valid.jsonl"
    data.write_text("\n".join(json.dumps({"text":s}) for s in texts)+"\n{invalid-after-limit}\n",encoding="utf8")
    command=[sys.executable,str(tree/"scripts/eval_pretrain_boundaries.py"),"--data_path",str(data),
             "--weight_path",str(checkpoint),"--tokenizer_path",str(tree/"model"),"--hidden_size","64","--num_hidden_layers","1",
             "--device","cpu","--batch_size","3","--end_max_tokens","5","--prefix_lengths","2","5","8","256","--horizon","3"]
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    output=work/"cli.json"
    p=subprocess.run([*command,"--max_docs",str(len(texts)),"--output",str(output)],cwd=work,env=env,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
    if p.returncode:
        raise RuntimeError(p.stdout[-2400:])
    result=json.loads(output.read_bytes())
    assert result["documents_read"]==6 and result["rows_with_boundary_markers_skipped"]==1
    seqs=[[tok.bos_token_id,*tok.encode(s,add_special_tokens=False)] for s in texts[:-1]]
    def masked_ce(ids, first_gold):
        x=torch.tensor([ids],dtype=torch.long)
        labels=x.clone()
        labels[:,:first_gold]=-100
        return model(x,labels=labels).loss.item()
    with torch.inference_mode():
        ends=[s for s in seqs if len(s)<=5]
        end_nll=sum(masked_ce([*s,tok.eos_token_id],len(s)) for s in ends)/len(ends)
        assert result["natural_end"]["documents"]==len(ends)
        assert abs(result["natural_end"]["mean_eos_nll"]-end_nll)<2e-5
        totals={}
        for entry in result["prefixes"]:
            length=entry["prefix_tokens"]
            eligible=[s for s in seqs if len(s)>=length+3]
            histogram=[0,0,0]
            losses=[]
            for s in eligible:
                losses.append(masked_ce(s[:length+3],length))
                ids=model.generate(inputs=torch.tensor([s[:length]]),do_sample=False,max_new_tokens=3,
                                   use_cache=True,eos_token_id=tok.eos_token_id)[0,length:].tolist()
                if tok.eos_token_id in ids:
                    histogram[ids.index(tok.eos_token_id)]+=1
            assert entry["documents"]==len(eligible) and entry["gold_tokens"]==len(eligible)*3
            assert entry["first_eos_by_step"]==histogram and entry["early_eos"]==sum(histogram)
            if losses:
                assert abs(entry["mean_gold_nll"]-sum(losses)/len(losses))<2e-5
            else:
                assert entry["mean_gold_nll"] is None
            totals[str(length)]=len(eligible)
    assert all(totals[str(length)] > 0 for length in (2,5,8)) and totals["256"] == 0
    single=subprocess.check_output([*command,"--max_docs","1"],cwd=work,env=env,text=True)
    empty=json.loads(single)
    assert empty["natural_end"]["documents"]==1 and all(r["mean_gold_nll"] is None for r in empty["prefixes"])
    return {"documents":len(texts),"native_scalar_ce_matched":True,"native_greedy_matched":True,
            "eligible_at_lengths":totals,"both_output_modes_checked":True,"skipped_embedded_eos":1}


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())))
