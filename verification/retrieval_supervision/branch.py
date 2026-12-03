"""Compare the model's empty versus nonempty source-list decision on matched contexts."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"retrieval_answer_sources"))
from real_train import EVALUATOR, archive_tree, read, save, sha


def main(root,study):
    tree=archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    from scripts.eval_retrieval import CITATION_INSTRUCTION,make_messages,_rank_label
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    encode=lambda t:tok.encode(t,add_special_tokens=False)
    templates=[encode(json.dumps({"sources":names,"answer":"资料不足"},ensure_ascii=False,separators=(",",":")))
               for names in ([],["A"],["B"],["C"])]
    split=next(i for i,v in enumerate(zip(*templates)) if len(set(v))!=1)
    prefix=templates[0][:split];empty=templates[0][split];nonempty=sorted({row[split] for row in templates[1:]})
    assert prefix and empty not in nonempty
    native=read(study/"evaluation.json")["models"];assert len(native)==18
    reference=read(study/"raw/document-ce-42.json")
    entries=[json.loads(row) for row in (study/"combined.jsonl").read_bytes().splitlines()]
    groups=defaultdict(list)
    for case in entries:
        docs=[dict(p,id=_rank_label(i)) for i,p in enumerate(case["passages"],1)]
        for order,shown in (("ranked",docs),("reversed",list(reversed(docs)))):
            text=tok.apply_chat_template(make_messages(case,shown,CITATION_INSTRUCTION),tokenize=False,add_generation_prompt=True,open_thinking=False)
            h=hashlib.sha256(text.encode()).hexdigest();assert h==reference[case["id"]][order]["prompt_sha256"]
            ids=encode(text)+prefix
            groups[len(ids)].append((case["id"],order,ids,h))
    assert sum(map(len,groups.values()))==288
    prior=root/"results/retrieval-context-budget";dest=study/"branch";dest.mkdir(exist_ok=True)
    book=dest/"receipts.json";signature={"evaluator":EVALUATOR,"script":sha(Path(__file__)),"plan":sha(HERE/"branch-plan.json"),
               "empty_token":empty,"nonempty_tokens":nonempty,"prefix":prefix,"evaluation":sha(study/"evaluation.json")}
    ledger=read(book) if book.is_file() else {"signature":signature,"models":{}}
    assert ledger["signature"]==signature
    for key,item in native.items():
        output=dest/(key+".json")
        if key in ledger["models"]:
            assert sha(output)==ledger["models"][key]["sha256"];continue
        method,arm,seed=key.split("-")
        folder=prior/"query/weights"/f"query-{arm}-{seed}" if method=="document" else study/method/"weights"/key
        weight=folder/"trial_768.pth";assert sha(weight)==item["weight"]
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=False))
        model.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
        model=model.eval().half().to("cuda")
        native_raw=read(study/"raw"/(key+".json"));results={};start=time.monotonic()
        with torch.inference_mode():
            for group in groups.values():
                for at in range(0,len(group),4):
                    block=group[at:at+4];x=torch.tensor([row[2] for row in block],device="cuda",dtype=torch.long)
                    logits=model(x,attention_mask=torch.ones_like(x),logits_to_keep=1,use_cache=False).logits[:,-1].float()
                    for pos,(name,order,_,digest) in enumerate(block):
                        row=logits[pos];gen=native_raw[name][order];assert gen["prompt_sha256"]==digest
                        actual=encode(gen["raw"])
                        observed=actual[split] if len(actual)>split and actual[:split]==prefix and actual[split] in [empty,*nonempty] else None
                        results.setdefault(name,{})[order]={"logit_empty":float(row[empty]),"logits_nonempty":row[nonempty].tolist(),
                              "conditional_top":int(row.argmax()),"observed":observed,"prompt_sha256":digest}
        assert len(results)==144
        save(output,results);ledger["models"][key]={"weight":item["weight"],"sha256":sha(output),"seconds":round(time.monotonic()-start,2)}
        save(book,ledger);print("source-list",key,ledger["models"][key]["seconds"],flush=True)
        del model;torch.cuda.empty_cache()


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
