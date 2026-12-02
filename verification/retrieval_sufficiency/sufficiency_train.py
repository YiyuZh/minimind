"""Run the frozen sufficiency factorial with native SFT labels and supervised-logit distillation."""
from collections import Counter
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

from sufficiency_plan import CITED, SEEDS, TRAINER, VARIANTS, encode, save, sha, train_rows

REFERENCE = "6a399fe97d5d0d02f79601d1f429d954226d35e4"
FIT_SOURCE = "e1eb31adf204e87e2a104fed9e8e71a65ead319865c52f956f46c3c7473a7e42"


def read(path):
    return json.loads(path.read_bytes())


def schedule(seed, n, epochs):
    import torch
    assert n == 960*epochs
    steps, checksum = [], hashlib.sha256()
    for epoch in range(epochs):
        rng = random.Random(seed*10000+epoch)
        blocks = list(range(240))
        rng.shuffle(blocks)
        seen = []
        for start in range(0,240,2):
            rows=[]
            for block in blocks[start:start+2]:
                group=list(range(block*4,block*4+4))
                rng.shuffle(group)
                rows.extend(group)
            render=[int(rng.random()<0.2) for _ in rows]
            checksum.update(encode([epoch,rows,render]))
            seen.extend(rows)
            steps.append((torch.tensor(render), torch.tensor([i+960*epoch for i in rows])))
        assert sorted(seen)==list(range(960))
    return steps,checksum.hexdigest()


def inputs(tree, reference, study, cfg):
    import torch
    from dataset.lm_dataset import SFTDataset,post_processing_chat
    from transformers import AutoTokenizer
    spec=importlib.util.spec_from_file_location("suff_prompt",reference/"scripts/eval_retrieval.py")
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    assert api.CITATION_INSTRUCTION==CITED
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    width=cfg["fit"]["length"]
    native=SFTDataset.__new__(SFTDataset);native.tokenizer=tok;native.max_length=width
    native.bos_id=tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    native.eos_id=tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    layouts={};stats={}
    for variant in VARIANTS:
        x=torch.full((2,2880,width),tok.pad_token_id,dtype=torch.int16)
        y=torch.full(x.shape,-100,dtype=torch.int16)
        longest=0
        for epoch in range(3):
            rows=train_rows(variant,epoch)
            assert hashlib.sha256(b"".join(map(encode,rows))).hexdigest()==cfg["train"][variant][epoch]["sha256"]
            for i,r in enumerate(rows):
                c=r["case"];msg=api.make_messages(c,c["passages"],CITED)
                base=native.create_chat_prompt([*msg,{"role":"assistant","content":r["label"]}])
                for keep in (0,1):
                    prompt=post_processing_chat(base,remove_empty_think=not keep)
                    assert prompt.endswith(r["label"]+tok.eos_token+"\n")
                    ids=tok(prompt).input_ids
                    if len(ids)>width:raise ValueError(f"{variant} {c['id']} needs {len(ids)} > {width}")
                    longest=max(longest,len(ids))
                    row=epoch*960+i
                    x[keep,row,:len(ids)]=torch.tensor(ids,dtype=torch.int16)
                    labels=native.generate_labels(x[keep,row].tolist())
                    y[keep,row]=torch.tensor(labels,dtype=torch.int16)
        mask=y.ne(-100)
        layouts[variant]={"x":x,"y":y}
        stats[variant]=dict(max_tokens=longest,nonpadding_over_both_renders=int(x.ne(tok.pad_token_id).sum()),
                            supervised_over_both_renders=int(mask.sum()),
                            supervised_tokens_sha256=hashlib.sha256(y[mask].numpy().tobytes()).hexdigest(),
                            lengths_sha256=hashlib.sha256(mask.sum(-1).numpy().tobytes()).hexdigest())
    checks={}
    for alias in ("static","rekey"):
        before,after=(layouts[t+"_"+alias] for t in ("shortcut","balanced"))
        a,b=(item["y"] for item in (before,after))
        assert torch.equal(a.ne(-100).sum(-1),b.ne(-100).sum(-1)) and torch.equal(a[a.ne(-100)],b[b.ne(-100)])
        sizes=[v["x"].ne(tok.pad_token_id).sum(-1).reshape(2,-1,2).sum(-1) for v in (before,after)]
        dif=sizes[1]-sizes[0]
        checks[alias]={"identical_supervised_rows":5760,"pairs_in_two_renders":dif.numel(),
                       "same_pair_input_tokens":int(dif.eq(0).sum()),"max_pair_input_token_difference":int(dif.abs().max())}
    path=study/"layouts.pt";tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:torch.save(layouts,f)
    tmp.replace(path)
    save(study/"layout.json",dict(plan=sha(study/"inputs/plan.json"),script=sha(Path(__file__)),tensors=sha(path),
                                  variants=stats,matched_count_controls=checks))
    print("layouts",stats,checks,flush=True)
    return layouts


def main(root,tree,reference,previous,study):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    sys.path.insert(0,str(tree));sys.path.insert(0,str(previous))
    import datasets
    import torch
    import transformers
    import source_train as native
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    assert sha(Path(native.__file__))==FIT_SOURCE
    native.verify_tree(tree,TRAINER,root/"sources/projection-7b6a6be0.zip",
                       ["trainer/train_distillation.py","model/model_minimind.py","trainer/trainer_utils.py","dataset/lm_dataset.py","model/tokenizer.json","model/tokenizer_config.json"])
    native.verify_tree(reference,REFERENCE,root/"sources/retrieval-citations-6a399fe9.zip",["scripts/eval_retrieval.py"])
    cfg=read(study/"inputs/plan.json")
    for n,h in cfg["official_weights"].items():assert sha(root/"weights"/n)==h
    assert cfg["generator"]==sha(Path(__file__).with_name("sufficiency_plan.py"))
    if (study/"layout.json").exists():
        old=read(study/"layout.json");assert old["plan"]==sha(study/"inputs/plan.json") and old["script"]==sha(Path(__file__)) and old["tensors"]==sha(study/"layouts.pt")
        layouts=torch.load(study/"layouts.pt",map_location="cpu",weights_only=True)
    else:layouts=inputs(tree,reference,study,cfg)
    (study/"traces").mkdir(exist_ok=True)
    path=study/"training.json"
    sig=dict(plan=sha(study/"inputs/plan.json"),source=sha(Path(__file__)),native_fit=FIT_SOURCE,layout=sha(study/"layout.json"),
             torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),transformers=transformers.__version__)
    matrix=read(path) if path.is_file() else {"signature":sig,"runs":{}}
    assert matrix["signature"]==sig
    todo=[("teacher-"+t,t+"_rekey",19,True,"cited",None) for t in ("shortcut","balanced")]
    for seed in SEEDS:
        todo.extend((f"{v}-{seed}",v,seed,False,"cited",None) for v in VARIANTS)
        for t in ("official","shortcut","balanced"):
            ref=None if t=="official" else study/"weights"/("teacher-"+t)/"trial_768_moe.pth"
            todo.append((f"kd_{t}-{seed}","balanced_rekey",seed,False,"kd_official" if t=="official" else "kd_adapted",ref))
    prev=native.schedule
    native.schedule=schedule
    try:
        for tag,variant,seed,moe,objective,teacher in todo:
            weight=study/"weights"/tag/("trial_768_moe.pth" if moe else "trial_768.pth")
            if tag in matrix["runs"]:
                assert sha(weight)==matrix["runs"][tag]["weight"];continue
            if teacher is not None:assert sha(teacher)==matrix["runs"][teacher.parent.name]["weight"]
            rec=native.fit(tree,study,root,{"cited":layouts[variant]},tag,objective,seed,moe,cfg,teacher)
            rec.update(variant=variant,teacher=(teacher.parent.name if teacher is not None else "released") if objective.startswith("kd") else None)
            matrix["runs"][tag]=rec;save(path,matrix);print("fit",tag,rec["effective_labels"],rec["seconds"],flush=True)
            gc.collect();torch.cuda.empty_cache()
    finally:native.schedule=prev
    assert len(matrix["runs"])==23
    for seed in SEEDS:
        same=[v for v in matrix["runs"].values() if v["seed"]==seed]
        assert len({v["batch_order_sha256"] for v in same})==1
        assert len({(v["input_sha256"],v["label_sha256"]) for v in same if v["variant"]=="balanced_rekey"})==1
        for alias in ("static","rekey"):
            assert len({v["effective_labels"] for v in same if v["variant"].endswith("_"+alias)})==1
    print("ALL 23 FITS COMPLETE",flush=True)


if __name__=="__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:6]))
