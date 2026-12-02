"""Cross example order with empty-thought augmentation while holding the Dense runtime seed fixed."""
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import source_train as training
from source_eval import HEAD, write_gz
from source_plan import TRAINER, save, sha

SEEDS=(42,73)
N=1200
EPOCHS=3


def crossed(original, order_seed, format_seed):
    import torch
    order,_=original(order_seed,N,EPOCHS)
    render,_=original(format_seed,N,EPOCHS)
    lookup=torch.full((EPOCHS,N),-1,dtype=torch.int8)
    assignments=hashlib.sha256()
    rows_hash=hashlib.sha256()
    digest=hashlib.sha256()
    steps_per_epoch=len(order)//EPOCHS
    for step,(mask,ids) in enumerate(render):
        lookup[step//steps_per_epoch,ids]=mask.to(torch.int8)
    assert not lookup.lt(0).any()
    assignments.update(lookup.numpy().tobytes())
    batches=[]
    for step,(mask,ids) in enumerate(order):
        keep=lookup[step//steps_per_epoch,ids].long()
        if order_seed==format_seed:assert torch.equal(mask,keep)
        rows_hash.update(ids.numpy().tobytes())
        digest.update(json.dumps([ids.tolist(),keep.tolist()],separators=(",",":")).encode())
        batches.append((keep,ids))
    return batches,digest.hexdigest(),rows_hash.hexdigest(),assignments.hexdigest()


def main(root,trainer,tree,study):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    sys.path.insert(0,str(trainer))
    import datasets
    from model.model_minimind import MiniMindConfig
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    assert MiniMindConfig().dropout==0
    plan=training.read(study/"inputs/plan.json")
    original=training.read(study/"training.json")
    assert original["signature"]["trainer"]==TRAINER and sha(study/"source_train.py")==original["signature"]["script"]
    layout=training.read(study/"layout.json")
    assert sha(study/"tensors.pt")==layout["tensor_sha256"]
    tensors=torch.load(study/"tensors.pt",map_location="cpu",weights_only=True)
    folder=study/"schedule-cross";folder.mkdir(exist_ok=True)
    (folder/"traces").mkdir(exist_ok=True)
    dest=folder/"matrix.json";sig=dict(script=sha(Path(__file__)),plan=sha(study/"inputs/plan.json"),
                                      training=sha(study/"training.json"),protocol=sha(study/"schedule-plan.json"))
    record=training.read(dest) if dest.exists() else {"signature":sig,"cells":{},"native":{}}
    assert record["signature"]==sig
    schedule=training.schedule
    for order in SEEDS:
        for fmt in SEEDS:
            tag=f"order{order}-format{fmt}"
            file=folder/"weights"/tag/"trial_768.pth"
            batches,signature,ids,mask=crossed(schedule,order,fmt)
            if tag in record["cells"]:
                assert sha(file)==record["cells"][tag]["weight"]
                continue
            def override(seed,n,epochs):
                assert seed==42 and n==N and epochs==EPOCHS
                return batches,signature
            training.schedule=override
            try:
                rec=training.fit(trainer,folder,root,tensors,tag,"contrast",42,False,plan)
            finally:
                training.schedule=schedule
            rec.update(order_seed=order,format_seed=fmt,row_order_sha256=ids,render_by_epoch_row_sha256=mask)
            if order==fmt:
                base=original["runs"][f"contrast-{order}"]
                prior=study/"weights"/f"contrast-{order}"/"trial_768.pth"
                assert sha(prior)==base["weight"]
                ref=torch.load(prior,map_location="cpu",weights_only=True)
                replay=torch.load(file,map_location="cpu",weights_only=True)
                assert ref.keys()==replay.keys()
                rec["identical_tensors"]=sum(torch.equal(ref[k],replay[k]) for k in ref)
                rec["total_tensors"]=len(ref)
                rec["matching_trace"]=base["trace_sha256"]==rec["trace_sha256"]
                assert rec["identical_tensors"]==len(ref) and rec["matching_trace"]
                assert (rec["input_sha256"],rec["label_sha256"],signature)==(base["input_sha256"],base["label_sha256"],base["batch_order_sha256"])
                del ref,replay
            record["cells"][tag]=rec;save(dest,record)
            print("fit",tag,rec["weight"][:10],rec.get("identical_tensors"),flush=True)
            gc.collect();torch.cuda.empty_cache()
    for order in SEEDS:
        assert len({v["row_order_sha256"] for v in record["cells"].values() if v["order_seed"]==order})==1
    for fmt in SEEDS:
        assert len({v["render_by_epoch_row_sha256"] for v in record["cells"].values() if v["format_seed"]==fmt})==1
    assert len({v["row_order_sha256"] for v in record["cells"].values()})==2
    assert len({v["render_by_epoch_row_sha256"] for v in record["cells"].values()})==2
    for tag in ("order42-format73","order73-format42"):
        out=folder/(tag+"-raw.json")
        export=folder/(tag+"-native.json.gz")
        if tag in record["native"]:
            assert sha(export)==record["native"][tag]["sha256"]
            continue
        cmd=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(tree/"model"),"--save_dir",str(folder/"weights"/tag),
             "--weight","trial","--use_moe","0","--device","cuda","--retrieval_eval",str(study/"inputs/held.jsonl"),str(out),
             "--retrieval_prompt","chat","--retrieval_k","3","--max_new_tokens","48","--retrieval_citations"]
        log=folder/(tag+"-native.log")
        with log.open("w",encoding="utf8") as stream:
            proc=subprocess.run(cmd,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree)),stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError(log.read_text("utf8",errors="replace")[-2000:])
        value=training.read(out);summary=value["summary"]
        assert value["settings"]["cases_sha256"]==plan["files"]["held.jsonl"]
        del value["settings"]["load_from"],value["settings"]["save_dir"]
        write_gz(export,(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n").encode())
        record["native"][tag]=dict(sha256=sha(export),original_sha256=sha(out),summary=summary,head=HEAD)
        save(dest,record);print("native",tag,summary["changed_queries"]["paired_orders"],flush=True)
    import shutil
    shutil.copyfile(dest,study/"public/schedule-matrix.json")
    archive=study/"public/schedule-controls.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted([*folder.glob("*-native.json.gz"),*(folder/"traces").glob("*.json")]):
            info=zipfile.ZipInfo(path.name,date_time=(2026,12,2,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if path.suffix==".gz" else zipfile.ZIP_DEFLATED
            z.writestr(info,path.read_bytes())
    print("schedule controls finished",flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:5]))
