"""Replay the native pretraining-boundary CLI on intact DRCD paragraphs at matched positions."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from real_train import read,save,sha

HEAD = "3e1580580531bfecaaeddff42010f1661cdf8f0e"
DEV = "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928"
SEEDS = (19,47,83)
LENGTHS = (256,339,383)
HORIZON = 16


def prepare(root,study,dev):
    assert sha(dev)==DEV
    prior = root/"results/pretrain-context-study"
    tree = root/"trees/pretrain-context-3e158058"
    cli = tree/"scripts/eval_pretrain_boundaries.py"
    with zipfile.ZipFile(root/"sources/sufficiency-pretraining-3e158058.zip") as archive:
        assert archive.comment.decode()==HEAD
        for path in ("scripts/eval_pretrain_boundaries.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json"):
            assert archive.read(path).replace(b"\r\n",b"\n")== (tree/path).read_bytes().replace(b"\r\n",b"\n")
    sys.path.insert(0,str(tree))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    old = prior/"inputs/train.jsonl"
    training = [json.loads(l)["text"] for l in old.read_bytes().splitlines()]
    previous_plan = read(prior/"inputs/plan.json")
    assert len(training)==192
    if "training_file_sha256" in previous_plan:
        assert sha(old)==previous_plan["training_file_sha256"]
    def spans(words):
        return {tuple(words[i:i+32]) for i in range(len(words)-31)}
    excluded = set()
    for text in training:
        excluded.update(spans(tok.encode(text,add_special_tokens=False)))
    articles = set()
    rejected_overlap = 0
    rows,meta = [],[]
    candidates = [(a["id"],p["id"],p["context"]) for a in read(dev)["data"] for p in a["paragraphs"]]
    for aid,pid,text in sorted(candidates,key=lambda v:hashlib.sha256(("drcd-pretrain-transfer/"+v[1]).encode()).digest()):
        if aid in articles:
            continue
        ids = tok.encode(text,add_special_tokens=False)
        if len(ids)+1 < max(LENGTHS)+HORIZON or {tok.bos_token_id,tok.eos_token_id,tok.pad_token_id}.intersection(ids):
            continue
        if not spans(ids).isdisjoint(excluded):
            rejected_overlap+=1
            continue
        rows.append({"text":text})
        articles.add(aid)
        meta.append(dict(article=aid,paragraph=pid,tokens=len(ids),content_sha256=hashlib.sha256(text.encode()).hexdigest()))
        if len(rows)==128:
            break
    assert len(rows)==len(articles)==128
    doc=study/"inputs/pretrain-paragraphs.jsonl"
    doc.write_bytes(b"".join((json.dumps(v,ensure_ascii=False,separators=(",",":"))+"\n").encode() for v in rows))
    matrix=read(prior/"matrix.json")
    tags=["official"]+[f"{arm}-{seed}" for arm in ("fixed","mixed") for seed in SEEDS]
    weights={t:matrix["official"] if t=="official" else matrix["trials"][t]["sha256"] for t in tags}
    plan=dict(dev_sha256=DEV,training_file_sha256=sha(old),previous_matrix_sha256=sha(prior/"matrix.json"),
              inputs_sha256=sha(doc),evaluator=HEAD,script_sha256=sha(Path(__file__)),
              model_file_sha256=hashlib.sha256(cli.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),prefixes=LENGTHS,
              horizon=HORIZON,ends_scored=False,rows=meta,rejected_overlap=rejected_overlap,weights=weights,
              comparison="Compare the same three fixed-340 and mixed-296/384 trained checkpoint pairs previously evaluated on the training corpus. Select 128 unique DRCD articles with genuine continuation through position 398. Exclude any 32-token span shared with the 192 continuation-training documents. The primary comparison counts premature EOS within 16 greedy tokens following 339 total input tokens. Report all three seed differences and gold-continuation NLL. Positions 256 and 383 provide context. DRCD passage ends are not annotated article endings.")
    save(study/"pretrain-corpus-plan.json",plan)
    return plan,doc,tree,prior


def run(root,study,dev,registered):
    plan,doc,tree,prior=prepare(root,study,dev)
    if not registered:
        print("prepared",sha(study/"pretrain-corpus-plan.json"),len(plan["rows"]),flush=True)
        return
    assert (study/"pretrain-corpus-plan.json").read_bytes()==registered.read_bytes()
    out=study/"pretrain-corpus.json"
    result=read(out) if out.exists() else dict(plan_sha256=sha(registered),models={})
    assert result["plan_sha256"]==sha(registered)
    folder=study/"pretrain-cli"
    folder.mkdir(exist_ok=True)
    for tag,expected in plan["weights"].items():
        weight=root/"weights/pretrain_768.pth" if tag=="official" else prior/"trials"/tag/"step_768.pth"
        assert sha(weight)==expected
        dest=folder/(tag+".json")
        if tag in result["models"]:
            assert result["models"][tag]["raw_sha256"]==sha(dest)
            continue
        args=[sys.executable,"-B",str(tree/"scripts/eval_pretrain_boundaries.py"),"--data_path",str(doc),"--weight_path",str(weight),
              "--prefix_lengths",*map(str,LENGTHS),"--horizon",str(HORIZON),"--end_max_tokens","1","--max_docs","128",
              "--batch_size","8","--device","cuda","--output",str(dest)]
        subprocess.run(args,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),check=True)
        stats=read(dest)
        assert stats["documents_read"]==128 and stats["rows_with_boundary_markers_skipped"]==0 and stats["natural_end"]["documents"]==0
        assert all(v["documents"]==128 and v["gold_tokens"]==128*HORIZON and sum(v["first_eos_by_step"])==v["early_eos"] for v in stats["prefixes"])
        result["models"][tag]=dict(weight=expected,raw_sha256=sha(dest),prefixes=stats["prefixes"])
        save(out,result)
        print("pretraining CLI",tag,[(p["prefix_tokens"],p["early_eos"]) for p in stats["prefixes"]],flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("study",type=Path)
    cli.add_argument("dev",type=Path)
    cli.add_argument("--registered",type=Path)
    args=cli.parse_args()
    run(args.root.resolve(),args.study.resolve(),args.dev.resolve(),args.registered)
