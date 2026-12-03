"""Build three supervision policies on identical passages and train with MiniMind's native trainer."""
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
from real_train import EVALUATOR, TRAINER, WEIGHTS, archive_tree, fit, prepare, read, save, sha


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_rows(path, data):
    path.write_bytes(b"".join((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for item in data))


def policy_sets(old, baseline, tokenizer):
    review = read(HERE / "train-review.json")["decisions"]
    groups = defaultdict(list)
    removed = set()
    for case, record in zip(old, baseline, strict=True):
        name = case["id"]
        if not name.endswith("-yes"):
            continue
        if name in review:
            fingerprint = hashlib.sha256(json.dumps(case["passages"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
            assert fingerprint == review[name]["passages_sha256"]
            if review[name]["decision"] == "none":
                removed.add(name)
        target = record["conversations"][-1]["content"]
        # Include the source list and the end of the turn in the matching length.
        n = len(tokenizer.encode(target + tokenizer.eos_token + "\n", add_special_tokens=False))
        groups[(json.loads(target)["sources"][0], n)].append(name)
    assert len(removed) == 37 and set(review).issubset(set.union(*(set(v) for v in groups.values())))
    shuffled = set()
    strata = []
    for (letter, length), members in sorted(groups.items()):
        count = len(removed.intersection(members))
        ordered = sorted(members, key=lambda name: hashlib.sha256(("drcd-label-shuffle-v1/" + name).encode()).digest())
        shuffled.update(ordered[:count])
        strata.append({"source": letter, "target_length": length, "positives": len(ordered), "refusals_added": count})
    assert len(shuffled) == len(removed) and shuffled != removed
    return {"document": set(), "reviewed": removed, "shuffled": shuffled}, strata


def make_tensors(inputs, tokenizer):
    import torch
    from dataset import lm_dataset
    post = lm_dataset.post_processing_chat
    xs, ys = [], []
    for order in ("ranked", "reversed"):
        ds = lm_dataset.SFTDataset(str(inputs / (order + ".jsonl")), tokenizer, max_length=340)
        assert len(ds) == 384
        for keep in (False, True):
            with patch.object(lm_dataset, "post_processing_chat", side_effect=lambda p: post(p,remove_empty_think=not keep)):
                entries = [ds[i] for i in range(len(ds))]
            x, y = (torch.stack(group).to(torch.int16) for group in zip(*entries, strict=True))
            for xx, yy in zip(x,y, strict=True):
                active = yy.ne(-100).nonzero(as_tuple=True)[0]
                assert len(active) and (yy[active] == xx[active]).all()
                assert yy[active][-len(ds.eos_id):].tolist() == ds.eos_id
            xs.append(x)
            ys.append(y)
    return torch.stack(xs), torch.stack(ys)


def main(root, study, product):
    import datasets
    import torch
    import transformers
    from transformers import AutoTokenizer
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    tree = archive_tree(root, "projection", TRAINER)
    evaluator = archive_tree(root, "bound", EVALUATOR)
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(product / "scripts"))
    from prepare_retrieval_sft import export_sft
    plan = read(HERE / "protocol.json")
    prior = root / "results/retrieval-context-budget"
    previous = read(prior / "training.json")
    assert sha(prior / "inputs/query/train.jsonl") == read(prior / "inputs/manifest.json")["files"]["query/train.jsonl"]
    assert all(sha(root / "weights" / key) == value for key, value in WEIGHTS.items())
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    document = rows(prior / "inputs/query/train.jsonl")
    study.mkdir(exist_ok=True, parents=True)
    base = study / "baseline-ranked.jsonl"
    export_sft(prior / "inputs/query/train.jsonl", base, missing="abstain")
    sets, strata = policy_sets(document, rows(base), tok)
    save(study / "policy.json", {"strata":strata,"changed":{k:sorted(v) for k,v in sets.items()},
         "overlap":len(sets["reviewed"] & sets["shuffled"]), "review":sha(HERE/"train-review.json"),"source":sha(prior/"inputs/query/train.jsonl")})
    signature={"protocol":sha(HERE/"protocol.json"),"review":sha(HERE/"train-review.json"),"policy":sha(study/"policy.json"),"runner":sha(Path(__file__)),
               "exporter":sha(product/"scripts/prepare_retrieval_sft.py"),"evaluator":EVALUATOR,"trainer":TRAINER,"torch":str(torch.__version__),
               "transformers":transformers.__version__,"device":torch.cuda.get_device_name(0)}
    receipt=study/"training.json"
    report=read(receipt) if receipt.exists() else {"signature":signature,"layouts":{},"runs":{}}
    assert signature==report["signature"]
    frozen=study/"original-layout"
    (frozen/"inputs").mkdir(parents=True,exist_ok=True)
    source=prior/"inputs/query/train.jsonl"
    (frozen/"inputs/train.jsonl").write_bytes(source.read_bytes())
    original_x, original_y = prepare(frozen,tree,evaluator,{"fit":plan["fit"],"files":{"train.jsonl":sha(source)}})
    original_x=torch.nn.functional.pad(original_x,(0,340-original_x.shape[-1]),value=tok.pad_token_id)
    original_y=torch.nn.functional.pad(original_y,(0,340-original_y.shape[-1]),value=-100)
    for policy in plan["methods"]:
        dest=study/policy
        inputs=dest/"inputs";inputs.mkdir(parents=True,exist_ok=True);(dest/"traces").mkdir(exist_ok=True)
        changed=sets[policy]; prepared=[]
        for row in document:
            item=dict(row)
            if row["id"] in changed:
                item["answers"],item["support_ids"]=[],[]
            # Paired evaluation annotations require matching gold; each training row is independent.
            item.pop("sufficiency_pair_id",None)
            prepared.append(item)
        cases=inputs/"train.jsonl";write_rows(cases,prepared)
        counts={}
        for order in ("ranked","reversed"):
            counts[order]=export_sft(cases,inputs/(order+".jsonl"),order=order,missing="abstain")
            assert counts[order]=={"written":384,"answered":192-len(changed),"abstained":192+len(changed),"skipped":0}
        x,y=make_tensors(inputs,tok)
        assert x.shape==y.shape==original_x.shape
        for i,row in enumerate(document):
            if row["id"] not in changed:
                assert torch.equal(x[:,i],original_x[:,i]) and torch.equal(y[:,i],original_y[:,i])
            else:
                assert not torch.equal(y[:,i],original_y[:,i])
                for variant in range(4):
                    start=original_y[variant,i].ne(-100).nonzero()[0].item()
                    assert torch.equal(x[variant,i,:start],original_x[variant,i,:start])
        report["layouts"][policy]={"counts":counts,"x_sha256":hashlib.sha256(x.numpy().tobytes()).hexdigest(),
            "y_sha256":hashlib.sha256(y.numpy().tobytes()).hexdigest(),"ranked":sha(inputs/"ranked.jsonl"),"reversed":sha(inputs/"reversed.jsonl")}
        cfg={"fit":plan["fit"],"files":{"train.jsonl":sha(cases)}}
        for seed in ([73] if policy=="document" else plan["seeds"]):
            for arm in plan["arms"]:
                tag=f"{policy}-{arm}-{seed}"
                if tag in report["runs"]:
                    item=report["runs"][tag];assert item["weight"]==sha(dest/"weights"/tag/"trial_768.pth")
                    assert item["trace_sha256"]==sha(dest/"traces"/(tag+".json"));continue
                item=fit(tag,arm,seed,False,cfg,dest,tree,root,x,y,None)
                origin=previous["runs"][f"query-{arm}-{seed}"]
                assert item["batch_order_sha256"]==origin["batch_order_sha256"]
                if policy=="document":
                    assert all(item[k]==origin[k] for k in ("weight","trace_sha256","effective_labels","input_sha256","label_sha256"))
                report["runs"][tag]=item
                save(receipt,report)
                print("fit",tag,item["seconds"],item["weight"][:12],flush=True)
                gc.collect();torch.cuda.empty_cache()
    for arm in plan["arms"]:
        for seed in plan["seeds"]:
            assert report["runs"][f"reviewed-{arm}-{seed}"]["effective_labels"]==report["runs"][f"shuffled-{arm}-{seed}"]["effective_labels"]
    assert len(report["runs"])==14


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:4]))
