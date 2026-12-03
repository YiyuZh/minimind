"""Train A-T students and replay the matched A-E control using the native objective."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

from label_plan import SEEDS, digest, prior, training_rows


def read(path):
    return json.loads(path.read_bytes())


def expanded_layout(tree, reference, narrow, plan):
    import importlib.util
    import torch
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    from transformers import AutoTokenizer
    spec = importlib.util.spec_from_file_location("reference_prompt", reference/"scripts/eval_retrieval.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    assert api.CITATION_INSTRUCTION == prior.CITED
    tok = AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    native = SFTDataset.__new__(SFTDataset)
    native.tokenizer, native.max_length = tok, plan["fit"]["length"]
    native.bos_id = tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    native.eos_id = tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    wide = {k:v.clone() for k,v in narrow.items()}
    changed_input = changed_target = 0
    for epoch in range(3):
        old, rows = training_rows(epoch)
        assert digest(b"".join(map(prior.encode,rows))) == plan["train"][epoch]["sha256"]
        for i,(a,b) in enumerate(zip(old,rows,strict=True)):
            ac,bc = a["case"],b["case"]
            texts_before = [p["text"] for p in ac["passages"]]
            assert texts_before == [p["text"] for p in bc["passages"]]
            msg = api.make_messages(bc,bc["passages"],prior.CITED)
            prompt = native.create_chat_prompt([*msg,{"role":"assistant","content":b["label"]}])
            old_ids = [p["id"] for p in ac["passages"]] + json.loads(a["label"])["sources"]
            new_ids = [p["id"] for p in bc["passages"]] + json.loads(b["label"])["sources"]
            old_sources, new_sources = (json.loads(x["label"])["sources"] for x in (a,b))
            edits = [(u,v) for u,v in zip(old_ids,new_ids,strict=True) if u!=v]
            gold_edits = [(u,v) for u,v in zip(old_sources,new_sources,strict=True) if u!=v]
            for keep in (0,1):
                current = post_processing_chat(prompt,remove_empty_think=not keep)
                assert current.endswith(b["label"]+tok.eos_token+"\n")
                new = tok(current).input_ids
                row = epoch*960+i
                old_x, old_y = (narrow[key][keep,row] for key in ("x","y"))
                assert len(new) == int(old_x.ne(tok.pad_token_id).sum()) <= native.max_length
                x = torch.tensor(new+[tok.pad_token_id]*(native.max_length-len(new)),dtype=old_x.dtype)
                y = torch.tensor(native.generate_labels(x.tolist()),dtype=old_y.dtype)
                assert torch.equal(y.ne(-100),old_y.ne(-100))
                dx = old_x!=x
                dy = old_y!=y
                def replacements(old_values,new_values):
                    return list(zip(old_values.tolist(),new_values.tolist(),strict=True))
                expected = lambda pairs: [(tok.convert_tokens_to_ids(u),tok.convert_tokens_to_ids(v)) for u,v in pairs]
                assert replacements(old_x[dx],x[dx]) == expected(edits)
                assert replacements(old_y[dy],y[dy]) == expected(gold_edits)
                wide["x"][keep,row]=x
                wide["y"][keep,row]=y
                changed_input += int(dx.sum())
                changed_target += int(dy.sum())
    record = {"matched_native_rows":5760,"changed_input_ids":changed_input,"changed_target_ids":changed_target}
    for key,t in wide.items():
        record[key+"_sha256"] = digest(t.numpy().tobytes())
    return wide,record


def main(root,tree,reference,oldstudy,helpers,study):
    sys.path[:0] = [str(tree),str(helpers),str(oldstudy)]
    import datasets
    import torch
    import source_train as helper
    import sufficiency_train as old
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    helper.verify_tree(tree,prior.TRAINER,root/"sources/projection-7b6a6be0.zip",
                       ["trainer/train_distillation.py","model/model_minimind.py","dataset/lm_dataset.py","trainer/trainer_utils.py","model/tokenizer.json","model/tokenizer_config.json"])
    helper.verify_tree(reference,old.REFERENCE,root/"sources/retrieval-citations-6a399fe9.zip",["scripts/eval_retrieval.py"])
    cfg = read(study/"inputs/plan.json")
    earlier = read(oldstudy/"training.json")
    previous_layout = read(oldstudy/"layout.json")
    assert cfg["generator"] == prior.sha(Path(__file__).with_name("label_plan.py"))
    assert prior.sha(Path(helper.__file__)) == earlier["signature"]["native_fit"]
    assert prior.sha(Path(old.__file__)) == earlier["signature"]["source"]
    assert prior.sha(oldstudy/"layout.json") == earlier["signature"]["layout"]
    assert prior.sha(oldstudy/"layouts.pt") == previous_layout["tensors"]
    for name,h in read(oldstudy/"inputs/plan.json")["official_weights"].items():
        assert prior.sha(root/"weights"/name) == h
    narrow = torch.load(oldstudy/"layouts.pt",map_location="cpu",weights_only=True)["balanced_rekey"]
    wide,layout = expanded_layout(tree,reference,narrow,cfg)
    prior.save(study/"layout.json",layout)
    (study/"traces").mkdir(exist_ok=True)
    teacher = oldstudy/"weights/teacher-balanced/trial_768_moe.pth"
    teacher_hash = prior.sha(teacher)
    assert teacher_hash == earlier["runs"]["teacher-balanced"]["weight"]
    sig = dict(plan=prior.sha(study/"inputs/plan.json"),layout=prior.sha(study/"layout.json"),baseline=prior.sha(oldstudy/"training.json"),
               driver=prior.sha(Path(__file__)),teacher=teacher_hash,helper=prior.sha(Path(helper.__file__)),native=prior.TRAINER)
    dest = study/"training.json"
    record = read(dest) if dest.is_file() else {"signature":sig,"fits":{}}
    assert record["signature"] == sig
    trials = [("replay-kd-73","kd_adapted",73,False)] + [(f"wide-{s}-{seed}",obj,seed,True) for seed in SEEDS for s,obj in (("ce","cited"),("kd","kd_adapted"))]
    helper.schedule = old.schedule
    for name,obj,seed,expanded in trials:
        control = ("kd_balanced-" if obj=="kd_adapted" else "balanced_rekey-")+str(seed)
        parent = earlier["runs"][control]
        wp = study/"weights"/name/"trial_768.pth"
        if name not in record["fits"]:
            cell = helper.fit(tree,study,root,{"cited":wide if expanded else narrow},name,obj,seed,False,cfg,teacher if obj=="kd_adapted" else None)
            assert cell["batch_order_sha256"] == parent["batch_order_sha256"] and cell["effective_labels"] == parent["effective_labels"]
            trace = read(study/"traces"/(name+".json"))
            prev = read(oldstudy/"traces"/(control+".json"))
            assert [(s["step"],s["labels"],s["lr"]) for s in trace] == [(s["step"],s["labels"],s["lr"]) for s in prev]
            cell["control"] = control
            if not expanded:
                for k in ("input_sha256","label_sha256","trace_sha256"):
                    assert cell[k] == parent[k],k
                a,b=[torch.load(p,map_location="cpu",weights_only=True) for p in (wp,oldstudy/"weights"/control/"trial_768.pth")]
                assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
                cell["bitwise_equal_tensors"] = len(a)
                del a,b
            record["fits"][name]=cell
            prior.save(dest,record)
        assert prior.sha(wp)==record["fits"][name]["weight"]
        print("fit",name,record["fits"][name]["updates"],record["fits"][name]["effective_labels"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    assert len(record["fits"])==7
    print("ALL SEVEN NATIVE FITS COMPLETE",flush=True)


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:7]))
