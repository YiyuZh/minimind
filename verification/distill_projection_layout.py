"""Measure native supervised positions on fixed public text windows and freeze benchmark batches."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys


def main(root):
    root = root.resolve()
    data_dir = root/"validation-inputs"
    tree = root/"trees"/"retrieval-final-0352c920"
    sys.path.insert(0, str(tree))
    from dataset.lm_dataset import SFTDataset
    from transformers import AutoTokenizer
    import torch
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True)
    sample = data_dir/"distill-official-sample.jsonl"
    manifest = json.loads((data_dir/"distill-official-manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == manifest["sample_sha256"]
    out = root/"results"/"distill-projection"
    out.mkdir(exist_ok=True)
    proof = {"official": manifest, "groups": {}, "bench_inputs": {}}
    for tag, length, batch_size, path in (("native-340-b32",340,32,sample), ("native-340-b8",340,8,sample),
                                         ("native-768-b8",768,8,sample),
                                         ("retrieval-160-b5",160,5,data_dir/"retrieval-train-order-42.jsonl")):
        ds = SFTDataset(str(path), tokenizer, max_length=length)
        indices = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42)).tolist()
        random.seed(42)
        groups = []
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start+batch_size]
            rows = [ds[i] for i in ids]
            x = torch.stack([r[0] for r in rows])
            labels = torch.stack([r[1] for r in rows])
            mask = labels[:, 1:].ne(-100)
            ncol = int(mask.any(0).sum())
            groups.append(dict(rows=ids, x=x, labels=labels, num=len(ids), columns=ncol,
                               active=int(mask.sum()), empty_rows=int((~mask.any(1)).sum()), dense=len(ids)*length,
                               union=len(ids)*ncol))
        full = sorted((g for g in groups if g["num"] == batch_size), key=lambda g:g["columns"])
        proof["groups"][tag] = {k:sum(g[k] for g in groups) for k in ("num","active","empty_rows","dense","union")}
        proof["groups"][tag].update(batches=len(groups), column_quartiles=[full[int((len(full)-1)*q)]["columns"] for q in (.25,.5,.75)])
        for name, q in (("sparse",.25),("median",.5),("dense",.75)):
            group = full[int((len(full)-1)*q)]
            key = tag+"-"+name
            dump = out/(key+".pt")
            torch.save((group["x"], group["labels"]), dump)
            fingerprint = hashlib.sha256(group["x"].numpy().tobytes()+group["labels"].numpy().tobytes()).hexdigest()
            proof["bench_inputs"][key] = dict(indices=group["rows"], active=group["active"], columns=group["columns"],
                                              dense=group["dense"], union=group["union"], tensor_sha256=fingerprint)
    (out/"layout.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(proof["groups"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
