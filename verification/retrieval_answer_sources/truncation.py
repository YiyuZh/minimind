"""Count supervised tokens left after native SFT truncation on the frozen training rows."""
from pathlib import Path
import shutil
import sys
import tempfile

from real_train import archive_tree, prepare, read, save, EVALUATOR, TRAINER


def main(root,study):
    tr = archive_tree(root,"projection",TRAINER)
    ev = archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tr))
    import datasets
    from dataset.lm_dataset import SFTDataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tr/"model"),local_files_only=True)
    ds = SFTDataset.__new__(SFTDataset)
    ds.tokenizer = tok
    ds.bos_id = tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    ds.eos_id = tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    plan = read(study/"inputs/plan.json")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"inputs").mkdir()
        shutil.copyfile(study/"inputs/train.jsonl",work/"inputs/train.jsonl")
        x,y = prepare(work,tr,ev,plan)
    results = {}
    for limit in (340,512,768,904):
        ds.max_length = limit
        by_variant = []
        for xx,yy in zip(x,y,strict=True):
            row = dict(rows=len(xx),sequences_longer=0,no_supervised_tokens=0,partially_lost_target=0,
                       complete_target=0,retained_tokens=0,available_tokens=0)
            for item,gold in zip(xx.tolist(),yy.tolist(),strict=True):
                valid = sum(v!=tok.pad_token_id for v in item)
                labels = ds.generate_labels(item[:limit])
                kept = sum(v!=-100 for v in labels)
                expected = sum(v!=-100 for v in gold)
                row["sequences_longer"] += valid>limit
                row["no_supervised_tokens"] += kept==0
                row["partially_lost_target"] += 0<kept<expected
                row["complete_target"] += kept==expected
                row["retained_tokens"] += kept
                row["available_tokens"] += expected
            assert sum(row[k] for k in ("no_supervised_tokens","partially_lost_target","complete_target"))==row["rows"]
            by_variant.append(row)
        results[str(limit)] = by_variant
    save(study/"truncation.json",dict(variants=["ranked-no-think","ranked-empty-think","reversed-no-think","reversed-empty-think"],
         limits=results))
    print("native supervision:", [(k,v[0]["no_supervised_tokens"],v[0]["partially_lost_target"],v[0]["complete_target"]) for k,v in results.items()])


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
