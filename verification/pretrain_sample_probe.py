"""Audit document boundaries in reproducible byte ranges of the official mini pretraining corpus."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


REVISION = "913a714cf00e7a36f6e71a807dadce034eafdf84"
URL = f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{REVISION}/pretrain_t2t_mini.jsonl"
SIZE = 1241043656
WINDOW = 512 * 1024


def sample(directory):
    directory.mkdir(parents=True, exist_ok=True)
    def fetch(i):
        start = (SIZE - WINDOW) * i // 7
        stop = start + WINDOW - 1
        req = Request(f"{URL}?download=true&start={start}", headers={"Range": f"bytes={start}-{stop}",
                      "User-Agent": "MiniMind pretraining data verification"})
        with urlopen(req, timeout=45) as stream:
            if stream.status != 206 or stream.headers["Content-Range"] != f"bytes {start}-{stop}/{SIZE}":
                raise RuntimeError("unexpected dataset byte range")
            data = stream.read(WINDOW + 1)
        assert len(data) == WINDOW
        lines = data.split(b"\n")
        if start:
            lines = lines[1:]
        if stop < SIZE - 1:
            lines = lines[:-1]
        lines = [row for row in lines if row]
        for row in lines:
            assert isinstance(json.loads(row)["text"], str)
        return {"start": start, "end": stop, "rows": len(lines), "sha256": hashlib.sha256(data).hexdigest()}, lines

    with ThreadPoolExecutor(4) as pool, (directory / "pretrain-sample.jsonl").open("wb") as out:
        manifest = []
        for item, lines in pool.map(fetch, range(8)):
            manifest.append(item)
            for line in lines:
                out.write(line + b"\n")
    (directory / "sample-manifest.json").write_text(json.dumps({"revision": REVISION, "windows": manifest}, indent=2), encoding="utf-8")
    print("Complete rows in eight fixed byte ranges:", sum(w["rows"] for w in manifest))


def count(directory, model_path):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    texts = [json.loads(row)["text"] for row in (directory / "pretrain-sample.jsonl").read_text(encoding="utf-8").splitlines()]
    counts = {limit: {"rows": len(texts), "synthetic_end_targets": 0, "naturally_full": 0, "document_token_count": 0,
                      "discarded_content_tokens": 0} for limit in (340, 512, 768, 1024)}
    for start in range(0, len(texts), 64):
        for enc in tokenizer.encode_batch(texts[start:start+64], add_special_tokens=False):
            size = len(enc.ids)
            for limit, entry in counts.items():
                entry["document_token_count"] += size
                entry["synthetic_end_targets"] += size > limit - 2
                entry["naturally_full"] += size == limit - 2
                entry["discarded_content_tokens"] += max(0, size - (limit - 2))
    (directory / "pretrain-boundaries.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts))


def native(directory, tree):
    sys.path.insert(0, str(tree.resolve()))
    from dataset.lm_dataset import PretrainDataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    counts = {}
    for limit in (340, 768):
        ds = PretrainDataset(str(directory / "pretrain-sample.jsonl"), tokenizer, max_length=limit)
        stats = Counter()
        for i in range(len(ds)):
            content = tokenizer.encode(ds.samples[i]["text"], add_special_tokens=False)
            gold = [tokenizer.bos_token_id, *content, tokenizer.eos_token_id][:limit]
            gold_labels = [t if t != tokenizer.pad_token_id else -100 for t in gold]
            pad = limit - len(gold)
            inputs, labels = ds[i]
            cut = len(content) > limit - 2
            stats["truncated" if cut else "natural"] += 1
            stats["mismatched_inputs"] += inputs.tolist() != gold + [tokenizer.pad_token_id]*pad
            stats["mismatched_targets"] += labels.tolist() != gold_labels + [-100]*pad
            if cut:
                stats["cut_targets_are_eos"] += labels[-1].item() == tokenizer.eos_token_id
                stats["cut_targets_are_next_token"] += labels[-1].item() == gold_labels[-1]
        counts[limit] = stats
    print(json.dumps(counts))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["sample", "count", "native"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "sample":
        sample(args.directory)
    elif args.action == "count":
        count(args.directory, args.model)
    else:
        result = native(args.directory, args.tree)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
