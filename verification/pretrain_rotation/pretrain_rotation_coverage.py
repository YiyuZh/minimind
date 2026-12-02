"""Compare native windows with absolute positions in every complete sampled document."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def run(sample, tree):
    import datasets
    from transformers import AutoTokenizer
    import torch
    sys.path.insert(0, str(tree))
    from dataset.lm_dataset import PretrainDataset
    torch.set_num_threads(1)
    base = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    bodies = [base.encode(json.loads(line)["text"], add_special_tokens=False)
              for line in sample.read_text(encoding="utf-8").splitlines()]
    report = {"sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(), "documents": len(bodies), "widths": {}}
    assert report["sample_sha256"] == "ab8f794b49f9a542784f831bf39b398e4ef89c71f590ecd446ae7767e78f7acd"
    for width in (340, 768):
        spans = [max(len(body) + 2 - width, 0) for body in bodies]
        cycles = Counter(1 + len(range(0, end, width - 1)) for end in spans)
        report["widths"][width] = {"cycle_lengths": dict(sorted(cycles.items()))}
        for side in ("right", "left"):
            tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True, truncation_side=side)
            data = PretrainDataset(str(sample), tok, width, rotate_windows=True)
            totals = [Counter() for _ in range(max(2, max(cycles)))]
            for i, (body, end) in enumerate(zip(bodies, spans)):
                seq = [tok.bos_token_id, *body, tok.eos_token_id]
                eligible = {pos for pos in range(1, len(seq)) if seq[pos] != tok.pad_token_id}
                eos = len(seq) - 1
                count = 1 + len(range(0, end, width - 1))
                # Independent oracle: strides from the retained edge and a window anchored at the far edge.
                starts = [0] if not end else [0, end, *range(width - 1, end, width - 1)]
                assert len(set(starts)) == count
                if side == "left":
                    starts = [end - s for s in starts]
                seen = set()
                for epoch, acc in enumerate(totals):
                    data.set_epoch(epoch)
                    inputs, labels = data[i]
                    start = starts[epoch % count]
                    crop = seq[start:start + width]
                    expect = crop + [tok.pad_token_id] * (width - len(crop))
                    assert inputs.tolist() == expect
                    actual = labels.tolist()
                    assert actual == [t if t != tok.pad_token_id else -100 for t in expect]
                    positions = {start + j for j in range(1, len(crop)) if actual[j] != -100}
                    seen.update(positions)
                    acc["supervised_targets_this_epoch"] += len(positions)
                    acc["distinct_content_through_epoch"] += len(seen) - int(eos in seen)
                    acc["natural_eos_seen_through_epoch"] += eos in seen
                    acc["documents_still_missing_content"] += bool((eligible - seen) - {eos})
                    if epoch >= count - 1:
                        assert seen == eligible
            report["widths"][width][side] = totals
    return report


if __name__ == "__main__":
    sample, tree, target = map(Path, sys.argv[1:])
    summary = run(sample.resolve(), tree.resolve())
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(summary["documents"], {k: v["cycle_lengths"] for k, v in summary["widths"].items()})
