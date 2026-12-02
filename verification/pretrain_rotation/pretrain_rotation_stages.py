"""Repeat the unfinished raw-text prompt on official pretraining and SFT checkpoints."""
import hashlib
import json
from pathlib import Path
import sys

from pretrain_rotation_stops import probe
from pretrain_rotation_score import file_hash


CHECKPOINTS = {
    "pretrain": ("pretrain_768.pth", False, "0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"),
    "dense_sft": ("full_sft_768.pth", False, "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"),
    "moe_sft": ("full_sft_768_moe.pth", True, "a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1"),
}


def main(root, tree):
    import datasets
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(tree))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    work = root / "results/pretrain-window-study"
    stops = json.loads((work / "stops.json").read_bytes())
    plan = json.loads((work / "inputs/plan.json").read_bytes())
    held = work / "inputs/held.jsonl"
    assert file_hash(held) == plan["files"]["held"]
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    docs = []
    for row, line in zip(plan["rows"]["held"], held.read_text("utf8").splitlines(), strict=True):
        text = json.loads(line)["text"]
        assert hashlib.sha256(text.encode()).hexdigest() == row["sha256"]
        seq = [tok.bos_token_id, *tok.encode(text, add_special_tokens=False)]
        if len(seq) >= 355:
            docs.append((row["sha256"], seq))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {"plan_sha256": file_hash(work / "inputs/plan.json"), "stops_sha256": file_hash(work / "stops.json"),
              "script_sha256": file_hash(Path(__file__)), "prompt": "BOS and raw document tokens", "models": {}}
    with torch.inference_mode():
        for key, (filename, moe, sha) in CHECKPOINTS.items():
            file = root / "weights" / filename
            assert file_hash(file) == sha
            model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=moe)).float().cuda().eval()
            model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"), strict=True)
            groups = {}
            for length in (323, 331, 335, 339, 347, 351):
                if length <= 339:
                    groups[f"matched_{length}"], _ = probe(model, docs, tok, length, 339, True)
                available = [(h,s) for h,s in docs if len(s) >= length + 16]
                groups[f"native_{length}"], _ = probe(model, available, tok, length, length, True)
            if key == "pretrain":
                for condition, measurement in groups.items():
                    # JSON object keys (including the sequence-length histogram) are strings on disk.
                    assert stops["models"]["official"][condition] == json.loads(json.dumps(measurement)), condition
            result["models"][key] = {"weight_sha256": sha, "measurements": groups}
            print(key, [(length, groups[f"native_{length}"]["early_eos"]) for length in (331,335,339,347,351)], flush=True)
            del model
    (work / "official-stages.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*[Path(x).resolve() for x in sys.argv[1:]])
