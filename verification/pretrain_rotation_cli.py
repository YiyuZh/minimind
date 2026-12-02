"""Check native pretraining CLI window rotation through four epochs and multiple data workers."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def run(tree, temp):
    import datasets  # upstream Windows DLL import order
    import torch
    from transformers import AutoTokenizer
    from torch.utils.data import DistributedSampler
    sys.path.insert(0, str(tree))
    from dataset.lm_dataset import PretrainDataset
    temp.mkdir(parents=True, exist_ok=True)
    model_dir = temp / "model"
    model_dir.mkdir(exist_ok=True)
    for path in (tree / "model").glob("*.json"):
        shutil.copyfile(path, model_dir / path.name)
    trainer = temp / "trainer"
    trainer.mkdir(exist_ok=True)
    datafile = temp / "rows.jsonl"
    texts = ["7", "", "78123", "12345678901234567890123456789",
             "5432109876543210987654321", "235689089456123578", "9485670236148", "583102976409573812"]
    datafile.write_text("".join(json.dumps({"text": row}) + "\n" for row in texts), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    data = PretrainDataset(str(datafile), tokenizer, 8, rotate_windows=True)
    complete = [[tokenizer.bos_token_id, *tokenizer.encode(t, add_special_tokens=False), tokenizer.eos_token_id] for t in texts]
    epoch_orders = []
    for epoch in range(4):
        data.set_epoch(epoch)
        ranks = []
        for rank in (0, 1):
            sampler = DistributedSampler(data, num_replicas=2, rank=rank, shuffle=True, seed=17)
            sampler.set_epoch(epoch)
            indices = list(sampler)
            for i in indices:
                seq = complete[i]
                end = max(0, len(seq) - 8)
                offsets = list(range(0, end, 7)) + [end]
                if end:
                    offsets = [offsets[0], offsets[-1], *offsets[1:-1]]
                start = offsets[epoch % len(offsets)]
                expect = seq[start:start + 8]
                ids, labels = data[i]
                assert ids.tolist() == expect + [tokenizer.pad_token_id] * (8 - len(expect))
                assert labels.tolist() == expect + [-100] * (8 - len(expect))
            ranks.append(indices)
        assert sorted(ranks[0] + ranks[1]) == list(range(len(texts)))
        epoch_orders.append(ranks)
    outputs, losses = {}, {}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(tree))
    for label, workers, rotate in (("fixed", 0, False), ("rotating0", 0, True), ("rotating2", 2, True)):
        destination = temp / label
        command = [sys.executable, str(tree / "trainer/train_pretrain.py"), "--device", "cpu",
                   "--save_dir", str(destination), "--save_weight", label, "--data_path", str(datafile),
                   "--epochs", "4", "--batch_size", "4", "--accumulation_steps", "1", "--max_seq_len", "8",
                   "--num_workers", str(workers), "--from_weight", "none", "--from_resume", "0",
                   "--hidden_size", "64", "--num_hidden_layers", "1", "--seed", "17", "--log_interval", "1"]
        if rotate:
            command.append("--rotate_windows")
        proc = subprocess.run(command, cwd=trainer, env=env, text=True, errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(proc.stdout[-5000:])
        values = re.findall(r"Epoch:\[(\d+)/4\]\((\d+)/2\), loss: ([\d.]+)", proc.stdout)
        assert [(int(e), int(step)) for e, step, _ in values] == [(e, s) for e in range(1, 5) for s in (1, 2)]
        losses[label] = [float(v) for _, _, v in values]
        state = torch.load(destination / (label + "_64.pth"), map_location="cpu", weights_only=True)
        h = hashlib.sha256()
        for key, val in sorted(state.items()):
            h.update(key.encode())
            h.update(val.contiguous().view(torch.uint8).numpy().tobytes())
        outputs[label] = h.hexdigest()
    assert losses["fixed"][:2] == losses["rotating0"][:2]
    assert losses["rotating0"] == losses["rotating2"] and outputs["rotating0"] == outputs["rotating2"]
    assert outputs["fixed"] != outputs["rotating0"]
    return {"epochs": 4, "updates": 8, "workers_tested": [0, 2], "rank_indices": epoch_orders,
            "checkpoint_tensor_sha256": outputs, "printed_losses": losses}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())))
