"""Reproduce a real single-process ↔ two-rank training resume on CPU."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import sys

import datasets
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from dataset.lm_dataset import PretrainDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_pretrain as trainer
from trainer import trainer_utils as utils

ROOT = Path(sys.argv[2]).resolve()
STEP = 16
N = 64


class TracedDocuments(PretrainDataset):
    def __getitem__(self, index):
        self.visited.append(index)
        return super().__getitem__(index)


def train(run, snapshot=None, capture_step=None):
    work = ROOT / run
    (work / "trainer").mkdir(parents=True, exist_ok=True)
    (work / "out").mkdir(exist_ok=True)
    os.chdir(work / "trainer")
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=1, max_position_embeddings=128)
    trainer.lm_config = config
    torch.manual_seed(7)
    model = MiniMindForCausalLM(config)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0005)
    previous = None
    if snapshot is not None:
        previous = utils.lm_checkpoint(config, weight="trial", save_dir=str(ROOT / snapshot / "snapshot"))
        model.load_state_dict(previous["model"])
        optim.load_state_dict(previous["optimizer"])
    trainer.model = DistributedDataParallel(model) if dist.is_initialized() else model
    trainer.optimizer = optim
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=False)
    trainer.autocast_ctx = nullcontext()
    trainer.args = SimpleNamespace(device="cpu", epochs=1, learning_rate=0.0005, warmup_ratio=0,
                                   accumulation_steps=1, grad_clip=1, log_interval=1000,
                                   save_interval=capture_step or 1000, save_dir="../out", save_weight="trial")
    def save(*args, **kwargs):
        result = utils.lm_checkpoint(*args, **kwargs)
        if kwargs["step"] == capture_step:
            (work / "snapshot").mkdir(exist_ok=True)
            shutil.copyfile(work / "checkpoints/trial_64_resume.pth", work / "snapshot/trial_64_resume.pth")
        return result
    trainer.lm_checkpoint = save
    tok = AutoTokenizer.from_pretrained(REPO / "model")
    docs = TracedDocuments(str(ROOT / "data.jsonl"), tok, max_length=40)
    docs.visited = []
    sampler = utils.EpochBatchSampler(docs, 2, epoch=0, seed=42, checkpoint=previous)
    loader = DataLoader(docs, batch_sampler=sampler, num_workers=0)
    trainer.train_epoch(0, loader, sampler.start_step + len(loader), sampler.start_step)
    if dist.is_initialized():
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, docs.visited)
        return [idx for part in zip(*shards, strict=True) for idx in part]
    return docs.visited


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "single":
        (ROOT / "data.jsonl").write_text("".join(json.dumps({"text": f"公共示例第{i}行。"})+"\n" for i in range(N)), encoding="utf-8")
        full = train("single", capture_step=STEP)
        (ROOT / "solo-order.json").write_text(json.dumps(full))
        default_shards = [DistributedSampler(range(N), num_replicas=2, rank=r) for r in range(2)]
        old = [i for p in zip(*default_shards) for i in p]
        broken = full[:32] + old[32:]
        assert N - len(set(broken)) == 17
        print("Upstream permutations omit 17 distinct documents.")
    elif sys.argv[1] == "dual":
        dist.init_process_group("gloo")
        try:
            full = json.loads((ROOT / "solo-order.json").read_text())
            tail = train("one-to-two", snapshot="single")
            assert full[:32] + tail == full
            all_dual = train("dual", capture_step=STEP // 2)
            assert all_dual == full
            if dist.get_rank() == 0:
                print("One-to-two resume reproduced the complete 64-document order.")
        finally:
            dist.destroy_process_group()
    else:
        full = json.loads((ROOT / "solo-order.json").read_text())
        tail = train("two-to-one", snapshot="dual")
        assert full[:32] + tail == full
        print("Two-to-one resume reproduced the complete 64-document order.")


if __name__ == "__main__":
    main()
