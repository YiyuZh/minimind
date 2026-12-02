"""Check two-rank CPU training and compiled forward/backward on varying supervision shapes."""
from contextlib import nullcontext
import json
import inspect
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def small():
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    return MiniMindForCausalLM(MiniMindConfig(hidden_size=32, num_hidden_layers=1, vocab_size=40, intermediate_size=48,
                                            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32))


def rank_step(rank, tree, work, variant):
    sys.path.insert(0, str(tree))
    from trainer import train_distillation as tr
    import torch
    from torch import distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(work/(variant+"-rendezvous")).as_uri(), rank=rank, world_size=2)
    try:
        torch.manual_seed(123)
        student = small().train()
        teacher = small().eval()
        tr.model = torch.nn.parallel.DistributedDataParallel(student)
        tr.optimizer = torch.optim.SGD(tr.model.parameters(), lr=0.01)
        tr.scaler = torch.amp.GradScaler(enabled=False)
        tr.autocast_ctx = nullcontext()
        tr.args = SimpleNamespace(device="cpu", epochs=1, learning_rate=.01, warmup_ratio=0, grad_clip=1,
                                  accumulation_steps=1, log_interval=1, save_interval=100)
        tr.Logger = lambda msg: None
        tr.is_main_process = lambda: False
        x = torch.tensor([[1,7,2,4,3,2],[5,6,8,4,7,1]]) + rank
        empty = torch.full_like(x,-100)
        active = torch.tensor([[-100,-100,2,-100,3,-100],[-100,6,-100,4,-100,1]])
        loader = [(x,empty),(x,active)] if rank == 0 else [(x,active),(x,empty)]
        logs = []
        selected = {"supervised_logits":True} if variant=="after" and "supervised_logits" in inspect.signature(tr.train_epoch).parameters else {}
        tr.train_epoch(0,loader,len(loader),teacher,student.config,alpha=.5,temperature=1.5,wandb=SimpleNamespace(log=logs.append),**selected)
        torch.save(student.state_dict(),work/f"{variant}-{rank}.pt")
        (work/f"{variant}-{rank}.json").write_text(json.dumps(logs),encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main(root, sha):
    import datasets
    import torch
    root = root.resolve()
    torch.set_num_threads(1)
    out = root/"results"/"distill-projection"
    report = {"candidate":sha}
    with TemporaryDirectory(dir=out) as stage:
        work=Path(stage).resolve()
        weights = {}
        for variant, tree in (("before", root/"trees"/"baseline"), ("after",root/"trees"/("projection-"+sha[:8]))):
            torch.multiprocessing.spawn(rank_step, args=(tree,work,variant), nprocs=2, join=True)
            weights[variant] = torch.load(work/f"{variant}-0.pt", weights_only=True, map_location="cpu")
            peer = torch.load(work/f"{variant}-1.pt", weights_only=True, map_location="cpu")
            assert all(torch.equal(t,peer[k]) for k,t in weights[variant].items())
        maximum = max((weights["before"][k]-t).abs().max().item() for k,t in weights["after"].items())
        assert maximum < 2e-6
        report["gloo"] = {"ranks":2,"steps":2,"empty_rank_flips":True,"same_parameters_across_ranks":True,
                          "max_difference_from_upstream":maximum}
    sys.path.insert(0, str(root/"trees"/("projection-"+sha[:8])))
    import copy
    torch.manual_seed(5)
    eager=small()
    raw=copy.deepcopy(eager)
    compiled=torch.compile(raw,backend="aot_eager")
    x=torch.tensor([[1,2,3,4,7],[2,5,8,1,6]])
    errors=[]
    for indices in ([1,4,5,6],[],[8],list(range(10))):
        pos=torch.tensor(indices,dtype=torch.long)
        eager.zero_grad(set_to_none=True)
        compiled.zero_grad(set_to_none=True)
        a=eager(x,logit_indices=pos).logits
        b=compiled(x,logit_indices=pos).logits
        torch.testing.assert_close(a,b,atol=1e-6,rtol=2e-5)
        a.square().sum().backward()
        b.square().sum().backward()
        error=max((p.grad-q.grad).abs().max().item() for p,q in zip(eager.parameters(),raw.parameters()))
        assert error<1e-5,error
        errors.append(error)
    report["compile"]={"backend":"aot_eager","active_rows":[4,0,1,10],"max_gradient_errors":errors}
    (out/("runtime-"+sha[:8]+".json")).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
