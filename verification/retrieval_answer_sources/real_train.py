"""Fit matched CE and distillation arms with MiniMind's native train_epoch and dataset labels."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import zipfile

TRAINER = "7b6a6be0b44bcd5f3ec2dc30709c99502c46042f"
EVALUATOR = "c98a272779492a0f534093df92bfbafb2cc8ea16"
WEIGHTS = {"full_sft_768.pth": "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
           "full_sft_768_moe.pth": "a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1"}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def archive_tree(root, prefix, commit):
    name = prefix+"-"+commit[:8]
    tree = root/"trees"/name
    with zipfile.ZipFile(root/"sources"/(name+".zip")) as archive:
        assert archive.comment.decode() == commit
        assert all((tree/n).resolve().is_relative_to(tree.resolve()) for n in archive.namelist())
        if not tree.is_dir():
            archive.extractall(tree)
        for n in archive.namelist():
            if n in {"eval_llm.py","scripts/eval_retrieval.py","model/model_minimind.py","trainer/trainer_utils.py",
                     "trainer/train_distillation.py","model/tokenizer.json","model/tokenizer_config.json","dataset/lm_dataset.py"}:
                assert (tree/n).read_bytes().replace(b"\r\n",b"\n") == archive.read(n).replace(b"\r\n",b"\n")
    return tree


def prepare(study, tree, evaluator, plan):
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    from transformers import AutoTokenizer
    import torch

    spec = importlib.util.spec_from_file_location("native_eval", evaluator/"scripts/eval_retrieval.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    cases, digest = api.read_cases(study/"inputs/train.jsonl")
    assert digest == plan["files"]["train.jsonl"]
    tokenizer = AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True)
    dataset = SFTDataset.__new__(SFTDataset)
    dataset.tokenizer = tokenizer
    dataset.max_length = plan["fit"]["length"]
    dataset.bos_id = tokenizer.encode(tokenizer.bos_token+"assistant\n", add_special_tokens=False)
    dataset.eos_id = tokenizer.encode(tokenizer.eos_token+"\n", add_special_tokens=False)
    assert len(cases) == 384 and all(cases[i]["sufficiency_pair_id"] == cases[i+1]["sufficiency_pair_id"]
                                     for i in range(0,len(cases),2))
    inputs, labels = [], []
    max_length = 0
    for reverse in (False,True):
        for keep_think in (False,True):
            xs, ys = [], []
            for i, case in enumerate(cases):
                docs = case["passages"]
                names = {p["id"]: chr(65+k) for k,p in enumerate(docs)}
                visible = [dict(p,id=names[p["id"]]) for p in (docs[::-1] if reverse else docs)]
                sources = [names[s] for s in case["support_ids"] if s in names]
                assert len(docs) == 3 and bool(sources) == (i % 2 == 0)
                value = case["answers"][0] if sources else case["abstain"]
                text = json.dumps(dict(sources=sources,answer=value), ensure_ascii=False, separators=(",",":"))
                messages = api.make_messages(case, visible, api.CITATION_INSTRUCTION)
                original = dataset.create_chat_prompt(messages+[{"role":"assistant","content":text}])
                rendered = post_processing_chat(original, remove_empty_think=not keep_think)
                tail = tokenizer.eos_token+"\n"
                assert rendered.endswith(text+tail)
                if keep_think:
                    assert rendered[:-len(text+tail)] == tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, open_thinking=False)
                ids = tokenizer(rendered, add_special_tokens=False).input_ids
                gold = dataset.generate_labels(ids)
                active = [j for j,v in enumerate(gold) if v != -100]
                assert 0 < active[0] and active == list(range(active[0], len(ids)))
                assert all(gold[j] == ids[j] for j in active) and ids[-len(dataset.eos_id):] == dataset.eos_id
                assert len(ids) <= dataset.max_length, (case["id"],len(ids),dataset.max_length)
                max_length = max(max_length, len(ids))
                xs.append(ids)
                ys.append(gold)
            inputs.append(xs)
            labels.append(ys)
    width = min(dataset.max_length, math.ceil(max_length/8)*8)
    def pad(rows, value):
        return torch.tensor([[r+[value]*(width-len(r)) for r in variant] for variant in rows], dtype=torch.int16)
    x,y = pad(inputs,tokenizer.pad_token_id),pad(labels,-100)
    save(study/"layout.json",dict(rows=len(cases),variants=4,max_length=max_length,padded_length=width,
         tokens=int(y.ne(-100).sum()),input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
         label_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest()))
    return x,y


def batches(seed, epoch, n):
    import torch
    rng = random.Random(seed*10_000+epoch)
    blocks = list(range(n//2))
    rng.shuffle(blocks)
    seen = []
    for offset in range(0,len(blocks),2):
        indices = [2*b+i for b in blocks[offset:offset+2] for i in (0,1)]
        rng.shuffle(indices)
        # Every row is seen in each document order across the two epochs.
        variants = [2*((int.from_bytes(hashlib.sha256(f"{seed}/{i}".encode()).digest()[:1],"big")+epoch)%2)
                    + int(rng.random()<.2) for i in indices]
        seen.extend(indices)
        yield torch.tensor(variants),torch.tensor(indices)
    assert sorted(seen) == list(range(n))


@contextmanager
def working_directory(folder):
    previous = Path.cwd()
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


def fit(tag, arm, seed, moe, plan, study, tree, root, x, y, adapted):
    import psutil
    import torch
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer import train_distillation as native
    from trainer.trainer_utils import setup_seed

    cfg = plan["fit"]
    setup_seed(seed)
    output = study/"weights"/tag
    output.mkdir(parents=True,exist_ok=True)
    dense_weight = root/"weights/full_sft_768.pth"
    moe_weight = root/"weights/full_sft_768_moe.pth"
    def load(is_moe, path):
        config = MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=is_moe)
        model = MiniMindForCausalLM(config)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),strict=True)
        return model.to("cuda"),config
    student,config = load(moe,moe_weight if moe else dense_weight)
    teacher = None
    teacher_hash = None
    if arm.startswith("kd_"):
        weight = adapted if arm == "kd_adapted" else moe_weight
        teacher_hash = sha(weight)
        teacher,_ = load(True,weight)
    native.model = student.train()
    native.optimizer = torch.optim.AdamW(student.parameters(),lr=cfg["lr"])
    native.scaler = torch.amp.GradScaler("cuda",enabled=False)
    native.autocast_ctx = torch.autocast(device_type="cuda",dtype=torch.bfloat16)
    native.args = SimpleNamespace(device="cuda",epochs=cfg["epochs"],learning_rate=cfg["lr"],
                                  warmup_ratio=cfg["warmup_ratio"],accumulation_steps=1,grad_clip=1.0,
                                  log_interval=1,save_interval=cfg["updates"]+1,save_dir=str(output),save_weight="trial")
    trace, supervision = [], []
    input_hash,label_hash,order_hash = (hashlib.sha256() for _ in range(3))
    process = psutil.Process()
    max_rss = 0
    class Recorder:
        def log(self,values):
            row = {k:v for k,v in values.items() if k != "epoch_time"}
            assert all(math.isfinite(v) for v in row.values())
            row.update(step=len(trace)+1,labels=supervision[-1])
            trace.append(row)
    native.Logger = lambda _: None
    recorder = Recorder()
    def stream(epoch):
        for variants,indices in batches(seed,epoch,x.shape[1]):
            nonlocal max_rss
            bx,by = x[variants,indices],y[variants,indices]
            order_hash.update(bytes(variants.tolist())+indices.numpy().tobytes())
            input_hash.update(bx.numpy().tobytes())
            label_hash.update(by.numpy().tobytes())
            supervision.append(int(by[:,1:].ne(-100).sum()))
            max_rss = max(max_rss,process.memory_info().rss)
            yield bx.long(),by.long()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with working_directory(study/"native/work"):
        for epoch in range(cfg["epochs"]):
            n = x.shape[1]//cfg["batch_size"]
            native.train_epoch(epoch,stream(epoch),n,teacher,config,wandb=recorder,alpha=.5 if teacher else 1.,
                               temperature=cfg["temperature"],supervised_logits=True)
            print(tag,"epoch",epoch+1,"CE",round(trace[-1]["ce_loss"],4),flush=True)
    assert len(trace) == cfg["updates"] == len(supervision)
    if teacher is not None:
        assert any(row["distill_loss"]>0 for row in trace)
    weight = output/("trial_768_moe.pth" if moe else "trial_768.pth")
    tracefile = study/"traces"/(tag+".json")
    save(tracefile,trace)
    info = dict(arm=arm,seed=seed,moe=moe,updates=len(trace),effective_labels=sum(supervision),
        weight=sha(weight),teacher_sha256=teacher_hash,parameters=sum(p.numel() for p in student.parameters()),
        trace_sha256=sha(tracefile),input_sha256=input_hash.hexdigest(),label_sha256=label_hash.hexdigest(),
        batch_order_sha256=order_hash.hexdigest(),seconds=round(time.monotonic()-started,2),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_worker_rss_bytes=max_rss)
    native.model = native.optimizer = native.scaler = None
    return info


def main(root,study):
    tree = archive_tree(root,"projection",TRAINER)
    evaluator = archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tree))
    import datasets  # Load pyarrow before torch on Windows.
    import torch
    import transformers
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    planfile = study/"inputs/plan.json"
    plan = read(planfile)
    for n,h in plan["files"].items():
        assert sha(study/"inputs"/n) == h
    for n,h in WEIGHTS.items():
        assert sha(root/"weights"/n) == h
    x,y = prepare(study,tree,evaluator,plan)
    print("native layouts",read(study/"layout.json"),flush=True)
    (study/"traces").mkdir(exist_ok=True)
    record = study/"training.json"
    sig = dict(plan=sha(planfile),script=sha(Path(__file__)),layout=sha(study/"layout.json"),trainer=TRAINER,
               evaluator=EVALUATOR,torch=str(torch.__version__),transformers=transformers.__version__,
               cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),official_weights=WEIGHTS)
    matrix = read(record) if record.exists() else dict(signature=sig,runs={})
    assert matrix["signature"] == sig
    todo = [("adapted-teacher","ce",plan["teacher_seed"],True)]
    todo += [(f"{arm}-{seed}",arm,seed,False) for seed in plan["seeds"] for arm in ("ce","kd_official","kd_adapted")]
    for tag,arm,seed,moe in todo:
        if tag in matrix["runs"]:
            item = matrix["runs"][tag]
            assert sha(study/"traces"/(tag+".json")) == item["trace_sha256"]
            assert sha(study/"weights"/tag/("trial_768_moe.pth" if moe else "trial_768.pth")) == item["weight"]
            continue
        adapted = study/"weights/adapted-teacher/trial_768_moe.pth"
        if arm == "kd_adapted":
            assert sha(adapted) == matrix["runs"]["adapted-teacher"]["weight"]
        info = fit(tag,arm,seed,moe,plan,study,tree,root,x,y,adapted)
        matrix["runs"][tag] = info
        matched = [v for v in matrix["runs"].values() if not v["moe"] and v["seed"]==seed]
        assert len({(v["input_sha256"],v["label_sha256"],v["batch_order_sha256"],v["effective_labels"]) for v in matched}) <= 1
        save(record,matrix)
        print("trained",tag,info["weight"][:12],info["seconds"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print("ALL TEN NATIVE FITS COMPLETE",flush=True)


if __name__ == "__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
