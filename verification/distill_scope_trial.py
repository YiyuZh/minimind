"""Replay MiniMind's native distillation trainer while varying only the positions used for KL."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def with_visible_labels(base):
    class GoldAnswerDataset(base):
        def __getitem__(self, index):
            import torch
            tokens, labels = super().__getitem__(index)
            sample = self.samples[index]["conversations"]
            assert len([m for m in sample if m["role"] == "assistant"]) == 1
            answer = self.tokenizer.encode(sample[-1]["content"], add_special_tokens=False)
            suffix = answer + [self.tokenizer.eos_token_id]
            supervised = labels.tolist()
            starts = [i for i in range(1, len(supervised)-len(suffix)+1) if supervised[i:i+len(suffix)] == suffix]
            assert len(starts) == 1 and answer
            visible = torch.zeros_like(labels, dtype=torch.bool)
            visible[starts[0]:starts[0]+len(answer)] = True
            assert torch.all(labels[visible] >= 0)
            return tokens, labels, visible
    return GoldAnswerDataset


def scope_kl(native, student, teacher, visible, temperature):
    """All-position and visible-position terms use the original CE mask and native KL function."""
    import torch
    mode = os.environ["SCOPE_ARM"]
    full = native(student, teacher, temperature=temperature)
    n_all, n_vis = student.shape[0], int(visible.sum())
    assert n_all >= n_vis > 0
    if mode in ("visible", "visible_sum"):
        selected = native(student[visible], teacher[visible], temperature=temperature)
        used = selected if mode == "visible" else selected * (n_vis/n_all)
    else:
        used = full * (n_vis/n_all) if mode == "all_scaled" else full
    with torch.no_grad():
        vis = native(student[visible].detach(), teacher[visible], temperature=temperature)
        structure = native(student[~visible].detach(), teacher[~visible], temperature=temperature)
        reconstructed = (vis * n_vis + structure * (n_all-n_vis))/n_all
        torch.testing.assert_close(reconstructed, full.detach(), atol=2e-5, rtol=2e-4)
        with Path(os.environ["SCOPE_TRACE"]).open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(dict(all=n_all, visible=n_vis, kl_all=full.item(), kl_visible=vis.item(),
                                        kl_structure=structure.item(), kl_used=used.item()))+"\n")
    return used


def instrument(tree):
    path = tree/"trainer"/"train_distillation.py"
    original = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha1(b"blob "+str(len(original)).encode()+b"\0"+original).hexdigest() == "b013fdddaba80b584f60400b4f2070752bd74c59"
    source = original.decode()
    def change(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    change("from dataset.lm_dataset import SFTDataset", "from dataset.lm_dataset import SFTDataset\nfrom distill_scope_trial import with_visible_labels, scope_kl\nSFTDataset = with_visible_labels(SFTDataset)")
    change("for step, (input_ids, labels) in enumerate", "for step, (input_ids, labels, visible_labels) in enumerate")
    change("distill_loss = distillation_loss(\n", "distill_loss = scope_kl(distillation_loss,\n")
    change("                temperature=temperature\n", "                visible_labels[:, 1:].to(args.device)[loss_mask.bool()], temperature=temperature\n")
    change("setup_seed(42 + (dist.get_rank()", 'setup_seed(int(os.environ["SCOPE_NATIVE_SEED"]) + (dist.get_rank()')
    change("setup_seed(42 + epoch)", 'setup_seed(int(os.environ["SCOPE_NATIVE_SEED"]) + epoch)')
    dst = tree/"trainer"/"train_scope_trial.py"
    dst.write_text(source, encoding="utf-8", newline="\n")
    compile(source, str(dst), "exec")


def run(root):
    root = root.resolve()
    inputs, previous = root/"validation-inputs", root/"results"/"retrieval-checkpoints"
    plan = read(inputs/"scope-plan.json")
    old = read(previous/"native-trial.json")
    transfer = inputs/"scope-transfer.jsonl"
    assert sha(transfer) == plan["holdout_sha256"]
    for name, want in old["manifest"]["files"].items():
        assert sha(inputs/name) == want
    study = root/"results"/"distillation-scope-deterministic"
    study.mkdir(exist_ok=True)
    tree = root/"trees"/"distillation-scope-deterministic"
    tree.mkdir(exist_ok=True)
    ref = plan["evaluator"]
    previous_eval = root/"results"/("retrieval-final-"+ref[:8])
    with ZipFile(root/"sources"/("retrieval-"+ref[:8]+".zip")) as archive:
        assert archive.comment.decode() == ref
        assert all((tree/item.filename).resolve().is_relative_to(tree) for item in archive.infolist())
        archive.extractall(tree)
    instrument(tree)
    shared_models = root/"weights"
    for folder in (tree/"out", study/"weights"):
        folder.mkdir(exist_ok=True)
    for name in ("full_sft_768.pth", "full_sft_768_moe.pth"):
        src = shared_models/name
        assert sha(src) == old["official_weight_sha256"][name]
        target = tree/"out"/name
        if not target.exists():
            os.link(src, target)
        assert target.samefile(src)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tree, inputs))), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    progress = study/"matrix.json"
    output = read(progress) if progress.exists() else {"plan": plan, "runs": {}}
    assert output["plan"] == plan

    def save():
        tmp = study/"matrix-writing.tmp"
        tmp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(progress)

    def child(label, argv, cwd, extra=None):
        log = study/(label+".log")
        with log.open("w", encoding="utf-8") as stream:
            p = subprocess.run([sys.executable, "-u", *map(str, argv)], cwd=cwd, env={**env, **(extra or {})},
                               stdout=stream, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8", errors="replace")
        if p.returncode:
            raise RuntimeError(label+"\n"+text[-3200:])
        return text

    # Finish training first so the two evaluation sets never feed back into training decisions.
    for order, seed in plan["seeds"]:
        for arm in plan["arms"]:
            key = f"o{order}_s{seed}_{arm}"
            rec = output["runs"].setdefault(key, {})
            target = study/"weights"/(key+"_768.pth")
            reference = f"retrieval_{'kd' if arm=='all' else 'ce'}_{order}"
            if "weight_sha256" in rec:
                assert target.is_file() and sha(target) == rec["weight_sha256"]
                continue
            if "weight_sha256" not in rec:
                trace = study/(key+"-tokens.jsonl")
                trace.write_text("", encoding="utf-8")
                cmd = [inputs/"distill_scope_trial.py", "deterministic", "train_scope_trial.py", "--from_student_weight", "full_sft", "--from_teacher_weight", "full_sft",
                       "--student_use_moe", 0, "--teacher_use_moe", 1, "--device", "cuda", "--dtype", "bfloat16",
                       "--epochs", 1, "--batch_size", 5, "--accumulation_steps", 1, "--max_seq_len", 160,
                       "--learning_rate", "0.00002", "--alpha", "1.0" if arm == "ce" else "0.5", "--temperature", 1.5,
                       "--num_workers", 0, "--from_resume", 0, "--log_interval", 8, "--save_interval", 1000,
                       "--save_weight", "scope_trial", "--save_dir", study/"weights",
                       "--data_path", inputs/f"retrieval-train-order-{order}.jsonl"]
                log = child(key+"-train", cmd, tree/"trainer",
                            {"SCOPE_ARM": arm, "SCOPE_NATIVE_SEED": str(seed), "SCOPE_TRACE":str(trace)})
                assert "(32/32), loss:" in log
                (study/"weights"/"scope_trial_768.pth").replace(target)
                tok = [json.loads(x) for x in trace.read_text(encoding="utf-8").splitlines()]
                assert len(tok) == 32 and sum(x["visible"] for x in tok) == 272
                rec.update(source="native training with measured KL positions", trace=tok)
                if (order, seed, arm) == (42,42,"all"):
                    import torch
                    native_cmd = cmd.copy()
                    native_cmd[2] = "train_distillation.py"
                    child("unmodified_native_s42", native_cmd, tree/"trainer")
                    native_file = study/"weights"/"native_reference_768.pth"
                    (study/"weights"/"scope_trial_768.pth").replace(native_file)
                    a, b = (torch.load(x, map_location="cpu", weights_only=True) for x in (target, native_file))
                    assert a.keys() == b.keys()
                    delta = max((a[k].float()-b[k].float()).abs().max().item() for k in a)
                    rec["max_difference_from_native_all_weight"] = delta
                    assert delta == 0, delta
                    del a, b
            rec["weight_sha256"] = sha(target)
            save()
            print("trained", key, rec["source"], flush=True)
    for dataset, path in (("transfer", transfer), ("previous", inputs/"retrieval-holdout.jsonl")):
        for order, seed in plan["seeds"]:
            for arm in plan["arms"]:
                key = f"o{order}_s{seed}_{arm}"
                rec = output["runs"][key]
                if dataset in rec:
                    continue
                name = key+"-"+dataset
                dst = study/(name+".json")
                child(name, ["eval_llm.py","--save_dir",study/"weights","--weight",key,"--device","cuda","--retrieval_prompt","chat",
                             "--retrieval_eval",path,dst,"--retrieval_k",2,"--max_new_tokens",48], tree)
                report = read(dst)
                assert report["settings"]["cases_sha256"] == sha(path)
                s = report["summary"]
                assert s["retrieval"]["complete_cases"] == (40 if dataset == "transfer" else 28)
                assert s["changed_answers"]["eligible_pairs"] == (20 if dataset == "transfer" else 12)
                rec[dataset] = s
                save()
                a = s["answerable"]
                print(name, a["ranked_exact"], a["ranked_abstained"], a["ranked_exact_and_abstained_after_removal"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "deterministic":
        import datasets
        import runpy
        import torch
        torch.use_deterministic_algorithms(True)
        sys.argv = sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        run(Path(sys.argv[1]))
