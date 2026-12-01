"""Controlled retrieval and answer-token distillation on public, synthetic document pairs."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys


TRAIN = ("云杉", "白桦", "赤松", "紫藤", "蓝桥", "银杏", "青柳", "雪峰")
HOLDOUT = ("海棠", "石榴", "春溪", "南岭", "秋池", "北斗", "丹桂", "翠竹")


def bigrams(text):
    return {text[i:i+2] for i in range(len(text)-1)}


def build_cases(families, rotation=0):
    names = [family + suffix for family in families for suffix in ("北馆", "南馆")]
    passages = {name: name + "的取件柜编号是" + str(i % 10) + "。" for i, name in enumerate(names)}
    terms = {name: bigrams(doc) for name, doc in passages.items()}
    freq = Counter(term for ts in terms.values() for term in ts)
    cases, top1, top2 = [], 0, 0
    for i, family in enumerate(families):
        digits = ((3*i + 2 + 3*rotation) % 10, (3*i + 7 + 3*rotation) % 10)
        for suffix in ("北馆", "南馆"):
            target = family + suffix
            question = target + "的取件柜编号是多少？"
            query = bigrams(question)
            def score(name):
                return sum(math.log((len(names)+1)/(freq[t]+1)) for t in query & terms[name])
            retrieved = sorted(names, key=lambda name: (-score(name), name))[:2]
            top1 += retrieved[0] == target
            top2 += target in retrieved
            if target not in retrieved:
                continue
            for order in (retrieved, retrieved[::-1]):
                for world in (0, 1):
                    docs = [name + "的取件柜编号是" + str(digits[world if name == target else 1-world]) + "。" for name in order]
                    prompt = "资料：\n" + "\n".join(docs) + "\n问题：" + question + "\n答案："
                    top_doc = docs[order.index(retrieved[0])]
                    single = "资料：\n" + top_doc + "\n问题：" + question + "\n答案："
                    cases.append({"prompt":prompt, "single":single, "target":target, "order":order, "world":world,
                                  "digit":digits[world], "other":digits[1-world]})
    return cases, {"queries":len(names), "recall_at_1_count":top1, "recall_at_2_count":top2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--rotate-training-values", action="store_true")
    args = parser.parse_args()
    tree = args.root / "trees" / "baseline"
    sys.path.insert(0, str(tree))
    import datasets  # Load pyarrow before torch on Windows, as in MiniMind's trainer.
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.train_distillation import distillation_loss
    from transformers import AutoTokenizer
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(str(tree / "model"), local_files_only=True)
    train, train_rank = build_cases(TRAIN)
    round_size = len(train)
    if args.rotate_training_values:
        for epoch in range(1, 4):
            train.extend(build_cases(TRAIN, epoch)[0])
    test, test_rank = build_cases(HOLDOUT)
    assert {r["target"] for r in train}.isdisjoint(r["target"] for r in test)
    ids = {n:tok.encode(str(n), add_special_tokens=False) for n in range(10)}
    assert all(len(v)==1 for v in ids.values())
    for r in train+test:
        prefix = tok.encode(r["prompt"], add_special_tokens=False)
        assert tok.encode(r["prompt"]+str(r["digit"]), add_special_tokens=False) == prefix+ids[r["digit"]]
        r["input_ids"] = [tok.bos_token_id] + prefix
        r["single_ids"] = [tok.bos_token_id] + tok.encode(r["single"], add_special_tokens=False)
    dig = {n:t[0] for n,t in ids.items()}
    expected_sha = {
        "pretrain":"0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6",
        "full_sft":"5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
        "agent":"220637d2e8217f2a6dc6dbe705e649aaa316964fa91f0e3815888ffb16f6b320",
    }

    def load_model(name):
        path = args.root / "weights" / (name + "_768.pth")
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected_sha[name]
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        return model.to("cuda").eval()

    def forward(model, rows):
        width = max(len(r["input_ids"]) for r in rows)
        x = torch.tensor([r["input_ids"]+[tok.pad_token_id]*(width-len(r["input_ids"])) for r in rows], device="cuda")
        last = torch.tensor([len(r["input_ids"])-1 for r in rows], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).logits
        return logits[torch.arange(len(rows), device="cuda"), last].float()

    @torch.no_grad()
    def evaluate(model, context="both"):
        model.eval()
        details = []
        for offset in range(0,len(test),8):
            batch = test[offset:offset+8]
            inputs = batch
            if context == "none":
                inputs = [{"input_ids": [tok.bos_token_id] + tok.encode("问题：" + r["prompt"].split("问题：")[-1], add_special_tokens=False)}
                          for r in batch]
            if context == "first_hit":
                inputs = [{"input_ids":r["single_ids"]} for r in batch]
            logits = forward(model,inputs).cpu()
            for r, scores in zip(batch,logits):
                true, other = dig[r["digit"]], dig[r["other"]]
                details.append({"target":r["target"], "order":r["order"], "world":r["world"],
                                "expected":r["digit"], "alternative":r["other"],
                                "margin":(scores[true]-scores[other]).item(), "top1_id":scores.argmax().item(),
                                "top1_correct":scores.argmax().item()==true})
        paired = [details[i:i+2] for i in range(0,len(details),2)]
        assert all(a["order"]==b["order"] and a["target"]==b["target"] and a["expected"]==b["alternative"] for a,b in paired)
        return {"paired_both_correct":sum(all(x["margin"]>0 for x in p) for p in paired), "pairs":len(paired),
                "preferred_correct":sum(x["margin"]>0 for x in details), "top1_correct":sum(x["top1_correct"] for x in details),
                "settings":len(details), "per_setting":details}

    report = {"checkpoint_sha256":expected_sha, "train_families":TRAIN, "held_out_families":HOLDOUT,
              "train_retrieval":train_rank, "held_out_retrieval":test_rank, "training_steps":32, "batch":8,
              "lr":0.00002, "temperature":1.5, "student_start":"pretrain", "teacher":"full_sft",
              "rotate_training_values":args.rotate_training_values, "distinct_training_prompts":len({r["prompt"] for r in train}),
              "frozen":{}, "without_passages":{}, "first_hit_only":{}, "teacher_train":{}, "updates":{}}
    file_name = "retrieval-distill-rotated-values.json" if args.rotate_training_values else "retrieval-distill-scoped-teacher.json"
    dest = args.root / "results" / file_name
    def save():
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in expected_sha:
        model = load_model(name)
        report["frozen"][name] = evaluate(model)
        no_context = evaluate(model, context="none")
        report["without_passages"][name] = {k:v for k,v in no_context.items() if k!="per_setting"}
        one_doc = evaluate(model, context="first_hit")
        report["first_hit_only"][name] = {k:v for k,v in one_doc.items() if k!="per_setting"}
        assert no_context["paired_both_correct"] == 0
        if name=="full_sft":
            with torch.no_grad():
                targets = torch.tensor([dig[r["digit"]] for r in train],device="cuda")
                alternatives = torch.tensor([dig[r["other"]] for r in train],device="cuda")
                teacher = {}
                for view, rows in (("both",train),("first_hit",[{"input_ids":r["single_ids"]} for r in train])):
                    scores = torch.cat([forward(model,rows[i:i+8]).detach() for i in range(0,len(rows),8)])
                    teacher[view] = scores
                    m = scores[torch.arange(len(train)), targets] - scores[torch.arange(len(train)), alternatives]
                    report["teacher_train"][view] = {"preferred_correct":(m>0).sum().item(),
                                                      "pairs_both_correct":(m.view(-1,2)>0).all(1).sum().item(), "settings":len(train)}
        del model
        save()
    for seed in (17,42):
        for alpha,teacher_view in ((1.0,"both"),(0.5,"both"),(0.5,"first_hit")):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = load_model("pretrain").train()
            opt = torch.optim.AdamW(model.parameters(), lr=report["lr"])
            for epoch in range(4):
                base = epoch * round_size if args.rotate_training_values else 0
                perm = list(range(base, base + round_size))
                rng.shuffle(perm)
                for offset in range(0,len(perm),8):
                    indexes = perm[offset:offset+8]
                    batch = [train[i] for i in indexes]
                    scores = forward(model,batch)
                    labels = torch.tensor([dig[r["digit"]] for r in batch],device="cuda")
                    loss = F.cross_entropy(scores, labels)
                    if alpha < 1:
                        loss = alpha * loss + (1-alpha) * distillation_loss(scores, teacher[teacher_view][indexes], temperature=report["temperature"])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            result = evaluate(model)
            report["updates"][f"seed_{seed}_ce_weight_{alpha}_teacher_{teacher_view}"] = result
            save()
            print(seed,alpha,{k:v for k,v in result.items() if k!="per_setting"},flush=True)
            del model,opt,loss,scores


if __name__ == "__main__":
    main()
