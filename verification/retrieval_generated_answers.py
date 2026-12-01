"""Check forced-choice scores against greedy full answers for the same retrieved passages."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from retrieval_distill_probe import build_cases, HOLDOUT


def extract_number(text, target):
    # Only a bare first answer or a positive assignment to the entity in the question.
    prefix = re.match(r"^\s*([0-9])(?=$|[。.!！\s])", text)
    subject = re.compile(re.escape(target) + r"(?:的)?取件柜编号\s*(?:是|为|[：:])\s*[“\"]?([0-9])(?![0-9])")
    values = set(subject.findall(text))
    if prefix:
        values.add(prefix[1])
    return int(values.pop()) if len(values) == 1 else None


def main(root):
    tree = root / "trees" / "baseline"
    sys.path.insert(0, str(tree))
    import datasets
    import torch
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(str(tree/"model"), local_files_only=True)
    p = root / "weights" / "full_sft_768.pth"
    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    ds, rank = build_cases(HOLDOUT)
    d = {"checkpoint_sha256":sha,"rank":rank,"max_new_tokens":32,"source":"greedy, BFloat16 autocast",
         "cases":{}, "summary":{}}
    for mode in ("plain","chat"):
        rows = []
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
            for row in ds:
                if mode=="chat":
                    prompt=tok.apply_chat_template([{"role":"user", "content":row["prompt"].removesuffix("\n答案：")}],
                                                   tokenize=True,add_generation_prompt=True,open_thinking=False)
                else:
                    prompt=[tok.bos_token_id]+tok.encode(row["prompt"],add_special_tokens=False)
                ids=torch.tensor([prompt],device="cuda")
                full=model.generate(inputs=ids,max_new_tokens=32,do_sample=False,eos_token_id=tok.eos_token_id)
                actual=full[0,len(prompt):].tolist()
                reply=tok.decode(actual,skip_special_tokens=True)
                answer=extract_number(reply,row["target"])
                rows.append({"target":row["target"],"order":row["order"],"world":row["world"],"expected":row["digit"],
                             "first_token":tok.decode(actual[:1]),"reply":reply,"ended_eos":tok.eos_token_id in actual,
                             "parsed":answer,"matched":answer==row["digit"]})
        pairs=list(zip(rows[::2],rows[1::2]))
        d["cases"][mode]=rows
        d["summary"][mode]={"settings":len(rows),"eos":sum(x["ended_eos"] for x in rows),
                            "parsed":sum(x["parsed"] is not None for x in rows),"matched":sum(x["matched"] for x in rows),
                            "paired_both_correct":sum(a["matched"] and b["matched"] for a,b in pairs),
                            "target_first_both":sum(a["matched"] and b["matched"] for a,b in pairs if a["target"]==a["order"][0]),
                            "target_second_both":sum(a["matched"] and b["matched"] for a,b in pairs if a["target"]==a["order"][1]),
                            "first_tokens":dict(Counter(x["first_token"] for x in rows))}
        print(mode,d["summary"][mode],flush=True)
        (root/"results"/"retrieval-generated-answers.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
