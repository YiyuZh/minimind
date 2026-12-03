"""Partition actual supervised tokens by the serialized source list and answer spans."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

PREVIOUS = Path(__file__).resolve().parent.parent / "retrieval_answer_sources"
sys.path.insert(0, str(PREVIOUS))
from real_train import EVALUATOR, TRAINER, archive_tree, batches, read, save, sha


def categories(token_offsets, supervised, source_range, answer_range):
    counts = Counter()
    for i in supervised:
        left, right = token_offsets[i]
        if left < answer_range[1] and right > answer_range[0]:
            counts["answer"] += 1
        elif left < source_range[1] and right > source_range[0]:
            counts["source_list"] += 1
        else:
            counts["other"] += 1
    assert sum(counts.values()) == len(supervised) and counts["answer"] and counts["source_list"]
    return counts


def main(root, study):
    trainer = archive_tree(root, "projection", TRAINER)
    evaluator = archive_tree(root, "bound", EVALUATOR)
    sys.path.insert(0,str(trainer))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from dataset.lm_dataset import SFTDataset, post_processing_chat
    import importlib.util
    spec = importlib.util.spec_from_file_location("budget_eval", evaluator/"scripts/eval_retrieval.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    tok = AutoTokenizer.from_pretrained(str(trainer/"model"),local_files_only=True)
    ds = SFTDataset.__new__(SFTDataset)
    ds.tokenizer = tok
    ds.max_length = 340
    ds.bos_id = tok.encode(tok.bos_token+"assistant\n",add_special_tokens=False)
    ds.eos_id = tok.encode(tok.eos_token+"\n",add_special_tokens=False)
    fits = read(study/"training.json")
    outcome = {}
    for method in ("leading","query"):
        directory = study/"inputs"/method
        cases,_ = api.read_cases(directory/"train.jsonl")
        spans,_ = api.read_cases(directory/"train-grounded.jsonl")
        annotations = []
        active_hash = hashlib.sha256()
        for reverse in (False,True):
            for keep_think in (False,True):
                variant = []
                for case,span_case in zip(cases,spans,strict=True):
                    docs=case["passages"]
                    names={p["id"]:chr(65+i) for i,p in enumerate(docs)}
                    items=[dict(p,id=names[p["id"]]) for p in (docs[::-1] if reverse else docs)]
                    sources=[names[i] for i in case["support_ids"] if i in names]
                    answer=case["answers"][0] if sources else case["abstain"]
                    footer=json.dumps(dict(sources=sources,answer=answer),ensure_ascii=False,separators=(",",":"))
                    rendered=post_processing_chat(ds.create_chat_prompt(api.make_messages(case,items,api.CITATION_INSTRUCTION)
                             +[{"role":"assistant","content":footer}]),remove_empty_think=not keep_think)
                    ending=footer+tok.eos_token+"\n"
                    assert rendered.endswith(ending)
                    start=len(rendered)-len(ending)
                    source_start=start+len('{"sources":')
                    source_text=json.dumps(sources,separators=(",",":"))
                    source_end=source_start+len(source_text)
                    answer_start=source_end+len(',"answer":"')
                    answer_text=json.dumps(answer,ensure_ascii=False)[1:-1]
                    answer_end=answer_start+len(answer_text)
                    assert rendered[source_start:source_end]==source_text and rendered[answer_start:answer_end]==answer_text
                    enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
                    targets=ds.generate_labels(enc.input_ids)
                    supervised=[i for i,y in enumerate(targets) if y!=-100]
                    arr=torch.tensor([targets[i] for i in supervised],dtype=torch.int16).numpy().tobytes()
                    active_hash.update(len(arr).to_bytes(4,"little")+arr)
                    values=categories(enc.offset_mapping,supervised,(source_start,source_end),(answer_start,answer_end))
                    shown={p["id"] for p in docs}
                    visible=bool(sources) and any(set(group)<=shown for group in span_case["answer_support_sets"][answer])
                    kind="positive_covered" if visible else "positive_cropped" if sources else "alternate_refusal"
                    variant.append({kind+"_"+k:v for k,v in values.items()})
                annotations.append(variant)
        assert active_hash.hexdigest()==fits["layouts"][method]["active_sequence_sha256"]
        outcome[method]={}
        for seed in (42,73,107):
            total=Counter()
            for epoch in range(2):
                for variants,idxs in batches(seed,epoch,len(cases)):
                    for v,j in zip(variants.tolist(),idxs.tolist(),strict=True):
                        total.update(annotations[v][j])
            expected=fits["runs"][f"{method}-ce-{seed}"]["effective_labels"]
            assert sum(total.values())==expected
            outcome[method][str(seed)]={"effective_labels":expected,**total}
    save(study/"supervision-mix.json",{"training_sha256":sha(study/"training.json"),"script":sha(Path(__file__)),
         "definitions":"Count active native labels across the actual two-epoch seed-specific batches. A token which overlaps serialized answer content is counted as answer. A remaining token touching the source list is counted as source_list (including empty brackets). Other includes JSON fields, turn markers and thinking tokens. Coverage refers to the primary DRCD occurrence in the named displayed excerpt.", "by_window":outcome})
    print(json.dumps(outcome),flush=True)


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
