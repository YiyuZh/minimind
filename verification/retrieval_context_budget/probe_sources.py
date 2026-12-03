"""Locate source-label selection and answer copying errors under the same ranked passages."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

PREVIOUS = Path(__file__).resolve().parent.parent / "retrieval_answer_sources"
sys.path.insert(0, str(PREVIOUS))
from real_train import EVALUATOR, WEIGHTS, archive_tree, read, save, sha

LABELS = "ABC"


def first_difference(sequences):
    return next(i for i, values in enumerate(zip(*sequences)) if len(set(values)) > 1)


def encode_layout(tok, tree, study):
    sys.path.insert(0, str(tree))
    from scripts.eval_retrieval import make_messages, CITATION_INSTRUCTION
    src = study / "inputs"
    cases = [c for c in map(json.loads, (src/"combined.jsonl").read_bytes().splitlines()) if c["id"].endswith("-yes")]
    labels = read(src/"labels.json")
    reference = read(study/"raw/released-dense.json")
    records, conditions = [], []
    for case in cases:
        meta = labels[case["id"]]
        docs = case["passages"]
        target_rank = [p["id"] for p in docs].index(meta["source"])
        value = meta["primary"]
        for order, rotation in itertools.product(("ranked","reversed"), range(3)):
            names = [LABELS[(rank + rotation) % 3] for rank in range(3)]
            visible = [{"id":name, "text":p["text"]} for name,p in zip(names,docs,strict=True)]
            if order == "reversed":
                visible.reverse()
            prompt = tok.apply_chat_template(make_messages(case,visible,CITATION_INSTRUCTION), tokenize=False,
                                             add_generation_prompt=True, open_thinking=False)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            if rotation == 0:
                assert digest == reference[case["id"]][order]["prompt_sha256"]
            candidates = []
            for label in LABELS:
                prefix = '{"sources":["' + label + '"],"answer":"'
                payload = json.dumps(value, ensure_ascii=False)[1:-1]
                text = prompt + prefix + payload + '"}'
                start, end = len(prompt+prefix), len(prompt+prefix+payload)
                enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                positions = [i for i,(lo,hi) in enumerate(enc.offset_mapping) if lo < end and hi > start]
                assert positions and positions[0] > 0 and positions == list(range(positions[0], positions[-1] + 1))
                candidates.append((enc.input_ids, positions))
            boundary = first_difference([ids for ids,_ in candidates])
            choice_ids = [ids[boundary] for ids,_ in candidates]
            assert len(set(choice_ids)) == 3
            target_sequences = {tuple(ids[j] for j in pos) for ids,pos in candidates}
            assert len(target_sequences)==1 and boundary < candidates[0][1][0]
            block = {"case":case["id"], "order":order, "rotation":rotation, "gold_label":names[target_rank],
                     "gold_rank":target_rank+1, "visible":meta["primary_anchored"], "prompt_sha256":digest,
                     "gold_answer_tokens":len(next(iter(target_sequences)))}
            condition = len(conditions)
            conditions.append(block)
            for label,(ids,pos) in zip(LABELS,candidates,strict=True):
                records.append((condition,label,ids,pos,boundary,choice_ids))
    assert len(conditions)==576 and len(records)==1728
    return records, conditions


def run_model(model, records, conditions, torch, pad_id):
    import torch.nn.functional as F
    output = [dict(item) for item in conditions]
    # Keep all three source alternatives for a prompt together in each batch.
    for offset in range(0,len(records),6):
        batch = records[offset:offset+6]
        width = max(len(r[2]) for r in batch)
        x = torch.full((len(batch),width),pad_id,dtype=torch.long,device="cuda")
        mask = torch.zeros_like(x)
        for i,(_,_,ids,_,_,_) in enumerate(batch):
            x[i,:len(ids)] = torch.as_tensor(ids,device="cuda")
            mask[i,:len(ids)] = 1
        logits = model(x,attention_mask=mask,use_cache=False).logits
        bindex, positions, targets = [], [], []
        for i,(_,_,ids,pos,_,_) in enumerate(batch):
            bindex.extend([i] * len(pos))
            positions.extend(j-1 for j in pos)
            targets.extend(ids[j] for j in pos)
        losses = F.cross_entropy(logits[bindex,positions].float(),torch.as_tensor(targets,device="cuda"),reduction="none").tolist()
        cursor=0
        for i,(number,label,_,pos,boundary,choices) in enumerate(batch):
            out=output[number]
            if label=="A":
                out["label_logits"] = [float(t) for t in logits[i,boundary-1,choices].tolist()]
            out.setdefault("answer_nll",{})[label] = sum(losses[cursor:cursor+len(pos)])/len(pos)
            cursor+=len(pos)
        assert cursor==len(losses)
    return output


def main(root,study):
    tree=archive_tree(root,"bound",EVALUATOR)
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    records,conditions=encode_layout(tok,tree,study)
    native=read(study/"evaluation.json")["models"]
    assert len(native)==17
    dest=study/"probe"; dest.mkdir(exist_ok=True)
    config=Path(__file__).with_name("probe-plan.json")
    signature={"plan":sha(config),"script":sha(Path(__file__)),"native":sha(study/"evaluation.json"),"evaluator":EVALUATOR,
               "torch":str(torch.__version__),"conditions":len(conditions),"variants_per_model":len(records)}
    ledger=dest/"receipts.json"
    receipt=read(ledger) if ledger.exists() else {"signature":signature,"models":{}}
    assert receipt["signature"]==signature
    for tag,item in native.items():
        output=dest/(tag+".json")
        if tag in receipt["models"]:
            assert sha(output)==receipt["models"][tag]["sha256"]
            continue
        moe=tag=="released-moe"
        if tag.startswith("released-"):
            weight=root/"weights"/("full_sft_768_moe.pth" if moe else "full_sft_768.pth")
        elif tag.startswith("previous-"):
            weight=root/"results/retrieval-answer-sources/weights"/tag.removeprefix("previous-")/"trial_768.pth"
        else:
            weight=study/tag.split("-",1)[0]/"weights"/tag/"trial_768.pth"
        assert sha(weight)==item["weight"]
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=moe))
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
        model=model.eval().half().to("cuda")
        start=time.monotonic()
        with torch.inference_mode():
            result=run_model(model,records,conditions,torch,tok.pad_token_id)
        assert all(math.isfinite(v) for row in result for v in row["label_logits"] + list(row["answer_nll"].values()))
        save(output,result)
        receipt["models"][tag]={"weight":item["weight"],"sha256":sha(output),"seconds":round(time.monotonic()-start,2)}
        save(ledger,receipt)
        print("source probe",tag,receipt["models"][tag]["seconds"],flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    main(*(Path(v).resolve() for v in sys.argv[1:3]))
