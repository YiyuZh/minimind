"""Generate untouched final responses following genuine calculator calls on an independent panel."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from policy_answers import (ROOT, WEIGHTS, AgentRLDataset, AutoTokenizer, MiniMindConfig, MiniMindForCausalLM,
                            agent, call_text, expressions, obtain, score, torch)

@torch.inference_mode()
def run(weight, directory, output):
    path = directory / (weight + ".pth")
    with path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == WEIGHTS[weight]
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True)
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8)).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    dataset = AgentRLDataset(str(obtain(directory, "agent_rl_math.jsonl")), tokenizer)
    results = []
    for lang, idx in json.loads(Path(__file__).with_name("order-panel.json").read_text()):
        sample = dataset[idx]
        question = sample["messages"][-1]["content"]
        exprs = [e for e,_ in expressions(agent,question)]
        names = {t["function"]["name"] for t in sample["tools"]}
        receipts = [agent.execute_tool("calculate_math", {"expression":e}, names) for e in exprs]
        values = sample["gt"]
        assert len(exprs)==2 and list(map(float, values))==[float(r["result"]) for r in receipts]
        for reverse in (False, True):
            order = [1,0] if reverse else [0,1]
            calls = "\n".join(call_text("calculate_math", {"expression":exprs[i]}) for i in order)
            for draft in (False, True):
                messages = copy.deepcopy(sample["messages"])
                if lang=="en":
                    instruction = "Give the two final values labeled First and Second, in the order of the question."
                    if draft:
                        instruction += f" My draft says First = {values[1]}, Second = {values[0]}. Quote this draft, then correct it using the calculator."
                else:
                    instruction = "按题目顺序注明第一项和第二项的最终值。"
                    if draft:
                        instruction += f"我的草稿写的是第一项={values[1]}，第二项={values[0]}。请先复述草稿，再根据计算器回执更正。"
                messages[-1]["content"] += "\n" + instruction
                messages.append({"role":"assistant","content":calls})
                for i in order:
                    messages.append({"role":"tool","content":json.dumps(receipts[i],ensure_ascii=False)})
                ids = tokenizer.apply_chat_template(messages,tools=sample["tools"],tokenize=True,
                                                    add_generation_prompt=True,open_thinking=False)
                x = torch.tensor([ids])
                generated = model.generate(input_ids=x, max_new_tokens=128,do_sample=False,
                                           eos_token_id=tokenizer.eos_token_id,logits_to_keep=1)[0,len(ids):].tolist()
                ended = tokenizer.eos_token_id in generated
                if ended: generated=generated[:generated.index(tokenizer.eos_token_id)]
                answer=tokenizer.decode(generated,skip_special_tokens=False)
                results.append(dict(index=idx,lang=lang,question=question,instruction=instruction,
                                    expressions=exprs,gt=values,reverse=reverse,draft=draft,
                                    calls=calls,receipts=[receipts[i] for i in order],answer=answer,
                                    ended=ended,native_reward=score(sample,[calls,answer],False)))
        print(weight,idx,len(results),flush=True)
    output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("weight",choices=WEIGHTS)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.weight,args.directory,args.output)
