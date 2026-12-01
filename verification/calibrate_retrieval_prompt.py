"""Factor instruction placement and the answer cue on a separate development set."""
import json
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unicodedata


def cases():
    rows=[]
    for label,name,other,field,x,y in (("box","清露站","竹影站","寄存柜号","4","9"),
                                        ("badge","铜雀园","玉兰园","通行牌颜色","金色","银色"),
                                        ("hours","山荫厅","望月厅","报到时间","08:20","13:25")):
        for i,(a,b) in enumerate(((x,y),(y,x))):
            rows.append({"id":f"{label}-{i}","pair_id":label,"question":f"{name}的{field}是什么？",
                         "support_ids":["record-a"],"answers":[a,a+"。",f"{name}的{field}是{a}。",f"{name}的{field}为{a}。"],
                         "passages":[{"id":"record-a","text":f"{name}的{field}是{a}。"},
                                     {"id":"record-b","text":f"{other}的{field}是{b}。"}]})
    rows += [
        {"id":"dev-multi","question":"周二的会议在哪个厅，几点开始？","support_ids":["rota","hours"],"answers":["甲厅，10:20","周二的会议在甲厅，10:20开始。"],
         "passages":[{"id":"rota","text":"周二使用甲厅，周三使用乙厅。"},{"id":"hours","text":"甲厅会议10:20开始，乙厅会议14:00开始。"}]},
        {"id":"dev-missing","question":"明霞园入园卡的颜色是什么？","support_ids":["mingxia"],"answers":["红色"],
         "passages":[{"id":"other","text":"苍梧园的入园卡是绿色。"}]},
        {"id":"dev-unknown","question":"这个场馆明年的开放日是哪天？","support_ids":[],"answers":[],
         "passages":[{"id":"note","text":"明年的开放日尚未公布。"}]}]
    return [dict(r,abstain="资料不足") for r in rows]


def main(root):
    tree=root/"trees"/"retrieval-final-e1483d12"
    sys.path.insert(0,str(tree))
    import datasets
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindForCausalLM,MiniMindConfig
    from scripts.eval_retrieval import evaluate
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    data=cases()
    d={"models":{},"dev_inputs":data,"budget":48,"decoding":"greedy, float16",
       "comparison":"Identical records, scoring and token budget. Cross user/system placement, presence of the final answer cue, and repeated versus single mention of the abstention literal. The single-mention variant replaces only the condition 资料不足时 with 无法确定时. Primary reading is exact on complete evidence and abstain after removal on the same case, then both orders' exact counts, then fewer length-limited generations."}
    output=root/"results"/"retrieval-prompt-calibration.json"
    for label,moe in (("dense",False),("moe",True)):
        model=MiniMindForCausalLM(MiniMindConfig(hidden_size=768,num_hidden_layers=8,use_moe=moe))
        weight=root/"weights"/("full_sft_768"+("_moe" if moe else "")+".pth")
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
        model.half().to("cuda").eval()
        d["models"][label]={}
        for placement,cue,single in product(("user","system"),(True,False),(False,True)):
            def respond(prompt):
                instruction,body=prompt.split("\n",1)
                if single:instruction=instruction.replace("资料不足时请回答", "无法确定时请回答")
                if not cue: body=body.removesuffix("\n答案：")
                msgs=([{"role":"system","content":instruction},{"role":"user","content":body}] if placement=="system" else
                      [{"role":"user","content":instruction+"\n"+body}])
                prefix=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,open_thinking=False)
                ids=tok(prefix,return_tensors="pt",truncation=False,add_special_tokens=False).to("cuda")
                output_ids=model.generate(inputs=ids.input_ids,attention_mask=ids.attention_mask,max_new_tokens=48,do_sample=False,
                                          repetition_penalty=1.0,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
                new=output_ids[0,ids.input_ids.shape[1]:].tolist()
                eos=bool(new and new[-1]==tok.eos_token_id)
                raw=tok.decode(new[:-1] if eos else new,skip_special_tokens=False)
                visible=raw.strip()
                if visible.startswith("<think>"):
                    _,closed,tail=visible.partition("</think>");visible=tail.strip() if closed else ""
                return {"raw":raw,"answer":unicodedata.normalize("NFC",visible),"finish":"eos" if eos else "length",
                        "input_tokens":ids.input_ids.shape[1],"output_tokens":len(new)}
            tag=placement+("_cue" if cue else "_no_cue")+("_single" if single else "_repeated")
            result=evaluate(data,2,respond)
            d["models"][label][tag]={"summary":result["summary"],
                "answers":[{"id":row["id"],"runs":{k:{"answer":v["answer"],"finish":v["finish"]} for k,v in row["runs"].items()}} for row in result["cases"]]}
            output.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
            print(label,tag,result["summary"]["answerable"],result["summary"]["generation"],flush=True)
        del model


if __name__=="__main__":
    main(Path(sys.argv[1]))
