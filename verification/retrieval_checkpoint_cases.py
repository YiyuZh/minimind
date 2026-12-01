"""Create document-disjoint training and evaluation inputs for MiniMind's native trainers."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random


TRAIN = ("青桉", "银枫", "白鹭", "雪松", "云荷", "琥珀", "杉溪", "墨竹")
TEST = ("雁汀", "枫泉", "竹洲", "沙湾")
FIELDS = {
    "locker": ("取件柜编号", ("2", "7", "3", "8", "4", "9", "1", "6")),
    "colour": ("领取凭条的颜色", ("蓝色", "橙色", "绿色", "紫色", "红色", "黄色", "白色", "灰色")),
    "time": ("周六开门时间", ("09:30", "14:20", "08:15", "13:45", "10:25", "15:40", "07:50", "12:35")),
}


def write_rows(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def accepted(name, field, value):
    return [value, value + "。", f"{name}的{field}是{value}。", f"{name}的{field}为{value}。"]


def training_rows():
    examples = []
    for i, family in enumerate(TRAIN):
        for side, suffix in enumerate(("北馆", "南馆")):
            target = family + suffix
            other = family + ("南馆" if side == 0 else "北馆")
            for field_index, kind in enumerate(("locker", "colour")):
                field, values = FIELDS[kind]
                for world in (0, 1):
                    a, b = values[(2*i + world) % 8], values[(2*i + 1-world) % 8]
                    target_doc = f"{target}的{field}是{a}。"
                    distractor = f"{other}的{field}是{b}。"
                    question = f"查一下{target}的{field}，给出登记值。"
                    variants = [([target_doc,distractor],a), ([distractor,target_doc],a)]
                    if (world + side + field_index) % 2 == 0:
                        variants.append(([distractor],"资料不足"))
                    for docs, answer in variants:
                        user = "参考记录\n" + "\n".join(docs) + "\n" + question
                        examples.append({"conversations":[
                            {"role":"system", "content":"按照所给记录只回答所问对象的值。记录不够时回答资料不足。"},
                            {"role":"user", "content":user}, {"role":"assistant", "content":answer}]})
    return examples


def lexical_rank(question, passages):
    def terms(text):
        return {text[i:i+2] for i in range(len(text)-1)}
    query = terms(question)
    return sorted(passages, key=lambda p: (-len(query & terms(p["text"])), p["id"]))


def paired_cases():
    rows = []
    for kind, (field, values) in FIELDS.items():
        names = [f + s for f in TEST for s in ("北馆","南馆")]
        def document(j, value):
            return {"id":f"doc-{j}", "text":f"{names[j]}的{field}是{value}。"}
        base = [document(j,values[j]) for j in range(len(names))]
        for i, _ in enumerate(TEST):
            target = 2*i + i % 2
            question = f"按资料登记，{names[target]}的{field}是什么？"
            initial = lexical_rank(question,base)
            assert initial[0]["id"] == base[target]["id"]
            neighbor = int(initial[1]["id"].split("-")[1])
            pair_id = f"{kind}-{i}"
            for world in range(2):
                a, b = values[(2*i+world)%8], values[(2*i+1-world)%8]
                docs = base.copy()
                docs[target], docs[neighbor] = document(target,a), document(neighbor,b)
                ranked = lexical_rank(question, docs)
                assert [x["id"] for x in ranked] == [x["id"] for x in initial]
                rows.append({"id":f"{pair_id}-{world}", "pair_id":pair_id, "question":question,
                             "support_ids":[base[target]["id"]], "answers":accepted(names[target],field,a),
                             "passages":ranked})
    return rows


def public_defaults(tree):
    scripts = {"pre":"train_pretrain", "sft":"train_full_sft", "dist":"train_distillation", "grpo":"train_grpo"}
    opts = {}
    for label, script in scripts.items():
        source = tree / "trainer" / (script+".py")
        values = {}
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=="add_argument" and node.args):
                continue
            flag = node.args[0]
            default = next((kw.value for kw in node.keywords if kw.arg=="default"),None)
            if isinstance(flag,ast.Constant) and isinstance(default,ast.Constant):
                values[flag.value] = (str(default.value),node.lineno)
        opts[label] = values

    def doc(label,flag):
        val,line = opts[label][flag]
        name=scripts[label]+".py"
        return {"id":label+'-'+flag[2:], "text":f"脚本 {name} 的命令行参数 {flag} 默认值为 {val}。"}

    pre, sft = doc("pre","--accumulation_steps"),doc("sft","--accumulation_steps")
    dist, context = doc("dist","--temperature"),doc("sft","--max_seq_len")
    window, samples = doc("pre","--max_seq_len"),doc("grpo","--num_generations")
    mixed = "train_pretrain.py 和 train_full_sft.py 默认各累积多少步？按这个顺序只答两个数，用 / 分隔。"
    rows = []
    def add(i,q,docs,required,answers):
        rows.append(dict(id="public-"+i,question=q,passages=docs,support_ids=[x["id"] for x in required],answers=answers))
    add("accum","train_pretrain.py 的梯度累积步数默认是多少？只答数字。",[pre,sft],[pre],[opts["pre"]["--accumulation_steps"][0],"8。"])
    add("window","全参数 SFT 脚本的 max_seq_len 默认是多少？只答数字。",[context,window],[context],[opts["sft"]["--max_seq_len"][0],"768。"])
    add("temperature","train_distillation.py 的蒸馏温度默认是多少？只答数字。",[dist,samples],[dist],[opts["dist"]["--temperature"][0],"1.5。"])
    add("combined",mixed,[pre,sft,samples],[pre,sft],["8/1","8 / 1"])
    add("partial",mixed,[pre,samples,sft],[pre,sft],["8/1","8 / 1"])
    add("outside","GRPO 默认每个提示采样多少个回答？只答数字。",[window,context],[samples],[opts["grpo"]["--num_generations"][0],"6。"])
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tree",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    train=training_rows()
    test=paired_cases()+public_defaults(args.tree)
    assert len(train)==160 and len(test)==30
    assert all(name not in str(train) for name in TEST)
    assert all(name not in str(test) for name in TRAIN)
    manifest={"training_rows":len(train),"test_rows":len(test),"training_families":TRAIN,"holdout_families":TEST,
              "alpha":[1.0,0.5],"epochs":1,"batch_size":5,"max_seq_len":160,"learning_rate":0.00002,
              "temperature":1.5,"student":"full_sft_768.pth","teacher":"full_sft_768_moe.pth","files":{}}
    for seed in (17,42):
        path=args.output/f"retrieval-train-order-{seed}.jsonl"
        rows=train.copy()
        random.Random(seed).shuffle(rows)
        manifest["files"][path.name]=write_rows(path,rows)
    path=args.output/"retrieval-holdout.jsonl"
    manifest["files"][path.name]=write_rows(path,test)
    (args.output/"checkpoint-trial-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(manifest)


if __name__=="__main__":
    main()
