"""Freeze matched factual documents for native pretraining and unseen cloze panels."""
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

from sufficiency_plan import TRAIN, HELD, encode, save, sha

ARMS=("repeat_record","equal_values","competing_values")
PRE_SEEDS=(19,47,83)
TEST="鹤浦 绮洲 雨塘 碧屿 棋棠 砚滩 素岭 墨溪".split()
ATTR={"locker":("取件柜号",("2","4","7","9"),("1","3","6","8")),
      "colour":("凭条颜色",("红色","蓝色","绿色","黄色"),("橙色","紫色","白色","灰色")),
      "time":("开门时间",("08:20","10:45","13:30","16:15"),("07:10","11:35","14:50","18:25")),
      "letter":("登记组别",("F","J","P","T"),("B","D","H","K"))}
PRETRAIN="3e1580580531bfecaaeddff42010f1661cdf8f0e"
WEIGHT="0191958e7a96ef7cd1e443d379dc2ebea90cfea72cc4450fbcb4a7b87ff945f6"


def variants(i,kind,split,vocabulary,style,arm):
    field,seen,novel=ATTR[kind];values=seen if vocabulary=="seen" else novel
    j=list(ATTR).index(kind);stem=(TRAIN if split=="train" else TEST)[i]
    names=[stem+"东馆",stem+"西馆"]
    options=(values[(i+j)%4],values[(i+j+1+i%2)%4])
    def fact(name,value):
        return f"{name}的{field}是{value}。" if style=="register" else f"分馆：{name}；{field}：{value}。"
    for world,side in itertools.product((0,1),repeat=2):
        gold,foil=options[world^side],options[world^side^1]
        docs=[fact(names[t],options[world^t]) for t in range(2)]
        if arm=="repeat_record":docs=[docs[side],docs[side]]
        elif arm=="equal_values":docs=[fact(name,gold) for name in names]
        cue=f"按上述登记，{names[side]}的{field}是" if style=="register" else f"复核\n分馆：{names[side]}；{field}："
        if (i//2+j)%2:docs.reverse()
        base=f"{vocabulary}-{style}-{kind}-{i:02d}"
        yield dict(id=f"{base}-w{world}-q{side}",style=style,kind=kind,vocab=vocabulary,passages=docs,cue=cue,
                   gold=gold,foil=foil,query_pair=base+f"-w{world}",fact_pair=base+f"-q{side}")


def train_documents(arm):
    rows=[]
    for i in range(len(TRAIN)):
        for kind in ATTR:
            for c in variants(i,kind,"train","seen","register",arm):
                for docs in (c["passages"],c["passages"][::-1]):
                    rows.append({"text":"\n".join([*docs,c["cue"]+c["gold"]+"。"])})
    assert len(rows)==768
    return rows


def held_documents():
    return [r for vocab in ("seen","novel") for style in ("register","ledger") for i in range(len(TEST))
            for kind in ATTR for r in variants(i,kind,"held",vocab,style,"competing_values")]


def freeze(folder,prior):
    folder.mkdir(exist_ok=True,parents=True)
    assert not set(TEST)&set(TRAIN+HELD)
    corpora={a:train_documents(a) for a in ARMS}
    for i in range(0,768,8):
        signatures=[]
        for a in ARMS:
            sentences=[c["text"].splitlines() for c in corpora[a][i:i+8]]
            signatures.append(tuple(Counter(x[position] for x in sentences) for position in range(3)))
        assert signatures[0]==signatures[1]==signatures[2]
    files={}
    for name,rows in [*corpora.items(),("cloze",held_documents())]:
        p=folder/(name+".jsonl");p.write_bytes(b"".join(map(encode,rows)));files[p.name]=sha(p)
    old=json.loads((prior/"plan.json").read_bytes());guard=json.loads((prior/"confirmation-plan.json").read_bytes())
    assert old["official_weight_sha256"]==WEIGHT
    assert sha(prior/"confirmation-plan.json")=="81c67d6fcef9a7a40bc6f76f73f31e9f64263e9121b7817340262092b9d2eb93"
    assert {r["sha256"] for r in old["train"]}.isdisjoint(r["sha256"] for r in guard["held"])
    cfg=dict(generator=sha(Path(__file__)),native=PRETRAIN,official=WEIGHT,files=files,seeds=PRE_SEEDS,arms=ARMS,
             facts=768,ordinary_replay=192,hold_sites=TEST,guard_sha=guard["held_sha256"],
             replay_sha=old["files"]["train.jsonl"] if "train.jsonl" in old["files"] else next(v for k,v in old["files"].items() if "train" in k),
             fit={"epochs":3,"learning_rate":0.00006,"warmup_ratio":0.05,"width":128,"groups_per_step":1,"updates":288,"accumulation":1},
             controls="Three fact arrangements are all truthful within a document. Each group of eight covers both targets, value assignments and orders. Each sentence position has the same multiset across arms. Check equality of the full native next-token ID histogram at every training step. Every batch also contains the same two native windows of ordinary pretraining documents. All 192 ordinary texts are seen once per epoch and are disjoint by hash from the 144 guard texts.",
             primary="Free first-clause generation on eight new site names, unseen field values, register syntax. Each of 64 query pairs needs four correct greedy outputs across both questions and rankings. Compare competing_values with equal_values. Require at least 6 additional pairs in two or more seeds and no negative change. For an overall recommendation also require competing_values mean whole-text NLL <= released +0.05 and mean short true-end NLL <= released +0.15 on the 144 guard documents. Report the two gates separately.",
             secondary="Report repeat_record, changed facts, seen values, ledger wording, full candidate log-probability margins through punctuation, margin >0.05 sensitivity, early EOS after 339 tokens, and each seed. Greedy means exact initial gold string followed by its Chinese full stop or EOS immediately after the gold string. Use raw BOS text without a chat template. For the primary 256 conditions, decode individually with the native model; all others use equal-length batches. These are synthetic lookup tests with a separate natural-text retention measure.")
    save(folder/"pretrain-plan.json",cfg);print("pretraining frozen",sha(folder/"pretrain-plan.json"),cfg["replay_sha"],cfg["guard_sha"])


if __name__=="__main__":
    freeze(Path(sys.argv[1]),Path(sys.argv[2]))
