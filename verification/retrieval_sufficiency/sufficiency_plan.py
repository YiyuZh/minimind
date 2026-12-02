"""Freeze equal-document-count retrieval controls and labels before training."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

TRAIN = "汐泉 榕埠 荷屿 梅屿 霞浦 朔湾 栖洲 茶峪 荻台 云塘 桑湾 星堤 芹溪 澜岗 芊岭 蕙洲 沅塘 柚浦 笙湖 芦漪 苇汊 枇湾 蓉岸 岩汀".split()
HELD = "岚榭 栗垣 莲汊 苕溪 溪庐 竹礁".split()
FIELDS = {
    "locker": ("取件柜号", ("2", "4", "7", "9")),
    "colour": ("凭条颜色", ("红色", "蓝色", "绿色", "黄色")),
    "time": ("开门时间", ("08:20", "10:45", "13:30", "16:15")),
    "letter": ("登记组别", ("F", "J", "P", "T")),
    "join": ("凭条颜色", ("红色", "蓝色", "绿色", "黄色")),
}
ALPHABET = "ABCDE"
IDS = list(itertools.permutations(ALPHABET))
RANKS = list(itertools.permutations(range(5)))
ROLES = list(itertools.permutations(range(3)))
VARIANTS = ("shortcut_static", "balanced_static", "shortcut_rekey", "balanced_rekey")
SEEDS = (42, 73, 107)
CITED = "请根据资料回答问题，输出一个 JSON 对象。sources 是支持答案的资料编号列表，answer 是登记值。资料不足时，sources 为空列表，answer 为「{abstain}」。"
WEIGHTS = {"full_sft_768.pth": "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
           "full_sft_768_moe.pth": "a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1"}
TRAINER = "7b6a6be0b44bcd5f3ec2dc30709c99502c46042f"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())
    tmp.replace(path)


def ids_for(i, j, world, epoch, split, variant, panel):
    base = IDS[(i*17+j*29+(41 if split=="held" else 0)) % len(IDS)]
    rotate = (epoch + 1 + world*2 + i//5 + j) % 5 if variant.endswith("_rekey") else 0
    alphabet = {"main":ALPHABET, "cycle":"CDEAB", "new_ids":"UVWXY"}[panel]
    return [alphabet[(ALPHABET.index(x)+rotate)%5] for x in base]


def records(split, i, kind, world, epoch=0, variant="shortcut_static", panel="main"):
    j = list(FIELDS).index(kind)
    is_join = kind=="join"
    held = int(split=="held")
    sites = [(HELD if held else TRAIN)[i]+s+"馆" for s in ("东", "西", "南")]
    stem = (HELD if held else TRAIN)[i]
    teams = [stem+x for x in ("一组","二组")]
    field, choices = FIELDS[kind]
    active = ROLES[(i+j+2*held)%len(ROLES)]
    golds = [choices[(i+j+held+(t ^ world if t<2 else 2))%4] for t in range(3)]
    actual = {active[t]:golds[t] for t in range(3)}
    ids = ids_for(i,j,world,epoch,split,variant,panel)
    rank = RANKS[(19*i+23*j+11*world+7*held) % len(RANKS)]
    route_flip = (i//2+j+held)%2
    docs = {k:{"id":ids[k],"text":f"{sites[k]}的{field}是{actual[k]}。"} for k in range(3)}
    route_sides = (1,0) if (i//2+j+world)%2 else (0,1)
    docs[3] = {"id":ids[3],"text":"；".join(f"{teams[k]}去{sites[active[k^route_flip]]}" for k in route_sides)+"。"}
    docs[4] = {"id":ids[4],"text":f"{stem}三组去{sites[active[2]]}；{stem}四组也去{sites[active[2]]}。"}
    block = f"{split}-{kind}-{i:02d}-w{world}"
    for side in (0,1):
        role = side^route_flip if is_join else side
        target, filler, outsider = active[role], active[1-role], active[2]
        ent = teams[side] if is_join else sites[target]
        question = (f"请查{ent}的{field}。",f"按记录，{ent}的{field}是什么？")[(i+j+held)%2]
        support = {target,3} if is_join else {target}
        miss_route = is_join and (i+side+world)%2==0
        absent = {target,4} if miss_route else ({3,outsider} if is_join else {outsider})
        tag = f"{block}-q{side}"
        if held:
            cells = [(size,status) for size in (0,1) for status in (True,False)]
        else:
            attach_positive = not variant.startswith("balanced_") or (i+j+world+side+epoch)%2==0
            cells = [(int(attach_positive),True),(int(not attach_positive),False)]
        for extra, complete in cells:
            docs_wanted = set(support if complete else absent)
            if extra:docs_wanted.add(filler)
            # Held-out one-row negatives use the competing active site's record. Long negatives keep both distractors.
            if held and not complete and not extra and not miss_route:
                docs_wanted.remove(outsider);docs_wanted.add(filler)
            selected=[dict(docs[n]) for n in rank if n in docs_wanted]
            group = tag+f"-n{len(selected)}"
            case = dict(id=group+("-yes" if complete else "-no"),question=question,passages=selected,
                        support_ids=sorted(ids[n] for n in support),answers=[actual[target]],abstain="资料不足")
            if held:
                case["sufficiency_pair_id"]=group
                if complete and extra:case["query_pair_id"]=block+"-full"
            value=case["answers"][0] if complete else case["abstain"]
            label=json.dumps(dict(sources=case["support_ids"] if complete else [],answer=value),
                             ensure_ascii=False,separators=(",",":"))
            assert complete == (set(case["support_ids"]) <= {p["id"] for p in selected})
            yield {"case":case,"label":label,"complete":complete,"block":block,"side":side,
                   "kind":kind,"missing_role":"route" if miss_route else "value"}


def train_rows(variant,epoch):
    return [rec for kind in FIELDS for i in range(len(TRAIN)) for world in (0,1)
            for rec in records("train",i,kind,world,epoch,variant)]


def held_rows(panel):
    return [rec["case"] for kind in FIELDS for i in range(len(HELD))
            for rec in records("held",i,kind,(i+list(FIELDS).index(kind))%2,panel=panel)]


def training_signature(variant,epoch):
    rows=train_rows(variant,epoch)
    assert len(rows)==960 and len({r["block"] for r in rows})==240
    hist=Counter()
    for r in rows:
        key=("join" if r["kind"]=="join" else "single")+f"/{len(r['case']['passages'])}/"+("complete" if r["complete"] else "missing")
        hist[key]+=1
    return {"sha256":hashlib.sha256(b"".join(encode(r) for r in rows)).hexdigest(),"counts":dict(sorted(hist.items()))}


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    assert len(set(TRAIN+HELD))==30
    for alias in ("static","rekey"):
        for epoch in range(3):
            fixed=train_rows("shortcut_"+alias,epoch);balanced=train_rows("balanced_"+alias,epoch)
            for start in range(0,len(fixed),2):
                old,new=fixed[start:start+2],balanced[start:start+2]
                assert [r["label"] for r in old]==[r["label"] for r in new]
                assert [r["case"]["question"] for r in old]==[r["case"]["question"] for r in new]
                multiset=lambda rows:Counter((p["id"],p["text"]) for r in rows for p in r["case"]["passages"])
                assert multiset(old)==multiset(new)
    files={}
    for panel in ("main","cycle","new_ids"):
        cases=held_rows(panel)
        assert len(cases)==240 and all(n==2 for n in Counter(c["sufficiency_pair_id"] for c in cases).values())
        assert len({c["query_pair_id"] for c in cases if "query_pair_id" in c})==30
        f=out/("held-"+panel+".jsonl");f.write_bytes(b"".join(map(encode,cases)));files[f.name]=sha(f)
    plan={"generator":sha(Path(__file__)),"official_weights":WEIGHTS,"trainer":TRAINER,"seeds":list(SEEDS),"teacher_seed":19,
          "fit":{"epochs":3,"updates":360,"batch_size":8,"length":256,"lr":0.00012,"warmup_ratio":0.05,"temperature":1.5,"aux_mix":0.25},
          "held":files,"train":{variant:[training_signature(variant,e) for e in range(3)] for variant in VARIANTS},
          "design":"Each logical pair has the same question, positive target, refusal target and multiset of (source ID, full text) across the count manipulation. Move one distractor from the positive input to the negative on half the balanced pairs. This preserves class and aggregate document-count budgets. Cross that intervention with fixed or rotated opaque source IDs by world/epoch. Within seed the logical row order and empty-thought render draws are shared. Native tokenizer/mask counts are checked before scoring.",
          "primary":"On 48 unseen single-hop one-row pairs, require the full correct value and exact sources for the sufficient row and an explicit completed refusal with no sources for the insufficient row, in both orders. Compare balanced-static against shortcut-static. Require a gain of at least 8 pairs in at least 2 of 3 seeds, no pair-count regression, and at most 4 lost insufficient-row empty refusals in each seed. Repeat separately with rekeyed IDs.",
          "transfer":"For all primary-panel checkpoints retain original/reversed order and removal responses; the two views with a single document share the same prompt. Secondary panels rotate the IDs within the original vocabulary or use previously unseen U/V/W/X/Y. Test four CE / three KD seed-73 students and both trained teachers on these panels. Score multi-document pairs, changed query, field, refusal and joint grounding separately.",
          "kd":"Two MoE CE teachers have the same released start, seed and 360 updates; one is shortcut-rekey, one balanced-rekey. The three student KD conditions use identical balanced-rekey examples, mixing native CE and full supervised KL 50:50 at T=1.5, from the released, shortcut or balanced teacher. Apply the same primary criterion to balanced-teacher KD vs shortcut-teacher KD.",
          "limits":"One released Dense and MoE, three optimizer schedules, synthetic Chinese records, six primary held sites and no change in deployed retrieval. A positive result only establishes transfer on the tested tasks."}
    save(out/"plan.json",plan)
    print("frozen",sha(out/"plan.json"),files)


if __name__=="__main__":
    freeze(Path(sys.argv[1]).resolve())
