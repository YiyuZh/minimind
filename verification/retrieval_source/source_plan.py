"""Freeze paired source extraction, opaque ID permutations and the comparison schedule."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

TRAIN = "柳湾 桐河 桂岭 柏桥 桃源 杏村 竹溪 梧岗 榆浦 槐堤 岩松 兰湖 柳堤 桐浦 桂桥 柏湾 桃村 杏岭 竹岗 梧溪 榆河 槐湖 岩桥 兰浦".split()
HELD = "禾坞 杉汀 杏矶 蒲湾 枫埠 栎渡".split()
FIELDS = {"locker": ("取件柜号", (("2","7"),("3","8"),("4","9"),("1","6"))),
          "colour": ("凭条颜色", (("蓝色","橙色"),("绿色","紫色"),("红色","黄色"),("白色","灰色"))),
          "time": ("开门时间", (("09:30","14:20"),("08:15","13:45"),("10:25","15:40"),("07:50","12:35"))),
          "letter": ("登记组别", (("F","K"),("D","T"),("H","J"),("P","S"))),
          "join": ("凭条颜色", (("蓝色","橙色"),("绿色","紫色"),("红色","黄色"),("白色","灰色")))}
CITED = "请根据资料回答问题，输出一个 JSON 对象。sources 是支持答案的资料编号列表，answer 是登记值。资料不足时，sources 为空列表，answer 为「{abstain}」。"
PLAIN = "请根据资料回答问题，只输出简短答案。无法确定时请回答「{abstain}」。"
ARMS = ["short","cited","value_first","wrong_source","critical_ce","contrast","kd_official","kd_adapted"]
WEIGHTS={"full_sft_768.pth":"5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
         "full_sft_768_moe.pth":"a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1"}
TRAINER="7b6a6be0b44bcd5f3ec2dc30709c99502c46042f"
RETRIEVAL="b3ed411cb8b39adbc358a09874fd038c4d425074"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    tmp.replace(path)


def jsonl(path,rows):
    path.write_bytes("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode())
    return sha(path)


def render(sources,answer,first=True):
    value={"sources":sorted(sources),"answer":answer} if first else {"answer":answer,"sources":sorted(sources)}
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))


def make_case(split, index, kind, side, world, order=0):
    names=TRAIN if split=="train" else HELD
    j=list(FIELDS).index(kind)
    field,pairs=FIELDS[kind]
    stem=names[index]; sites=[stem+"东馆",stem+"西馆"]; teams=[stem+"一组",stem+"二组"]
    # Every ordered ID assignment occurs four times per training field and once per held field.
    ids=list(itertools.permutations("ABC"))[(index+2*j+(3 if split=="held" else 0))%6]
    golds=pairs[(index+j+(1 if split=="held" else 0))%4]
    route_flip=(index//2+j+(split=="held"))%2
    target=side^route_flip if kind=="join" else side
    docs=[dict(id=ids[t],text=f"{sites[t]}的{field}是{golds[t^world]}。") for t in (0,1)]
    if kind=="join":
        route_order=(index//3+j)%2
        route="；".join(f"{teams[t]}去{sites[t^route_flip]}" for t in (route_order,1-route_order))+"。"
        docs.append(dict(id=ids[2],text=route))
    # Contradictory values swap between sites. The required row and its ID stay fixed across the two worlds.
    if len(docs)==3:
        # Use a separate rotation for passage presentation. Both orders are trained.
        ranking=list(itertools.permutations(range(3)))[(index//6+2*(index%3)+j+(split=="held"))%6]
    else:ranking=(1,0) if (index//3+index%2+j+(split=="held"))%2 else (0,1)
    docs=[docs[k] for k in ranking]
    if order:docs.reverse()
    ent=teams[side] if kind=="join" else sites[side]
    q=(f"请查{ent}的{field}。",f"按记录，{ent}的{field}是什么？")[(index//2+j)%2]
    base=f"{split}-{kind}-{index:02d}"
    support=sorted([ids[target]]+([ids[2]] if kind=="join" else []))
    foil_sources=sorted([ids[1-target]]+([ids[2]] if kind=="join" else []))
    c=dict(id=f"{base}-q{side}-w{world}",pair_id=f"{base}-q{side}",query_pair_id=f"{base}-w{world}",
           question=q,passages=docs,support_ids=support,answers=[golds[target^world]],abstain="资料不足")
    return c,dict(foil_sources=foil_sources,foil=golds[1^target^world],value_source=ids[target],route=ids[2] if kind=="join" else None)


def missing(case,aux,side,kind):
    removed=aux["route"] if kind=="join" and side==0 else aux["value_source"]
    c={k:v for k,v in case.items() if k not in ("pair_id","query_pair_id")}
    c.update(id=case["id"]+"-missing", passages=[p for p in case["passages"] if p["id"]!=removed])
    assert len(c["passages"])==len(case["passages"])-1 and not set(c["support_ids"])<={p["id"] for p in c["passages"]}
    return c


def renamed(c):
    rekey=dict(A="B",B="C",C="A")
    return {**c,"passages":[dict(id=rekey[p["id"]],text=p["text"]) for p in c["passages"]],
            "support_ids":sorted(rekey[x] for x in c["support_ids"])}


def freeze(out):
    assert len(set(TRAIN+HELD))==30
    out.mkdir(exist_ok=True,parents=True)
    train=[]; test=[]
    for split,names in (("train",TRAIN),("held",HELD)):
        for j,kind in enumerate(FIELDS):
            for i in range(len(names)):
                if split=="held":
                    for side,world in itertools.product(range(2),repeat=2):
                        c,aux=make_case(split,i,kind,side,world);test.append(c)
                        if world==side:test.append(missing(c,aux,side,kind))
                    continue
                for order in (0,1):
                    block=f"{kind}-{i:02d}-r{order}"
                    for side,world in itertools.product(range(2),repeat=2):
                        c,m=make_case(split,i,kind,side,world,order)
                        train.append(dict(block=block,case=c,meta=m,complete=True))
                    c,m=make_case(split,i,kind,order,order,order)
                    train.append(dict(block=block,case=missing(c,m,order,kind),meta=m,complete=False))
    assert len(train)==1200 and sum(r["complete"] for r in train)==960 and len(test)==180
    assert set(Counter(r["block"] for r in train).values())=={5}
    assert len({c["query_pair_id"] for c in test if "query_pair_id" in c})==60
    assert all({r["meta"]["value_source"] for r in train if r["complete"] and r["case"]["id"].startswith("train-"+k+"-")}==set("ABC") for k in FIELDS)
    for c in test:
        assert not any(s in c["question"] for s in TRAIN)
        if "pair_id" in c:assert set(c["support_ids"])<=set(p["id"] for p in c["passages"])
        al=renamed(c);assert al["question"]==c["question"] and al["answers"]==c["answers"]
    files={"train.jsonl":jsonl(out/"train.jsonl",train),"held.jsonl":jsonl(out/"held.jsonl",test),
           "held-renamed.jsonl":jsonl(out/"held-renamed.jsonl",[renamed(c) for c in test])}
    plan={"code_sha256":sha(Path(__file__)),"reference_retrieval":RETRIEVAL,"trainer":TRAINER,"official_weights":WEIGHTS,"files":files,
          "train_sites":TRAIN,"held_sites":HELD,"arms":ARMS,"seeds":[42,73,107],"teacher_seed":19,
          "fit":{"epochs":3,"updates":360,"batch_size":10,"length":208,"lr":0.00012,"warmup_ratio":0.05,"temperature":1.5,"aux_mix":0.25},
          "schedule":"Each epoch shuffles 240 intact five-record blocks. Each block contains both queries in both factual worlds under one ordering and one missing-source control. Two blocks per update. Native right-padded SFT labels and deterministic 80/20 empty-thought rendering. All arms use the same site records, block order and augmentation draws within seed.",
          "source_supervision":"Two stated site values for single-hop. A routing record plus two separate site records for joins. Required IDs identify one source or a route and one value source. Opaque A/B/C assignments vary independently of the question. Structured gold uses a sorted array of IDs and the canonical string. Wrong-source targets retain the correct answer but cite the competing value row. Value-first uses the same system prompt and both fields in reverse serialization order.",
          "objectives":"Short/cited/value-first/wrong-source use CE. Critical CE and contrast use .75 native token CE + .25 auxiliary mean over the first distinct gold-vs-wrong source and gold-vs-wrong value tokens on complete examples only. Critical CE uses full-vocabulary CE there. Contrast uses two-way CE against the retrieved foil at the identical positions. The teacher is a fixed final official MoE SFT continuation using contrast and its native auxiliary loss. KD arms use .5 native CE + .5 native full-label KL at T=1.5 from the original or adapted frozen MoE, with identical Dense starts.",
          "measurement":"Every final fit and both starting weights measured on the 180-row primary panel. Both passage orders and removal of all annotated sources, 48-token greedy cap. Structured answers require a completed JSON object with a string answer and distinct string sources. Exact citations require one complete minimal annotated support set with no extra IDs. Report correct answer with wrong evidence, invalid format, empty-source refusals, single-hop versus join and joint query/fact four-condition cases. Plain short answers give an answer reference. Record native model, tensors, batch ordering, tag, training state and input digests.",
          "transfer":"Rename every displayed and annotated source ID by A->B->C->A while keeping question, facts, order and values fixed. Evaluate the adapted teacher and all eight seed-73 student arms on the renamed panel. Report paired answer stability and cited-ID equivariance.",
          "primary":"Preregister answer-only strict changed-query pairs, independent of citation correctness, for cited vs wrong_source on the original panel. Support a gain only if at least two seeds improve by >=4/60 pairs, no seed regresses, and completed empty-source abstentions among 60 partial records fall by <=2 per seed. Apply same explicit rule separately for adapted-KD vs official-KD. Show all seeds/arms. Contrast vs critical CE, strict citation-plus-answer, fact swaps, direct source ablation, alias renaming and learning diagnostics are secondary.",
          "limits":"Five synthetic fields, six held site families, one base Dense and one base MoE, one fixed schedule. The gold/foil construction uses annotated synthetic sources. Partial records retain a plausible competing value. The adapted teacher uses only training families and its final checkpoint is fixed before held scoring."}
    plan["preflight_amendment"]={"initial_plan_sha256":"3576a2c0a750a0544e349caba0c5150838221061cc5258ddb277056892578f70","change":"Before any fit or held scoring, increase padded width from 192 to 208. The longest full cited training sequence is 207 tokens, and 284/2400 source-first renders exceed 192. All three dataset file hashes and planned endpoints stay identical."}
    save(out/"plan.json",plan);print("frozen",sha(out/"plan.json"),files,flush=True)


if __name__=="__main__":
    freeze(Path(sys.argv[1]).resolve())
