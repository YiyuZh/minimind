"""Replay the seven independently reviewed alternative explanations through MiniMind's actual exporters."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from prepare import candidate, load_dataset, representations, write, write_rows

HERE = Path(__file__).resolve().parent


def run(product, parquet, output):
    sys.path.insert(0,str(product/"scripts"))
    from prepare_retrieval_spans import prepare
    from prepare_retrieval_sft import export_sft
    from eval_retrieval import evaluate, read_cases

    review = json.loads((HERE/"entity-review.json").read_bytes())["decisions"]
    alternate = {qid:v for qid,v in review.items() if v["assessment"]=="alternative"}
    assert len(alternate)==7
    items = {row["id"]:candidate(row) for row in load_dataset(parquet) if row["id"] in alternate}
    source_rows = {"published":[], "with_alternatives":[]}
    for qid, note in alternate.items():
        item=items[qid]
        probe,_=representations(item,"answer_only")
        other=[p for p in probe["passages"] if p["source_id"] in note["proposed_sources"]]
        assert len(other)==2
        for view in ("both","answer_only","bridge_only","neither"):
            base,_=representations(item,view)
            original=base["answer_span_sets"][item["answer"]]
            original_ids={p["source_id"] for p in original[0]}
            other_ids={p["source_id"] for p in other}
            assert len(original_ids & other_ids)==1 and len(original_ids | other_ids)==3
            source_rows["published"].append(base)
            updated=dict(base,answer_span_sets={item["answer"]:[*original,other]})
            source_rows["with_alternatives"].append(updated)
    result={}
    with TemporaryDirectory() as td:
        work=Path(td)
        for policy,records in source_rows.items():
            source,compiled,training=(work/name for name in ("spans","compiled","training"))
            write_rows(source,records)
            prepare(source,compiled)
            cases=read_cases(compiled)[0]
            assert len(cases)==28
            result[policy]={}
            for order in ("ranked","reversed"):
                counts=export_sft(compiled,training,order=order,missing="abstain")
                tallies={}
                for case,line in zip(cases,training.read_bytes().splitlines(),strict=True):
                    view=case["id"].split("/")[-1]
                    content=json.loads(line)["conversations"][-1]["content"]
                    val=json.loads(content)
                    row=evaluate([case],3,lambda _:{"answer":content,"finish":"eos"},local_labels=True)["cases"][0]["runs"][order]
                    expected=view=="both" or (view=="answer_only" and policy=="with_alternatives")
                    assert row["answer_and_sources_exact"]==expected and row["empty_source_abstention"]!=expected
                    assert len(val["sources"])==(2 if expected else 0)
                    tallies.setdefault(view,Counter()).update(answered=expected,abstained=not expected)
                result[policy][order]={"counts":counts,"views":{k:dict(v) for k,v in tallies.items()}}
    write(output,result)
    print({p:v["ranked"]["counts"] for p,v in result.items()})


if __name__=="__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:4]))
