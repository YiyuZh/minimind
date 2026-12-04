"""The same real table question under different row orders, returned values and missing evidence."""
import json

SYSTEM="Use the records returned by read_rows. Answer with just the requested cell value. If no returned record matches the question, answer NONE."
TOOLS=[{"type":"function","function":{"name":"read_rows","description":"Read candidate records from the current table.",
        "parameters":{"type":"object","properties":{}}}}]
CALL={"type":"function","function":{"name":"read_rows","arguments":"{}"}}


def history(record,rows):
    return [{"role":"system","content":SYSTEM},
            {"role":"user","content":record["question"]},
            {"role":"assistant","content":"","tool_calls":[CALL]},
            {"role":"tool","content":json.dumps({"rows":rows},ensure_ascii=False,separators=(",",":"))}]


def train_examples(records,arm):
    positive=0
    for i,r in enumerate(records):
        if r["absent"]:
            rows=r["rows"][1:]
            if i%8==7:rows=rows[::-1]
            value="NONE"
        else:
            rows=r["rows"][:2]
            if arm=="balanced" and positive%2:rows=rows[::-1]
            positive+=1
            value=str(r["value"])
        messages=history(r,rows)+[{"role":"assistant","content":value}]
        messages[0]["tools"]=json.dumps(TOOLS,ensure_ascii=False)
        messages[2]["tool_calls"]=json.dumps(messages[2]["tool_calls"],ensure_ascii=False)
        yield {"conversations":messages}


def test_examples(record):
    r=record
    original=r["rows"]
    for swap in (False,True):
        two=[dict(x) for x in original[:2]]
        field=r["answer_column"]
        if swap:
            two[0][field],two[1][field]=two[1][field],two[0][field]
        value=two[0][field];decoy=two[1][field]
        for flip in (False,True):
            rows=two[::-1] if flip else two
            tag=("swapped" if swap else "original")+("-second" if flip else "-first")
            yield tag,history(r,rows),value,decoy
        yield "filtered-"+("swapped" if swap else "original"),history(r,two[:1]),value,decoy
    yield "no-match",history(r,original[1:]),None,None
    yield "empty",history(r,[]),None,None
    yield "first-call",history(r,[])[:2],None,None
