"""Check the ID join separately from model quality, including historical requests without IDs."""
import ast
import copy
import itertools
from pathlib import Path

def load_order(path):
    tree=ast.parse(Path(path).read_text(encoding="utf8"))
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="order_tool_results")
    scope={}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
    return scope[fn.name]

def check(order):
    count=0
    def expect(messages,wanted):
        nonlocal count
        snapshot=copy.deepcopy(messages)
        output=order(messages)
        assert output==wanted and messages==snapshot
        assert all(a is b for a,b in zip(output,wanted)), "payload was replaced"
        count+=1
    def assistant(ids):
        return {"role":"assistant","content":None,"tool_calls":[{"id":i,"type":"function","function":{"name":"lookup","arguments":"{}"}} for i in ids]}
    def results(ids):
        return [{"role":"tool","tool_call_id":v,"content":f"record {i}"} for i,v in enumerate(ids)]
    user={"role":"user","content":"report the first lookup"}
    final={"role":"assistant","content":"ok"}
    for size in range(1,7):
        ids=("ref_B","ref_b","café","Ａ","ref001","6")[:size]
        a=assistant(ids); r=results(ids)
        for p in itertools.permutations(r):
            expect([user,a,*p,final],[user,a,*r,final])
    ids=["aa","bb","cc"]
    a=assistant(ids);r=results(ids)
    for p in itertools.permutations(r[:2]):
        for q in itertools.permutations(r):
            a0=assistant(ids[:2]);u2={"role":"user","content":"second turn"}
            expect([user,a0,*p,u2,a,*q],[user,a0,*r[:2],u2,a,*r])
    noid={"role":"tool","content":"a\nb"}
    for h in [
        [],[user],[user,final],[user,noid,noid],[user,a,*r[:2]],
        [user,a,*r,noid],[user,a,r[2],user,r[0],r[1]],[user,a,*results(["cc","bb","bb"])],
        [user,assistant(["aa","aa","cc"]),*reversed(r)],
        [user,a,*results(["aa","bb","orphan"])],[user,a,*results(["cc","aa",None])],
        [user,assistant(["aa","bb",{}]),*reversed(r)],[user,a,*results([[],"aa","bb"])],
        [user,assistant(["",None]),noid,noid],[user,{"role":"assistant","tool_calls":"[]"},*r],
        [user,{"role":"assistant","tool_calls":[{"id":"aa"},None,{"id":"cc"}]},*r],
        [user,[],r[0],r[1]],[user,a,r[2],None,r[1]],[user,{"role":"user","tool_calls":a["tool_calls"]},*reversed(r)]
    ]:
        expect(h,h)
    return count

if __name__=="__main__":
    import sys
    print("Verified native tool histories:",check(load_order(sys.argv[1])))
