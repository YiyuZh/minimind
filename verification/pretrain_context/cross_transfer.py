"""Secondary retrieval transfer of the middle seed through the published MiniMind retrieval CLI."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from cross_plan import dump
from cross_train import file_sha


RETRIEVAL_HEAD = "f63c77ae11e4d43ac627477ed51d5ad00ad9f411"
CASES = "90a72d57fe843881fc4bf868a0a5e41b76e44a7592d6b39286977b2d3bd3f410"


def main(root, tree):
    study=root/"results/pretrain-context-study"
    work=study/"retrieval-replay"
    work.mkdir(exist_ok=True)
    source=root/"results/teacher-selection/inputs/test-cases.jsonl"
    assert file_sha(source)==CASES
    read_files=("eval_llm.py","scripts/eval_retrieval.py","model/model_minimind.py","model/tokenizer.json","model/tokenizer_config.json")
    if (tree/".git").exists():
        assert subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],text=True).strip()==RETRIEVAL_HEAD
        subprocess.run(["git","-C",str(tree),"diff","--quiet","HEAD","--",*read_files],check=True)
    else:
        with zipfile.ZipFile(root/"sources/retrieval-control.zip") as z:
            assert z.comment.decode()==RETRIEVAL_HEAD
            assert all((tree/name).read_bytes().replace(b"\r\n",b"\n")==z.read(name).replace(b"\r\n",b"\n") for name in read_files)
    m=json.loads((study/"matrix.json").read_bytes())
    m2=json.loads((study/"confirmation/matrix.json").read_bytes())
    choices={"official":(root/"weights","pretrain",m["official"]),
             "fixed-47":(study/"trials/fixed-47","step",m["trials"]["fixed-47"]["sha256"]),
             "mixed-47":(study/"trials/mixed-47","step",m["trials"]["mixed-47"]["sha256"]),
             "restore_double-47":(study/"confirmation/fit/arms/restore_double/trials/mixed-47","step",m2["trials"]["restore_double-47"]["sha256"])}
    result={"retrieval_head":RETRIEVAL_HEAD,"cases_sha256":CASES,"seed":47,"max_new_tokens":48,"top_k":2,
            "prompt":"plain","script_sha256":file_sha(Path(__file__)),"models":{}}
    for name,(folder,weight,digest) in choices.items():
        assert file_sha(folder/(weight+"_768.pth"))==digest
        target=work/(name+".json")
        log=work/(name+".log")
        argv=[sys.executable,"-B","-u","eval_llm.py","--load_from",str(tree/"model"),"--save_dir",str(folder),"--weight",weight,
              "--device","cuda","--use_moe","0","--retrieval_eval",str(source),str(target),"--retrieval_prompt","plain",
              "--retrieval_k","2","--max_new_tokens","48"]
        with log.open("w",encoding="utf8") as f:
            p=subprocess.run(argv,cwd=tree,env=dict(os.environ,PYTHONPATH=str(tree),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(log.read_text("utf8",errors="replace")[-1700:])
        report=json.loads(target.read_bytes())
        assert report["settings"]["cases_sha256"]==CASES and len(report["cases"])==48
        if name=="official":
            previous=root/"results/teacher-selection/reports/pretrain-plain-test.json"
            if previous.exists():
                old=json.loads(previous.read_bytes())
                assert report["summary"]==old["summary"] and report["cases"]==old["cases"]
                assert report["candidate_scores"]==old["candidate_scores"]
                result["earlier_official_replay_exact"]=True
        fingerprint=hashlib.sha256(json.dumps(report["cases"],sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        result["models"][name]={"weight_sha256":digest,"case_outputs_sha256":fingerprint,"summary":report["summary"]}
        print(name,report["summary"]["paired_orders"],flush=True)
    dump(study/"retrieval-transfer.json",result)


if __name__=="__main__":
    main(*[Path(x).resolve() for x in sys.argv[1:]])
