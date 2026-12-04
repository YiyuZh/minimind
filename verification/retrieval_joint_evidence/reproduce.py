"""Prepare a fresh run from Git objects and the published panel. The GPU stages use the native scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
PRODUCT = "04c9dfb18bcb0907d29856494f13f18171519a22"
sys.path.insert(0, str(HERE.parent / "retrieval_answer_sources"))
from real_train import EVALUATOR, TRAINER, WEIGHTS, sha


def prepare(repository, root):
    study = root / "results/retrieval-joint-evidence"
    (study / "inputs").mkdir(exist_ok=True, parents=True)
    sources = root / "sources"
    sources.mkdir(exist_ok=True, parents=True)
    for prefix, revision in (("projection",TRAINER),("bound",EVALUATOR)):
        archive = sources / (prefix + "-" + revision[:8] + ".zip")
        if not archive.exists():
            subprocess.run(["git","-C",str(repository),"archive","--format=zip","--output="+str(archive),
                            revision,"eval_llm.py","model","trainer","scripts","dataset"],check=True)
        with ZipFile(archive) as z:
            assert z.comment.decode() == revision
    product = study / "product"
    scripts = product / "scripts"
    scripts.mkdir(exist_ok=True,parents=True)
    for name in ("prepare_retrieval_sft.py","eval_retrieval.py"):
        data = subprocess.check_output(["git","-C",str(repository),"show",PRODUCT+":scripts/"+name])
        (scripts / name).write_bytes(data)
    manifest = HERE / "inputs-manifest.json"
    shutil.copyfile(manifest,study / manifest.name)
    hashes = json.loads(manifest.read_bytes())["input_files"]
    with ZipFile(HERE / "inputs.zip") as z:
        assert set(hashes) == set(z.namelist())
        for name,wanted in hashes.items():
            data = z.read(name)
            assert Path(name).name == name and hashlib.sha256(data).hexdigest() == wanted
            (study / "inputs" / name).write_bytes(data)
    return study, product


def run(repository,root,prepare_only):
    study, product = prepare(repository,root)
    if prepare_only:
        print(study)
        return
    for name,digest in WEIGHTS.items():
        assert sha(root / "weights" / name) == digest, name
    env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",
               OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
    for script,args in (("teacher.py",(root,study,"drcd")),("teacher.py",(root,study,"hotpot")),
                        ("fit_students.py",(root,study,product)),("evaluate.py",(root,study))):
        subprocess.run([sys.executable,"-X","utf8","-B","-u",str(HERE / script),*map(str,args)],check=True,cwd=study,env=env)
    shutil.copyfile(HERE/"inputs.zip",study/"inputs.zip")
    for filename, path, names in (
            ("teacher-output.zip",study,["drcd-teacher.json","drcd-quotes.json","hotpot-teacher.json"]),
            ("raw-generations.zip",study/"raw",sorted(f.name for f in (study/"raw").glob("*.json"))),
            ("training-traces.zip",study/"traces",sorted(f.name for f in (study/"traces").glob("*.json")))):
        with ZipFile(study/filename,"w",ZIP_DEFLATED) as z:
            for name in names:
                z.write(path/name,name)
    subprocess.run([sys.executable,"-B",str(HERE/"score_teacher.py"),str(study/"inputs.zip"),
                    str(study/"teacher-output.zip"),str(study/"teacher-scores.json")],check=True,env=env)
    subprocess.run([sys.executable,"-B",str(HERE/"score.py"),str(study),str(study/"outcomes.json")],check=True,env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository",type=Path,help="fork clone containing the three registered commits")
    parser.add_argument("work_directory",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    run(args.repository.resolve(),args.work_directory.resolve(),args.prepare_only)
