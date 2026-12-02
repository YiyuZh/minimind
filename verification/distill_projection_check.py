"""Run the current PR's regression tests against pristine upstream and the exact candidate archive."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile


def main(root, sha):
    assert re.fullmatch("[0-9a-f]{40}",sha)
    root=root.resolve()
    base=root/"trees"/"baseline"
    tree=root/"trees"/("projection-"+sha[:8])
    tree.mkdir(exist_ok=True)
    with ZipFile(root/"sources"/("projection-"+sha[:8]+".zip")) as z:
        assert z.comment.decode()==sha and all((tree/x.filename).resolve().is_relative_to(tree) for x in z.infolist())
        z.extractall(tree)
    out=root/"results"/"distill-projection"
    def run(tag,cwd,argv,expected):
        p=subprocess.run([sys.executable,"-B",*map(str,argv)],cwd=cwd,
                         env=dict(os.environ,PYTHONPATH=str(cwd),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                         capture_output=True,text=True,encoding="utf-8",errors="replace")
        log=p.stdout+p.stderr
        (out/(tag+"-"+sha[:8]+".log")).write_text(log,encoding="utf-8")
        if p.returncode!=expected:raise RuntimeError(log[-3500:])
        return log
    test=tree/"tests"/"test_distillation_positions.py"
    red=run("red",base,[test,"-v"],1)
    assert "Ran 6 tests" in red and "ModuleNotFoundError" not in red and "ImportError" not in red
    green=run("green",tree,[test,"-v"],0)
    assert "Ran 6 tests" in green and "OK" in green
    cli=run("cli",tree,[root/"validation-inputs"/"distillation_positions_cli.py",base,tree,out],0)
    proof={"candidate":sha,"red":1,"green":0,"tests":6,"cli":json.loads(cli.strip().splitlines()[-1])}
    (out/("cpu-"+sha[:8]+".json")).write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(proof,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
