"""Bundle completed model outputs and traces without weights or local command paths."""
import argparse
import gzip
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED


def pack(out, name, files):
    files = list(files)
    path = out/name
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for target, source in sorted(files):
            content = source.read_bytes()
            decoded = gzip.decompress(content) if target.endswith(".gz") else content
            json.loads(decoded)
            folded = decoded.lower().replace(b"\\\\", b"/")
            assert re.search(rb'(?i)[a-z]:[/\\]|/(?:home|users)/[^/"]+/', folded) is None, target
            entry = ZipInfo(target, date_time=(2026,12,2,0,0,0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_STORED if target.endswith(".gz") else ZIP_DEFLATED
            z.writestr(entry, content)
    tmp.replace(path)
    print(name, len(files), path.stat().st_size)


def copy(src, dst):
    dst.write_bytes(src.read_bytes())


def bundle(study, out, stage):
    out.mkdir(exist_ok=True, parents=True)
    if stage == "retrieval":
        ev = json.loads((study/"evaluation.json").read_bytes())
        tr = json.loads((study/"training.json").read_bytes())
        assert len(ev["panels"]) == 43 and len(tr["runs"]) == 23 and len(ev["direct"]) == 2
        for name in ("training.json", "layout.json", "evaluation.json"):
            copy(study/name, out/name)
        for name in ("held-main.jsonl", "held-cycle.jsonl", "held-new_ids.jsonl"):
            copy(study/"inputs"/name, out/name)
        files = [tag.replace("/", "-")+".json.gz" for tag in ev["panels"]]
        pack(out, "retrieval-reports.zip", [(n, study/"reports"/n) for n in files])
        pack(out, "retrieval-traces.zip", [(tag+".json", study/"traces"/(tag+".json")) for tag in tr["runs"]])
        pack(out, "native-commands.zip", [(tag+".json.gz", study/"direct"/(tag+".json.gz")) for tag in ev["direct"]])
    elif stage == "pretraining":
        a = study/"pretraining"
        tr = json.loads((a/"training.json").read_bytes())["fits"]
        ev = json.loads((a/"evaluation.json").read_bytes())["models"]
        assert len(tr) == 9 and len(ev) == 10
        for name in ("training.json", "layout.json", "evaluation.json"):
            copy(a/name, out/("pretrain-"+name))
        copy(study/"pt-inputs/cloze.jsonl", out/"cloze.jsonl")
        pack(out, "pretraining-traces.zip", [(k+".json", a/"trials"/k/"steps.json") for k in tr])
        pack(out, "pretraining-reports.zip", [(k+".json.gz", a/"reports"/(k+".json.gz")) for k in ev])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["retrieval", "pretraining"])
    args = parser.parse_args()
    bundle(args.study, args.out, args.stage)
