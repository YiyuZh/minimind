"""Package the generated receipts. Keep weights, host paths, and raw runner logs on the training machine."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

def archive(study, folder, patterns, dest, cli=None):
    sources = sorted(p for pattern in patterns for p in (study / folder).glob(pattern))
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for source in sources:
            info = zipfile.ZipInfo(source.name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if source.suffix == ".gz" else zipfile.ZIP_DEFLATED
            data = source.read_bytes()
            if source.name.endswith("-direct.json"):
                tag = source.name.removesuffix("-direct.json")
                assert hashlib.sha256(data).hexdigest() == cli[tag]["original_sha256"]
                report = json.loads(data)
                for name in ("load_from", "save_dir"):
                    del report["settings"][name]
                data = (json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                cli[tag]["public_sha256"] = hashlib.sha256(data).hexdigest()
            target.writestr(info, data)
    tmp.replace(dest)
    return len(sources)


def main(study, output):
    output.mkdir(exist_ok=True, parents=True)
    for name in ("layout", "training", "evaluation", "scalar", "mechanism", "preflight-lengths"):
        shutil.copyfile(study / (name + ".json"), output / (name + ".json"))
    for name in ("held.jsonl", "held-renamed.jsonl"):
        shutil.copyfile(study / "inputs" / name, output / name)
    receipts = json.loads((study / "scalar.json").read_bytes())["full_cli"]
    cli = {tag: {"original_sha256": v["report"]} for tag, v in receipts.items()}
    for folder, patterns, file, count in (
            ("reports", ["*.json.gz"], "model-reports.zip", 36),
            ("traces", ["*.json"], "training-traces.zip", 25),
            ("scalar", ["*-proof.json.gz", "*-direct.json"], "scalar-witnesses.zip", 23),
            ("mechanism", ["*.json.gz"], "source-interventions.zip", 7)):
        assert archive(study, folder, patterns, output / file, cli) == count, folder
    (output / 'cli-public-digests.json').write_bytes((json.dumps(cli, indent=2) + '\n').encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.study, a.output)
