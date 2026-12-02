"""Freeze aligned ranges of the official native distillation dataset without publishing its rows."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


REVISION = "913a714cf00e7a36f6e71a807dadce034eafdf84"
SIZE = 1739201170
WINDOW = 256 * 1024
URL = f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{REVISION}/sft_t2t_mini.jsonl"


def fetch(i):
    start = i*(SIZE-WINDOW)//7
    stop = start+WINDOW-1
    request = Request(f"{URL}?download=true&distill_window={start}",
                      headers={"Range":f"bytes={start}-{stop}", "User-Agent":"MiniMind supervised token measurement"})
    with urlopen(request, timeout=60) as resp:
        assert resp.status == 206 and resp.headers["Content-Range"] == f"bytes {start}-{stop}/{SIZE}"
        data = resp.read(WINDOW+1)
    assert len(data) == WINDOW
    lines = data.split(b"\n")
    lines = lines[int(start != 0):(-1 if stop < SIZE-1 else None)]
    rows = [line for line in lines if line.strip()]
    assert all(isinstance(json.loads(line)["conversations"], list) for line in rows)
    return {"start":start,"end":stop,"complete_rows":len(rows),"range_sha256":hashlib.sha256(data).hexdigest()}, rows


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        windows = list(pool.map(fetch, range(8)))
    data = b"".join(line+b"\n" for _, rows in windows for line in rows)
    manifest = {"revision":REVISION,"url":URL,"bytes":SIZE,
                "lfs_sha256":"abb1e76b2056e14728beb78db96b7b3c491a0bef1ed3e34a9b381b28f29fa518",
                "windows":[w for w,_ in windows],"sample_sha256":hashlib.sha256(data).hexdigest(),
                "rows":sum(len(rows) for _,rows in windows)}
    (output/"distill-official-sample.jsonl").write_bytes(data)
    (output/"distill-official-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(manifest["rows"], manifest["sample_sha256"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
