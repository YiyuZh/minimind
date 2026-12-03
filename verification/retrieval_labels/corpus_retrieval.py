"""Build a BM25 paragraph index for DRCD dev and export a stratified native MiniMind fixture."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import unicodedata

TOKEN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+|[a-z0-9]+")
STRATA = ("rank_1", "rank_2_3", "missing_string_present", "missing_string_absent")


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def terms(text):
    for group in TOKEN.findall(norm(text)):
        if len(group) == 1 or group.isascii():
            yield group
        else:
            yield from (group[i:i+2] for i in range(len(group)-1))


class BM25:
    def __init__(self, passages):
        self.postings = defaultdict(list)
        self.length = {}
        for pid, text in passages.items():
            counts = Counter(terms(text))
            self.length[pid] = sum(counts.values())
            for term, freq in counts.items():
                self.postings[term].append((pid,freq))
        self.mean_length = sum(self.length.values()) / len(self.length)
        self.tie = {pid:hashlib.sha256(pid.encode()).digest() for pid in passages}

    def search(self, question, k):
        values = defaultdict(float)
        for term in sorted(set(terms(question))):
            hits = self.postings.get(term, ())
            idf = math.log1p((len(self.length) - len(hits) + 0.5) / (len(hits) + 0.5))
            for pid, freq in hits:
                scaling = 1.2 * (0.25 + 0.75 * self.length[pid] / self.mean_length)
                values[pid] += idf * freq * 2.2 / (freq + scaling)
        return heapq.nsmallest(k, values, key=lambda pid:(-values[pid], self.tie[pid]))


def measure(file, fixture=None, overlap_cases=None):
    raw = file.read_bytes()
    collection = json.loads(raw)
    passages = {}
    questions = []
    question_ids = set()
    for article in collection["data"]:
        for entry in article["paragraphs"]:
            pid = "drcd/" + str(entry["id"])
            assert pid not in passages
            passages[pid] = entry["context"]
            for item in entry["qas"]:
                assert item["id"] not in question_ids
                question_ids.add(item["id"])
                answers = sorted({a["text"].strip() for a in item["answers"] if a["text"].strip() and a["text"].strip() in entry["context"]})
                if answers:
                    questions.append((item["id"], item["question"], pid, answers))
    search = BM25(passages)
    bins = {k:Counter() for k in (1,3,10)}
    groups = defaultdict(list)
    ranks = hashlib.sha256()
    for qid, text, gold, answers in sorted(questions):
        ranked = search.search(text, 10)
        ranks.update((json.dumps([qid,ranked],separators=(",",":"))+"\n").encode())
        for k,b in bins.items():
            docs = ranked[:k]
            hit = gold in docs
            seen = any(a in passages[pid] for a in answers for pid in docs)
            b.update({"questions":1, "annotated_paragraph":hit,"annotated_missing":not hit,
                      "answer_text_with_annotated_missing":seen and not hit, "fewer_than_k":len(docs)<k})
            if k == 3:
                group = STRATA[0] if ranked and gold==ranked[0] else STRATA[1] if hit else STRATA[2] if seen else STRATA[3]
                case = {"id":qid, "question":text, "answers":answers, "support_ids":[gold], "abstain":"资料不足",
                        "passages":[{"id":pid,"text":passages[pid]} for pid in docs]}
                groups[group].append(case)
                if overlap_cases is not None and group == STRATA[2]:
                    overlap_cases[qid] = case
    selected = []
    manifest = {}
    for group in STRATA:
        rows = sorted(groups[group],key=lambda row:hashlib.sha256(("drcd-public/"+row["id"]).encode()).digest())[:4]
        assert len(rows)==4
        manifest[group] = [r["id"] for r in rows]
        selected.extend(rows)
    payload = "".join(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n" for row in selected).encode()
    if fixture:
        fixture.write_bytes(payload)
    return {"file_sha256":hashlib.sha256(raw).hexdigest(),"version":collection["version"],"articles":len(collection["data"]),
            "passages":len(passages),"questions":len(question_ids),"questions_with_verbatim_span":len(questions),
            "recall":{str(k):dict(b) for k,b in bins.items()},"ranked_ids_sha256":ranks.hexdigest(),
            "top3_strata":{k:len(groups[k]) for k in STRATA},"native_sample":manifest,
            "native_fixture_sha256":hashlib.sha256(payload).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--fixture",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    out = measure(args.dataset,args.fixture)
    text = json.dumps(out,ensure_ascii=False,indent=2)+"\n"
    if args.output:args.output.write_bytes(text.encode())
    print(text,end="")
