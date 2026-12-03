"""Build equally budgeted leading and query-selected inputs without consulting the answer during selection."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

PREVIOUS = Path(__file__).resolve().parent.parent / "retrieval_answer_sources"
sys.path.insert(0, str(PREVIOUS))
from budget_windows import RESERVE, select_views
from real_train import EVALUATOR, TRAINER, archive_tree, read, save, sha

METHODS = ("leading", "query")


def write_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for row in rows))


def main(root, study, originals, coordinates, converter):
    trainer = archive_tree(root, "projection", TRAINER)
    evaluator = archive_tree(root, "bound", EVALUATOR)
    import datasets  # Load PyArrow before PyTorch on Windows.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(trainer / "model"), local_files_only=True)
    save_dir = study / "inputs"
    save_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(converter.parent))
    spec = importlib.util.spec_from_file_location("prepare_retrieval_spans", converter)
    utility = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utility)
    from eval_retrieval import read_cases, make_messages, CITATION_INSTRUCTION
    assert sha(Path(sys.modules["eval_retrieval"].__file__)) == sha(evaluator / "scripts/eval_retrieval.py")
    anchors = read(coordinates)
    old_plan = read(originals / "plan.json")
    combined = []
    labels = {}
    inventory = {}
    for method in METHODS:
        method_dir = save_dir / method
        method_dir.mkdir(exist_ok=True)
        for split in ("train", "held"):
            cases, digest = read_cases(originals / (split + ".jsonl"))
            assert digest == old_plan["files"][split + ".jsonl"]
            annotations, document_targets, case_info = [], [], []
            for row in cases:
                qid = row["sufficiency_pair_id"]
                refs = anchors[qid]
                def messages(question, texts):
                    docs = [{"id": chr(65 + i), "text": text} for i, text in enumerate(texts)]
                    return make_messages({"question": question, "abstain": row["abstain"]}, docs, CITATION_INSTRUCTION)
                texts = [item["text"] for item in row["passages"]]
                kept, _ = select_views(row["question"], texts, 340, tok, messages, method)
                spans = []
                for item, text, short in zip(row["passages"], texts, kept, strict=True):
                    short = short.strip()
                    position = text.index(short)
                    assert short and text.find(short, position + 1) < 0, (row["id"], item["id"])
                    spans.append({"source_id": item["id"], "start": refs["origins"][item["id"]] + position, "text": short})
                ids = [utility.chunk_id(utility.interval(s)) for s in spans]
                base = {k: row[k] for k in ("id", "question", "abstain", "answers", "sufficiency_pair_id")}
                annotations.append(dict(base, answer_spans=refs["answer_spans"], passages=spans))
                as_docs = [{"id": key, "text": s["text"]} for key, s in zip(ids, spans, strict=True)]
                targets = dict(base, passages=as_docs)
                if row["id"].endswith("-yes"):
                    index = [s["source_id"] for s in spans].index(row["support_ids"][0])
                    parent_key = ids[index]
                else:
                    assert document_targets[-1]["sufficiency_pair_id"] == qid
                    parent_key = document_targets[-1]["support_ids"][0]
                targets["support_ids"] = [parent_key]
                document_targets.append(targets)
                for order in ("ranked", "reversed"):
                    displayed = [{"id": chr(65+i), "text": s["text"]} for i, s in enumerate(spans)]
                    if order == "reversed":
                        displayed.reverse()
                    prompt = tok.apply_chat_template(make_messages(row, displayed, CITATION_INSTRUCTION),
                                                     tokenize=False, add_generation_prompt=True, open_thinking=False)
                    actual = len(tok.encode(prompt, add_special_tokens=False))
                    assert actual + RESERVE <= 340, (row["id"], method, order, actual)
                case_info.append({"id": row["id"], "pair": qid, "source": parent_key,
                                  "primary": row["answers"][0], "document_positive": row["id"].endswith("-yes")})
            annotated_file = method_dir / (split + "-spans.jsonl")
            native = method_dir / (split + "-grounded.jsonl")
            write_rows(annotated_file, annotations)
            utility.prepare(annotated_file, native)
            converted, _ = read_cases(native)
            for row, documentary, meta in zip(converted, document_targets, case_info, strict=True):
                assert row["passages"] == documentary["passages"]
                shown = {doc["id"] for doc in row["passages"]}
                links = row["answer_support_sets"]
                inside = [value for value, groups in links.items() if any(set(g) <= shown for g in groups)]
                meta.update(visible_answers=inside, grounded_positive=bool(inside),
                            primary_anchored=meta["primary"] in inside)
                if split == "held":
                    tagged = dict(row, id=method + "/" + row["id"], sufficiency_pair_id=method + "/" + row["sufficiency_pair_id"])
                    combined.append(tagged)
                    labels[tagged["id"]] = meta
            write_rows(method_dir / (split + ".jsonl"), document_targets)
            read_cases(method_dir / (split + ".jsonl"))
            inventory[method + "/" + split] = {"rows":len(case_info), "document_positives":sum(x["document_positive"] for x in case_info),
                   "any_annotated_value":sum(x["grounded_positive"] for x in case_info),
                   "primary_span":sum(x["primary_anchored"] for x in case_info)}
    combined_file = save_dir / "combined.jsonl"
    write_rows(combined_file, combined)
    rows, _ = read_cases(combined_file)
    assert len(rows) == 192 and len({row["id"] for row in rows}) == 192
    save(save_dir / "labels.json", labels)
    files = {p.relative_to(save_dir).as_posix(): sha(p) for p in sorted(save_dir.rglob("*.json*")) if p.name != "manifest.json"}
    save(save_dir / "manifest.json", {"sources": {"original_plan":sha(originals/"plan.json"), "coordinates":sha(coordinates),
         "converter":sha(converter), "window_selector":sha(PREVIOUS/"budget_windows.py"), "builder":sha(Path(__file__))},
         "inventory":inventory, "files":files})
    print(json.dumps(inventory), flush=True)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
