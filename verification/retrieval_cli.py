"""Exercise the real CLI against offline native and Transformers checkpoints."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    baseline, tree, work = map(Path, sys.argv[1:])
    sys.path.insert(0, str(tree))
    import datasets  # Windows loads pyarrow before torch.
    import torch
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from model.model_lora import apply_lora, save_lora

    torch.set_num_threads(1)
    torch.manual_seed(42)
    cases = tree / "dataset" / "retrieval_eval_example.jsonl"
    report = work / "retrieval-cli-example.json"
    base_args = ["eval_llm.py","--retrieval_eval",str(cases),str(report),"--retrieval_k","2",
                 "--max_new_tokens","2","--device","cpu"]
    def run(cwd, extra):
        return subprocess.run([sys.executable,*base_args,*extra],cwd=cwd,
                              env=dict(os.environ,PYTHONPATH=str(cwd),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                              text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)

    old = run(baseline, [])
    assert old.returncode == 2 and "unrecognized arguments: --retrieval_eval" in old.stdout and not report.exists(), old.stdout
    tok = AutoTokenizer.from_pretrained(str(tree/"model"),local_files_only=True)
    native = work/"tiny-native"
    native.mkdir()
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=64,num_hidden_layers=1))
    torch.save(model.state_dict(),native/"pretrain_ci_64.pth")
    apply_lora(model, rank=2)
    save_lora(model, native/"adapter_ci_64.pth")
    hf = work/"tiny-hf"
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_positions=512,n_layer=1,n_head=2,n_embd=32,
                               bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)).save_pretrained(hf)
    tok.save_pretrained(hf)
    result = {"baseline_exit":old.returncode}
    native_args = ["--weight","pretrain_ci","--save_dir",str(native),"--hidden_size","64","--num_hidden_layers","1"]
    instruction = work/"instruction.txt"
    instruction.write_text("Use the records. Answer {abstain} when information is missing.", encoding="utf-8")
    for name, cli, prompt_format in (("native",native_args,"plain"),
                                     ("native_chat",[*native_args,"--retrieval_prompt","chat"],"chat"),
                                     ("native_lora",[*native_args,"--lora_weight","adapter_ci","--lora_rank","2"],"plain"),
                                     ("transformers",["--load_from",str(hf),"--retrieval_instruction",str(instruction)],"chat")):
        p = run(tree,cli)
        assert p.returncode == 0, p.stdout
        data = json.loads(report.read_text(encoding="utf-8"))
        s = data["summary"]
        assert s["retrieval"] == {"cases":5,"cases_with_sources":4,"found_sources":4,"annotated_sources":5,"complete_cases":3}
        assert s["generation"]["calls"] == 11 and len(data["cases"]) == 5
        assert data["settings"]["cases_sha256"] == hashlib.sha256(cases.read_bytes()).hexdigest()
        assert data["settings"]["prompt_format"] == prompt_format
        assert all(record["output_tokens"]<=2 for c in data["cases"] for record in c["runs"].values())
        assert all(s["candidate_preferences"][mode]["scored_pairs"]==1 for mode in ("ranked","reversed"))
        assert len(data["candidate_scores"])==1
        pair = data["candidate_scores"][0]
        rows = {row["id"]: row for row in data["cases"]}
        margins = {}
        for mode in ("ranked","reversed"):
            margins[mode] = []
            for i, world in enumerate(pair[mode]):
                assert len(world["scores"])==2
                assert all(v["tokens_including_eos"]==2 and math.isfinite(v["log_probability"]) for v in world["scores"])
                correct, other = world["scores"][i], world["scores"][1-i]
                margins[mode].append(correct["log_probability"] - other["log_probability"])
            assert math.isclose(pair["log_odds_shift"][mode], sum(margins[mode]), abs_tol=1e-8)
        assert s["paired_orders"] == {
            "eligible_pairs": 1, "scored_pairs": 1,
            "generated_exact": int(all(rows[key]["runs"][mode]["exact_answer"] for key in pair["case_ids"] for mode in margins)),
            "preferred": int(all(min(values) > 0 for values in margins.values())),
            "positive_log_odds_shift": int(all(sum(values) > 0 for values in margins.values())),
        }
        if name=="transformers":
            assert data["settings"]["instruction"]==instruction.read_text(encoding="utf-8")
            raw_prompt=data["cases"][0]["runs"]["ranked"]["prompt"]
            assert "<|im_start|>system" in raw_prompt and "Use the records. Answer 资料不足" in raw_prompt
        result[name] = {"exit":p.returncode,"summary":s,"prompt_format":prompt_format,
                        "first_input_tokens":data["cases"][0]["runs"]["ranked"]["input_tokens"]}
        report.unlink()
    assert result["native_chat"]["first_input_tokens"] > result["native"]["first_input_tokens"]
    # Read the same two sources with a different question, then change the facts.
    # Independent rows in the example keep their previous CLI regression above.
    fixtures = [json.loads(line) for line in cases.read_text(encoding="utf8").splitlines()][:2]
    crossed = []
    for i, row in enumerate(fixtures):
        crossed.extend([dict(row, query_pair_id=f"world-{i}"),
                        dict(row, id=f"lake-{i}", pair_id="lake", query_pair_id=f"world-{i}",
                             question="镜湖馆的取件柜编号是多少？", support_ids=["lake"], answers=[fixtures[1-i]["answers"][0]])])
    paired = work/"crossed-queries.jsonl"
    paired.write_text("\n".join(json.dumps(row,ensure_ascii=False) for row in crossed)+"\n", encoding="utf8")
    base_args[2] = str(paired)
    result["crossed_queries"] = {}
    for name, extra in (("native",native_args), ("transformers",["--load_from",str(hf)])):
        completed = run(tree,extra)
        assert completed.returncode == 0, completed.stdout
        data = json.loads(report.read_bytes())
        assert data["summary"]["changed_queries"]["paired_orders"]["scored_pairs"] == 2
        assert data["summary"]["paired_orders"]["scored_pairs"] == 2
        seen = {}
        for axis in ("candidate_scores","query_candidate_scores"):
            for group in data[axis]:
                for mode in ("ranked","reversed"):
                    for rowid, world in zip(group["case_ids"],group[mode],strict=True):
                        values = dict(zip(group["candidates"],world["scores"],strict=True))
                        key = (rowid,mode)
                        if axis == "candidate_scores": seen[key] = values
                        else: assert seen[key] == values
        assert len(seen) == 8
        rows = {row["id"]:row for row in data["cases"]}
        completed_pairs = repeated = refusals = 0
        for group in data["query_candidate_scores"]:
            per_mode = [[rows[rid]["runs"][mode] for rid in group["case_ids"]] for mode in ("ranked","reversed")]
            if any(run["finish"]=="length" for seq in per_mode for run in seq): continue
            completed_pairs += 1
            refusals += all(r["abstained"] for seq in per_mode for r in seq)
            repeated += all(a["answer"]==b["answer"] and bool(a["answer"]) and not a["abstained"] and not b["abstained"]
                            for a,b in per_mode)
        assert data["summary"]["changed_queries"]["repeated_answers"] == dict(
            completed_pairs=completed_pairs,same_nonabstaining_answer=repeated,always_abstained=refusals)
        result["crossed_queries"][name] = dict(queries=2,facts=2,identical_row_order_scores=len(seen))
        report.unlink()
    result["cited_responses"] = {}
    for name, extra in (("native",native_args),("transformers",["--load_from",str(hf)])):
        completed = run(tree,[*extra,"--retrieval_citations"])
        assert completed.returncode == 0, completed.stdout
        data = json.loads(report.read_bytes())
        assert data["settings"]["retrieval_citations"] and "sources" in data["settings"]["instruction"]
        grouped = data["summary"]["changed_queries"]["paired_orders"]
        assert grouped["eligible_pairs"] == 2 and grouped["scored_pairs"] == 0
        for mode in ("ranked","reversed","without_support"):
            runs = [c["runs"][mode] for c in data["cases"]]
            counts = data["summary"]["citations"][mode]
            assert counts["conditions"] == len(runs) == 4
            assert counts["valid_json_response"] == sum(r["citation_status"]=="valid" for r in runs)
            assert counts["answer_and_sources_exact"] == sum(r["answer_and_sources_exact"] for r in runs)
            assert counts["cited_unseen_source"] == sum(bool(r["unknown_source_ids"]) for r in runs)
            assert all("raw" in r and "cited_source_ids" in r for r in runs)
        result["cited_responses"][name] = dict(cases=len(data["cases"]),paired_denominator=grouped["eligible_pairs"],
                                               answers_and_sources_exact=grouped["answer_and_sources_exact"])
        report.unlink()
    enough = {"id": "target", "question": "Which value is registered?", "answers": ["2"], "support_ids": ["record"],
              "sufficiency_pair_id": "one-row", "passages": [{"id": "record", "text": "Target value 2."}]}
    missing = dict(enough, id="neighbor", passages=[{"id": "other", "text": "Neighbor value 7."}])
    equal_file = work/"equal-count.jsonl"
    equal_file.write_text("\n".join(json.dumps(row) for row in (enough,missing))+"\n", encoding="utf8")
    base_args[2] = str(equal_file)
    result["matched_sufficiency"] = {}
    for name, extra in (("native",native_args), ("transformers",["--load_from",str(hf)])):
        completed = run(tree,[*extra,"--retrieval_citations"])
        assert completed.returncode == 0, completed.stdout
        data = json.loads(report.read_bytes())
        paired = data["summary"]["sufficiency_pairs"]
        counts = paired["by_passage_count"]["1"]
        a, b = (row["runs"]["ranked"] for row in data["cases"])
        assert paired["annotated_pairs"] == paired["eligible_pairs"] == counts["pairs"] == 1
        assert counts["both_correct"] == int(a["exact_answer"] and b["abstained"])
        assert counts["grounded_answer_and_empty_refusal"] == int(a["answer_and_sources_exact"] and b["empty_source_abstention"])
        assert all(row["runs"]["ranked"] == row["runs"]["reversed"] for row in data["cases"])
        result["matched_sufficiency"][name] = counts
        report.unlink()
    label_file = work/"external-source-ids.jsonl"
    sample = {"id": "lookup", "question": "Which value?", "answers": ["2"], "support_ids": ["archive/key-99"],
              "passages": [{"id": "archive/key-07", "text": "neighbor"}, {"id": "archive/key-99", "text": "value 2"}]}
    label_file.write_text(json.dumps(sample)+"\n", encoding="utf8")
    base_args[2] = str(label_file)
    result["local_citations"] = {}
    for name, extra in (("native",native_args), ("transformers",["--load_from",str(hf)])):
        def citation_report(*mode):
            completed = run(tree,[*extra,"--retrieval_citations",*mode])
            assert completed.returncode == 0, completed.stdout
            data = json.loads(report.read_bytes())
            report.unlink()
            return data

        original = citation_report()
        assert original == citation_report("source")
        data = citation_report("local")
        row = data["cases"][0]
        assert data["settings"]["retrieval_citation_labels"] == "local"
        assert row["citation_labels"] == {"A":"archive/key-07","B":"archive/key-99"}
        expected = (["[A] neighbor", "[B] value 2"], ["[B] value 2", "[A] neighbor"], ["[A] neighbor"])
        for mode, lines in zip(("ranked","reversed","without_support"),expected,strict=True):
            raw = row["runs"][mode]
            assert [l for l in raw["prompt"].splitlines() if l.startswith("[")] == lines
            assert "archive/key-" not in raw["prompt"] and "cited_labels" in raw
        assert data["summary"]["generation"]["calls"] == original["summary"]["generation"]["calls"] == 3
        result["local_citations"][name] = {"default_equal_to_source": True, "labels": row["citation_labels"], "conditions": 3}
    # Only one of the accepted values has its own evidence inside top-k.
    linked_file = work/"answer-specific-sources.jsonl"
    linked = {"id":"links","question":"Which waterway?", "passages":sample["passages"],
              "answer_support_sets":{"canal":[["archive/key-99"]],"absent-reference":[["archive/hidden"]]}}
    linked_file.write_text(json.dumps(linked)+"\n",encoding="utf8")
    base_args[2] = str(linked_file)
    result["answer_support_sets"] = {}
    for name, extra in (("native",native_args), ("transformers",["--load_from",str(hf)])):
        completed = run(tree,[*extra,"--retrieval_citations","local"])
        assert completed.returncode == 0, completed.stdout
        data = json.loads(report.read_bytes())
        report.unlink()
        row = data["cases"][0]
        assert row["answers"] == ["canal","absent-reference"] and row["found_support_ids"] == ["archive/key-99"]
        assert row["runs"]["without_support"]["source_ids"] == ["archive/key-07"]
        for order, trial in row["runs"].items():
            assert "absent-reference" not in trial["prompt"] and "archive/" not in trial["prompt"]
            can_answer = trial["answer"] == "canal" and "archive/key-99" in trial["source_ids"]
            assert trial["answer_supported_by_passages"] == can_answer
            assert trial["answer_and_sources_exact"] == (can_answer and trial["citations_exact"])
            crossed = trial["exact_answer"] and trial["citations_exact"] and not trial["answer_and_sources_exact"]
            assert data["summary"]["citations"][order]["crossed_answer_and_sources"] == int(crossed)
        result["answer_support_sets"][name] = {"accepted":len(row["answers"]),"visible_sources":row["found_support_ids"],
                                              "conditions":len(row["runs"])}
    raw_spans = work / "ranked-excerpts.jsonl"
    compiled = work / "span-cases.jsonl"
    base = {"question": "What number is assigned to the East counter?", "sufficiency_pair_id": "window",
            "answer_spans": {"4": [{"source_id": "counter", "start": 9, "text": "East: 4"}]}}
    positive = dict(base, id="included", passages=[{"source_id": "counter", "start": 9, "text": "East: 4"}])
    clipped = dict(base, id="excluded", passages=[{"source_id": "counter", "start": 0, "text": "West: 4"}])
    no_answer = {"id":"unanswerable","question":"What are the opening hours?","passages":clipped["passages"],"answer_spans":{}}
    raw_spans.write_text("\n".join(json.dumps(row) for row in (positive, clipped, no_answer))+"\n", encoding="utf-8-sig")
    subprocess.run([sys.executable, str(tree/"scripts/prepare_retrieval_spans.py"), str(raw_spans), str(compiled)],
                   cwd=tree, check=True)
    base_args[2] = str(compiled)
    result["offset_citations"] = {}
    for name, extra in (("native", native_args), ("transformers", ["--load_from", str(hf)])):
        completed = run(tree, [*extra,"--retrieval_citations","local"])
        assert completed.returncode == 0, completed.stdout
        data = json.loads(report.read_bytes())
        report.unlink()
        first, second, empty = data["cases"]
        assert empty["support_ids"] == [] and empty["answers"] == []
        assert data["summary"]["unanswerable"]["cases"] == 1
        assert first["found_support_ids"] == ["counter@9-16"] and second["found_support_ids"] == []
        assert first["citation_labels"] == {"A":"counter@9-16"} and second["citation_labels"] == {"A":"counter@0-7"}
        assert first["runs"]["without_support"]["source_ids"] == []
        assert second["runs"]["without_support"]["source_ids"] == ["counter@0-7"]
        assert data["summary"]["sufficiency_pairs"]["eligible_pairs"] == 1
        assert data["settings"]["cases_sha256"] == hashlib.sha256(compiled.read_bytes()).hexdigest()
        result["offset_citations"][name] = {"complete": data["summary"]["retrieval"]["complete_cases"],
                                            "unanswerable": data["summary"]["unanswerable"]["cases"],
                                            "pairs": data["summary"]["sufficiency_pairs"]["eligible_pairs"]}
    training = work / "sft-grounded.jsonl"
    exporter = tree / "scripts/prepare_retrieval_sft.py"
    command = [sys.executable, str(exporter), str(compiled), str(training), "--order", "both",
               "--missing", "abstain", "--max-seq-len", "340"]
    created = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=True)
    counts = json.loads(created.stdout.strip().splitlines()[-1])
    assert counts == {"written": 3, "answered": 1, "abstained": 2, "skipped": 0}
    target_rows = [json.loads(line)["conversations"][-1]["content"] for line in training.read_bytes().splitlines()]
    assert [json.loads(t) for t in target_rows] == [
        {"sources": ["A"], "answer": "4"}, {"sources": [], "answer": "资料不足"}, {"sources": [], "answer": "资料不足"}]
    from dataset.lm_dataset import SFTDataset
    ds = SFTDataset(str(training), tok, max_length=340)
    active = []
    for i, target in enumerate(target_rows):
        _, labels = ds[i]
        tokens = labels[labels != -100].tolist()
        assert target in tok.decode(tokens) and tokens[-len(ds.eos_id):] == ds.eos_id
        active.append(len(tokens))
    before = training.read_bytes()
    too_short = subprocess.run([*command[:-1], "2"], cwd=tree, capture_output=True, text=True)
    assert too_short.returncode and "training tokens, exceeding 2" in too_short.stderr and training.read_bytes() == before
    result["sft_export"] = {"counts": counts, "active_target_tokens": active, "overlength_preserved": True}
    bridge = {"source_id": "index", "start": 0, "text": "East uses the blue register"}
    value = {"source_id": "register", "start": 0, "text": "The blue register lists counter 4"}
    other = {"source_id": "west", "start": 0, "text": "West uses the green register"}
    grouped = {"question": "Which counter is assigned to East?", "answer_span_sets": {"4": [[bridge, value]]}}
    source_rows = [dict(grouped, id="complete", passages=[bridge, value]),
                   dict(grouped, id="partial", passages=[other, value])]
    raw_spans.write_text("".join(json.dumps(item) + "\n" for item in source_rows), encoding="utf8")
    subprocess.run([sys.executable, str(tree/"scripts/prepare_retrieval_spans.py"), str(raw_spans), str(compiled)],
                   cwd=tree, check=True)
    run_export = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=True)
    counts = json.loads(run_export.stdout.strip().splitlines()[-1])
    assert counts == {"written": 4, "answered": 1, "abstained": 1, "skipped": 0}
    labels = [json.loads(json.loads(line)["conversations"][-1]["content"]) for line in training.read_bytes().splitlines()]
    assert labels == [{"sources": ["A", "B"], "answer": "4"}] * 2 + [{"sources": [], "answer": "资料不足"}] * 2
    completed = run(tree, [*native_args, "--retrieval_citations", "local"])
    assert completed.returncode == 0, completed.stdout
    evaluated = json.loads(report.read_bytes())
    assert evaluated["summary"]["retrieval"]["complete_cases"] == 1
    result["joint_span_export"] = {"counts": counts, "targets": labels, "complete_cases": 1}
    print(json.dumps(result))


if __name__=="__main__":
    main()
