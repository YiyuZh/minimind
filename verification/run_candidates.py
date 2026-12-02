from pathlib import Path
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
BASE = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
CASES = {
    "fix/agent-reward-fact-count": "test_agent_reward_facts.py",
    "fix/unit-conversion": "test_unit_tools.py",
    "fix/eval-offered-tools": "test_eval_offered_tools.py",
    "fix/empty-sft-loss": "test_empty_causal_loss.py",
    "submit/chat-token-usage": "test_chat_token_usage.py",
    "submit/pretrain-document-boundaries": "test_pretrain_document_boundaries.py",
    "submit/distillation-supervised-logits": "test_distillation_positions.py",
}


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def run_suite(tree, name, filename, needs_failure):
    env = dict(os.environ, PYTHONPATH=str(tree))
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", filename, "-v"],
                            cwd=tree, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout
    (RESULTS / f"{name}.log").write_text(log, encoding="utf-8")
    summary = [line for line in log.splitlines() if line.startswith(("Ran ", "FAILED", "OK", "FAIL:", "ERROR:", "AssertionError", "TypeError:"))]
    print(f"\n{name}\n" + "\n".join(summary), flush=True)
    counts = re.search(r"^Ran (\d+) tests?", log, re.MULTILINE)
    load_error = "_FailedTest" in log or "ModuleNotFoundError:" in log or "ImportError:" in log
    ok = bool(counts) and not load_error and (result.returncode != 0 if needs_failure else result.returncode == 0)
    if not ok:
        print(log[-17000:], flush=True)
    return {"exit_code": result.returncode, "tests": int(counts[1]) if counts else 0, "expected": ok, "summary": summary}


def entrypoint(tree, kind, cache):
    env = dict(os.environ, PYTHONPATH=str(tree))
    completed = subprocess.run([sys.executable, str(HERE / "entrypoint_evidence.py"), kind, str(cache)],
                               cwd=tree, env=env, text=True, stdout=subprocess.PIPE, check=True)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    print(f"{kind} ({tree.name}): " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    result = {"base": BASE, "python": sys.version, "platform": platform.platform(),
              "packages": {k: importlib.metadata.version(k) for k in ["torch", "transformers", "datasets", "openai", "streamlit"]},
              "cases": {}}
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for branch, test in CASES.items():
            short = branch.split("/")[-1]
            git("fetch", "--no-tags", "--depth=6", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
            sha = git("rev-parse", f"refs/remotes/origin/{branch}")
            candidate = work / short
            baseline = work / f"{short}-before"
            git("worktree", "add", "--detach", str(candidate), sha)
            git("worktree", "add", "--detach", str(baseline), BASE)
            (baseline / "tests").mkdir(exist_ok=True)
            shutil.copy2(candidate / "tests" / test, baseline / "tests" / test)
            result["cases"][branch] = {"sha": sha, "baseline": run_suite(baseline, short + "-before", test, True),
                                       "candidate": run_suite(candidate, short + "-after", test, False)}
            (RESULTS / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        grouped_branch = "submit/tool-use-consistency"
        git("fetch", "--no-tags", "--depth=6", "origin", f"+refs/heads/{grouped_branch}:refs/remotes/origin/{grouped_branch}")
        grouped_sha = git("rev-parse", "refs/remotes/origin/" + grouped_branch)
        grouped = work / "tool-use-consistency"
        git("worktree", "add", "--detach", str(grouped), grouped_sha)
        result["grouped_tool_pr"] = {"sha": grouped_sha, "suite": run_suite(grouped, "tool-use-final", "test_*.py", False)}
        data_ref = "refs/heads/submit/agent-target-consistency"
        git("fetch", "--no-tags", "--depth=4", "origin", data_ref)
        data_sha = git("rev-parse", "FETCH_HEAD")
        data = work / "agent-target-consistency"
        git("worktree", "add", "--detach", str(data), data_sha)
        result["data_pr"] = {"sha": data_sha, "suite": run_suite(data, "data-targets", "test_*.py", False)}
        git("fetch", "--no-tags", "--depth=4", "origin", "refs/heads/submit/retrieval-evaluation")
        retrieval_sha = git("rev-parse", "FETCH_HEAD")
        retrieval = work / "retrieval-evaluation"
        git("worktree", "add", "--detach", str(retrieval), retrieval_sha)
        cli_check = subprocess.run([sys.executable, str(HERE / "retrieval_cli.py"), str(work / "unit-conversion-before"),
                                    str(retrieval), str(work)], text=True, stdout=subprocess.PIPE, check=True)
        result["retrieval_pr"] = {"sha": retrieval_sha, "cli": json.loads(cli_check.stdout.strip().splitlines()[-1]),
                                  "suite": run_suite(retrieval, "retrieval-evaluation", "test_*.py", False)}
        position_cli = subprocess.run([sys.executable, str(HERE / "distillation_positions_cli.py"),
                                       str(work / "distillation-supervised-logits-before"),
                                       str(work / "distillation-supervised-logits"), str(work)],
                                      text=True, stdout=subprocess.PIPE, check=True)
        result["distillation_cli"] = json.loads(position_cli.stdout.strip().splitlines()[-1])
        pretrain_cli = subprocess.run([sys.executable, str(HERE / "pretrain_rotation_cli.py"),
                                      str(work / "pretrain-document-boundaries"), str(work / "pretrain-cli")],
                                     text=True, stdout=subprocess.PIPE, check=True)
        result["pretrain_rotation_cli"] = json.loads(pretrain_cli.stdout.strip().splitlines()[-1])
        pretrain_tree = work / "pretrain-document-boundaries"
        boundary_cli = subprocess.run([sys.executable, str(HERE / "pretrain_boundary_eval_cli.py"),
                                       str(pretrain_tree), str(work / "pretrain-eval-cli")],
                                      text=True, stdout=subprocess.PIPE, check=True)
        result["pretrain_boundary_eval"] = {
            "cli": json.loads(boundary_cli.stdout.strip().splitlines()[-1]),
            "suite": run_suite(pretrain_tree, "pretrain-boundary-eval", "test_pretrain_boundary_eval.py", False),
        }
        assert result["pretrain_boundary_eval"]["suite"]["expected"]
        combined = work / "combined-contributions"
        git("worktree", "add", "--detach", str(combined), BASE)
        heads = [grouped_sha, result["cases"]["fix/empty-sft-loss"]["sha"], result["cases"]["submit/chat-token-usage"]["sha"],
                 data_sha, result["cases"]["submit/pretrain-document-boundaries"]["sha"], retrieval_sha,
                 result["cases"]["submit/distillation-supervised-logits"]["sha"]]
        for head in heads:
            patch = subprocess.check_output(["git", "diff", "--binary", BASE, head])
            subprocess.run(["git", "apply", "--3way", "--index", "-"], cwd=combined, input=patch, check=True)
        result["combined"] = {"heads": heads, "suite": run_suite(combined, "combined-contributions", "test_*.py", False)}
        results = {}
        for kind, short in (("rewards", "agent-reward-fact-count"), ("conversions", "unit-conversion"),
                            ("fixtures", "unit-conversion"), ("sdk", "eval-offered-tools"), ("issue", "empty-sft-loss"), ("numeric", "agent-reward-fact-count")):
            final_tree = work / short if kind == "issue" else grouped
            results[kind] = {part: entrypoint(tree, kind, work) for part, tree in (
                ("upstream", work / (short + "-before")), ("candidate", final_tree))}
        results["targets"] = entrypoint(data, "targets", work)
        targets = results["targets"]
        assert [targets[k] for k in ("rows", "labeled_rows", "distinct_labeled_inputs", "inputs_with_different_targets",
                                     "rows_in_these_inputs")] == [39988, 20000, 18711, 102, 568]
        assert targets["different_token_sequences"] == {"False": 1, "True": 1}
        assert targets["upstream_rewards_for_default_reply"] == {"3.0": 12, "0.5": 36}
        # Replay the author's open #888 data-window patch, both in isolation and with the native loss change.
        pr888 = "a067e2512c1178e6ccca67f3e0a9433c4e2fe18d"
        git("fetch", "--no-tags", "--depth=2", "https://github.com/jingyaogong/minimind.git", pr888)
        diff = subprocess.check_output(["git", "diff", pr888 + "^", pr888, "--", "dataset/lm_dataset.py"])
        for label, name in (("with_pr_888", "empty-sft-loss-before"), ("combined", "empty-sft-loss")):
            tree = work / name
            subprocess.run(["git", "apply", "-"], cwd=tree, input=diff, check=True)
            results["issue"][label] = entrypoint(tree, "issue", work)
        result["entrypoints"] = results
        (RESULTS / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        assert results["rewards"]["upstream"]["weather_twice"] > results["rewards"]["upstream"]["weather_once"]
        assert results["rewards"]["candidate"]["weather_twice"] == results["rewards"]["candidate"]["weather_once"]
        assert results["rewards"]["candidate"]["math_good"] > results["rewards"]["candidate"]["math_recovered"] > results["rewards"]["candidate"]["math_bad"]
        for key in ("implicit_thought_tool", "explicit_thought_tool"):
            assert results["rewards"]["upstream"][key]["executed"] == 1
            assert results["rewards"]["candidate"][key] == {"executed": 0, "unfinished": True, "reward": -0.5}
        assert results["rewards"]["upstream"]["implicit_thought_answer"]["reward"] > 0
        assert results["rewards"]["candidate"]["implicit_thought_answer"] == {"executed": 0, "unfinished": True, "reward": -0.5}
        assert results["rewards"]["candidate"]["visible_after_thought"] == {"executed": 1, "unfinished": False, "reward": 3.0}
        assert results["rewards"]["upstream"]["optional_clock_success"] == [True] * 8
        assert results["rewards"]["candidate"]["optional_clock_success"] == [True] * 3 + [False] * 5
        for side, matched, scores, wrong, equivalent in (("upstream", 0, [0.5, 0.5], 6462, 0),
                                                        ("candidate", 1421, [0.0, 2.5], 0, 6462)):
            numeric = results["numeric"][side]
            assert numeric["optional_time_rows"] == 9804
            assert (numeric["rows"], numeric["matched"], numeric["direct_wrong_and_correct"]) == (1426, matched, scores)
            assert numeric["temperature"] == {"exact": 6462, "hundred_higher": wrong, "opposite_sign": wrong,
                                              "equivalent_spelling": equivalent, "wrong_scale": 0}
            clocks = numeric["clock_targets"]
            current = side == "candidate"
            assert (clocks["labels"], clocks["mixed_rows"], clocks["extra_numeric_matches"]) == (6550, 4161, 0 if current else 5)
            equivalent_time = 6550 if current else 0
            wrong_prefix = 0 if current else 6550
            assert clocks["matches"] == {"wire": 6550, "iso": equivalent_time, "chinese_full": equivalent_time,
                                         "chinese_minute": equivalent_time, "no_date": 0, "different_day": 0,
                                         "different_second": 0, "fraction": wrong_prefix,
                                         "explicit_offset": wrong_prefix, "longer_year": wrong_prefix}
            receipts = numeric["clock_receipts"]
            assert receipts["UTC"]["datetime"] == ("2025-03-07 06:30:00" if current else "2025-03-07 14:30:00")
            assert receipts["Asia/Kathmandu"]["datetime"] == ("2025-03-07 12:15:00" if current else "2025-03-07 14:30:00")
            assert receipts["America/Los_Angeles"]["datetime"] == ("2025-03-06 22:30:00" if current else "2025-03-07 14:30:00")
            assert ("error" in receipts["Unknown/City"]) == current
        zones = ("Asia/Shanghai", "America/New_York", "Europe/London", "Asia/Tokyo", "Europe/Paris", "Australia/Sydney")
        assert all(results["numeric"]["upstream"]["clock_receipts"][z] == results["numeric"]["candidate"]["clock_receipts"][z]
                   for z in zones)
        for side, result_fixtures in results["fixtures"].items():
            assert result_fixtures["distinct"] == 29
            fixed = side == "candidate"
            for tool, total, old_demo in (("weather", 1465, 0), ("exchange", 1515, 0), ("translation", 1180, 187)):
                for surface in ("trainer", "cli", "web"):
                    matched = total if fixed or surface == "trainer" else old_demo
                    assert result_fixtures["counts"][tool][surface] == {"rows": total, "matched": matched}
                    assert result_fixtures["unknown_errors"][tool][surface] == fixed
        units = results["conversions"]["candidate"]
        assert units["rows"] == 39988 and units["train_matches"] == units["cli_matches"] == units["labeled"] == 1642
        assert results["conversions"]["upstream"]["train_matches"] < 1642
        for mode in ("stream", "nonstream"):
            assert "error" in results["sdk"]["candidate"][mode]["weather"]
            assert "error" not in results["sdk"]["upstream"][mode]["weather"]
        issue = results["issue"]
        assert not issue["upstream"]["finite"] and issue["candidate"]["loss"] == 0.0
        assert issue["upstream"]["supervised_targets"] == issue["candidate"]["supervised_targets"] == 0
        assert all(issue[k]["supervised_targets"] > 0 and issue[k]["finite"] for k in ("with_pr_888", "combined"))
        assert issue["with_pr_888"]["supervised_targets"] == issue["combined"]["supervised_targets"]
        assert abs(issue["with_pr_888"]["loss"] - issue["combined"]["loss"]) < 1e-5
    all_ok = result["retrieval_pr"]["suite"]["expected"] and result["data_pr"]["suite"]["expected"] and result["grouped_tool_pr"]["suite"]["expected"] and result["combined"]["suite"]["expected"] and all(
        case["baseline"]["expected"] and case["candidate"]["expected"] for case in result["cases"].values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
