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
    all_ok = all(case["baseline"]["expected"] and case["candidate"]["expected"] for case in result["cases"].values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
