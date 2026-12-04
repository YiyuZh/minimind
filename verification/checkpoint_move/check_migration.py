"""Check each CLI outcome, the files it read, and equality after two resumed updates."""
import argparse
import json
from pathlib import Path


def check(root):
    reports = {name: json.loads((root / f"{name}.json").read_text(encoding="utf8"))
               for name in ("main", "pr980", "candidate")}
    summary = {}
    transferred = {}
    for name, report in reports.items():
        assert report["threads"] == 1 and not report["gpu"]
        for task, run in report["suites"].items():
            cases = run["cases"]
            ref = cases["uninterrupted"]
            base = run["initial_file"]
            teacher = "full_sft_64_moe.pth"
            assert ref["ok"] and ref["saved_steps"] == [2, 4], (name, task, ref)
            expected = ref["final"]
            middle = run["middle"]
            assert expected["model"] != middle["model"] and expected["optimizer"] != middle["optimizer"]
            assert middle["optimizer_steps"] == [2] and expected["optimizer_steps"] == [4]
            assert expected["step"] == 4 and middle["step"] == 2
            assert any(r["name"] == base and r["exists"] for r in ref["reads"])

            def success(case, resumed=True):
                outcome = cases[case]
                assert outcome["ok"], (name, task, case, outcome)
                if resumed:
                    assert outcome["saved_steps"] == [4] and outcome["final"] == expected, (name, task, case)
                return [r["name"] for r in outcome["reads"]]

            def missing(case, file):
                x = cases[case]
                assert not x["ok"] and x["error"] == "FileNotFoundError", (name, task, case, x)
                assert file in x["message"] and x["reads"][-1] == {"name":file,"exists":False,"bytes":0}
                assert x["saved_steps"] == []

            reads = success("with-base")
            missing("fresh-missing", base)
            if name == "candidate":
                assert base not in reads and base not in success("moved")
                if task == "distillation":
                    assert teacher in success("moved")
            else:
                assert base in reads
                missing("moved", base)
            if task == "pretrain":
                assert base not in success("scratch", resumed=False)
            if task == "distillation":
                missing("missing-teacher", teacher)
            if task == "lora":
                assert base in success("adapters")
                missing("adapters-moved", base)
                success("legacy-scale")
                if name == "candidate":
                    assert base not in success("legacy-scale-moved")
                else:
                    missing("legacy-scale-moved", base)
            if task == "full_sft":
                corrupt = cases["invalid"]
                assert not corrupt["ok"] and corrupt["error"] == "RuntimeError"
                assert "model.norm.weight" in corrupt["message"] and "Missing key" in corrupt["message"]
            if run.get("imported"):
                external=run["imported"]
                assert external["state"]["optimizer_steps"] == [2]
                baseline=cases["upstream-with-base"]
                assert baseline["ok"] and baseline["saved_steps"] == [4]
                assert baseline["final"]["optimizer_steps"] == [4]
                assert baseline["final"]["model"] != external["state"]["model"]
                if name == "candidate":
                    moved=cases["upstream-moved"]
                    assert moved["ok"] and moved["saved_steps"] == [4]
                    assert not any(x["name"]==base for x in moved["reads"])
                    assert moved["final"] == baseline["final"]
                else:
                    missing("upstream-moved",base)
                transferred.setdefault(task,{})[name]=dict(file_sha256=external["sha256"],
                    mid_model=external["state"]["model"],mid_adam=external["state"]["optimizer"],
                    final_model=baseline["final"]["model"],final_adam=baseline["final"]["optimizer"])
            summary.setdefault(task, {})[name] = {
                "runs": len(cases), "mid_step": middle["step"], "final_step": expected["step"],
                "model_sha256":expected["model"], "adamw_sha256":expected["optimizer"],
                "scaler_sha256":expected["scaler"], "restored_model_entries":expected["param_entries"],
                "resume_reads":reads, "moved_ok":cases["moved"]["ok"]}
    for task, by_version in summary.items():
        for target in ("model_sha256", "adamw_sha256", "scaler_sha256"):
            assert len({row[target] for row in by_version.values()}) == 1, (task, target)
    for task,versions in transferred.items():
        assert "candidate" in versions
        for key in ("file_sha256","mid_model","mid_adam","final_model","final_adam"):
            assert len({row[key] for row in versions.values()})==1
    payload = {"scenarios":sum(r["runs"] for t in summary.values() for r in t.values()),
               "all_terminal_training_states_match":True,"tasks":summary,"transferred":transferred}
    (root / "checked.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n",
                                       encoding="utf-8",newline="\n")
    print(f'{payload["scenarios"]} native CLI scenarios, four model and optimizer states reproduced.')


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    check(parser.parse_args().directory)
