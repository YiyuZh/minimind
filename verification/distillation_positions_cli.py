"""Train from the real CLI on mixed short and truncated examples and compare the saved weights."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    baseline, candidate, work = (Path(x).resolve() for x in sys.argv[1:])
    import datasets
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        data = tmp/"examples.jsonl"
        examples = [("青禾馆的柜号是？", "2"), ("取件柜颜色？", "蓝色"),
                    ("未登记时如何回答？", "资料不足"), ("很长的参考段落。" * 140, "7")]
        rows = [{"conversations":[{"role":"user","content":q},{"role":"assistant","content":a}]} for q,a in examples]
        data.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
        result, weights = {}, []
        for label, tree in (("upstream",baseline),("default",candidate),("candidate",candidate)):
            save = tmp/label
            argv = [sys.executable, "train_distillation.py", "--device", "cpu", "--epochs", "1",
                    "--batch_size", "2", "--num_workers", "0", "--max_seq_len", "96", "--from_resume", "0",
                    "--student_hidden_size", "64", "--student_num_layers", "1", "--teacher_hidden_size", "64",
                    "--teacher_num_layers", "1", "--student_use_moe", "0", "--teacher_use_moe", "1",
                    "--from_student_weight", "none", "--from_teacher_weight", "none", "--learning_rate", "0.00002",
                    "--log_interval", "1", "--save_interval", "100", "--save_weight", "positions_ci",
                    "--save_dir", str(save), "--data_path", str(data)]
            if label == "candidate":
                argv.append("--supervised_logits")
            proc = subprocess.run(argv, cwd=tree/"trainer", env=dict(os.environ, PYTHONPATH=str(tree), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            assert proc.returncode == 0, proc.stdout[-2500:]
            matches = re.findall(r"\((\d+)/2\), loss: ([0-9.]+), ce: ([0-9.]+), aux_loss: ([0-9.]+), distill: ([0-9.]+)", proc.stdout)
            assert [v[0] for v in matches] == ["1","2"], proc.stdout[-1250:]
            result[label] = [[float(x) for x in v[1:]] for v in matches]
            weights.append(torch.load(save/"positions_ci_64.pth", map_location="cpu", weights_only=True))
        assert weights[0].keys() == weights[1].keys() == weights[2].keys()
        assert result["default"] == result["upstream"] and all(torch.equal(w,weights[1][k]) for k,w in weights[0].items())
        difference = max((w.float()-weights[2][k].float()).abs().max().item() for k,w in weights[0].items())
        max_logged = max(abs(a-b) for r,s in zip(result["upstream"],result["candidate"]) for a,b in zip(r,s))
        assert max_logged <= 0.00011 and difference <= 0.000031, (difference, max_logged)
        result.update(max_logged_difference=max_logged, max_saved_parameter_difference=difference,
                      default_bitwise_equal=True, compared_tensors=len(weights[0]), updates=2)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
