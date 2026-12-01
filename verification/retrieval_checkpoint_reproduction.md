# Reproducing the MiniMind retrieval checkpoint comparison

The evaluator revision is `0352c920a2ba46793ffaa4ab0a0e49d3a16e2682` on top of upstream `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. The GPU runs used Python 3.12.10, PyTorch 2.6.0+cu124, Transformers 4.57.6 and an RTX 4070 Ti SUPER. The fork CI also runs the real native, LoRA and Transformers command-line paths on CPU. [Evaluator source](https://github.com/YiyuZh/minimind/tree/0352c920a2ba46793ffaa4ab0a0e49d3a16e2682) · [CPU verification](https://github.com/YiyuZh/minimind/actions/runs/46716078201)

Place the official `pretrain_768.pth`, `full_sft_768.pth` and `full_sft_768_moe.pth` in the evaluator checkout’s `out` directory. Compare their SHA-256 hashes with `training.official_weight_sha256` in the observations. The data generator uses only fictional records and defaults read from this checkout’s public training scripts. [Official weights](https://huggingface.co/jingyaogong/minimind-3-pytorch) · [Measured hashes and results](retrieval_checkpoint_observations.json)

From the evaluator checkout, replace the path to the evidence checkout in the first command.

```sh
python /path/to/evidence/verification/retrieval_checkpoint_cases.py . retrieval-inputs
python eval_llm.py --weight full_sft --retrieval_eval retrieval-inputs/retrieval-holdout.jsonl sft.json --retrieval_k 2 --max_new_tokens 48 --device cuda
```

The freezer creates two permutations of the same 160 training rows and 30 evaluation rows. The held-out fixtures contain four unseen name families, a time field absent from training and six questions about public command-line defaults. The ID and ranking stay fixed within each pair while the answer and a distractor value are exchanged. There are 28 cases with all required sources in the top two. For two cases at least one required source is missing. [Frozen held-out cases](retrieval_checkpoint_holdout.jsonl)

From `trainer`, the following command reproduces the mixed CE/KL arm with input order 42. Use `--alpha 1.0` for its CE control. The two other arms use `retrieval-train-order-17.jsonl`. Give each arm its own `--save_weight`, then evaluate it with the command above. Use `--retrieval_prompt chat` to explicitly hold the chat format fixed and `--use_moe 1` when evaluating the official MoE teacher.

```sh
python train_distillation.py --from_student_weight full_sft --from_teacher_weight full_sft --student_use_moe 0 --teacher_use_moe 1 --epochs 1 --batch_size 5 --accumulation_steps 1 --max_seq_len 160 --learning_rate 0.00002 --alpha 0.5 --temperature 1.5 --dtype bfloat16 --device cuda --num_workers 0 --from_resume 0 --log_interval 32 --save_interval 1000 --save_weight retrieval_kd_42 --save_dir ../out --data_path ../retrieval-inputs/retrieval-train-order-42.jsonl
```

The native trainer fixes the model seed at 42. Each arm performs 32 optimizer updates. The `last_logged_loss` entries are the final logged batch. The preliminary prompt experiment used nine separate development cases, eight templates, two official checkpoints and a fixed budget. The final evaluator reproduces the selected template’s answers and stop reasons in all 54 development conditions. [Calibration outputs](retrieval_prompt_calibration.json) · [Training and replay](run_retrieval_checkpoint_trial.py)

For every held-out case the answer file records the actual reply, stop reason, evidence IDs and paired continuation scores. Use the frozen inputs and the logged instruction to reconstruct the complete prompt. Candidate scores sum log probabilities over one canonical answer and EOS. Five of the twelve pairs have differently tokenized answer lengths. Length-limited replies are excluded from exact-match counts. The first-token gradient audit examines the initial student, before any optimizer update. [Outputs and scores](retrieval_checkpoint_answers.jsonl) · [Gradient evidence](retrieval_teacher_supervision.json)

A follow-up held all weights, questions, evidence, decoding and chat roles fixed and removed just the final empty thought block from the rendered assistant prefix. Each native training order retained the block in 30 of 160 examples. Across six checkpoints the control checked all 540 rendered conditions against the default prefix. For CE + KL on order 42, exact answers with evidence stayed at 6/28 and unnecessary abstentions at 16/28. Abstentions after removal of the sources changed from 22/28 to 19/28. This follow-up reuses the same held-out questions. [Control script](retrieval_thinking_prefix_control.py) · [All control replies and paired scores](retrieval_empty_think_control.json)
