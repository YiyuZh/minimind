# Does the teacher follow the evidence when the question changes?

The MiniMind retrieval evaluator accepts paired questions with changed facts. Scoring each passage order separately can give credit to different pairs. The updated report also measures whether the **same** pair succeeds under both orders and both facts. Its per-order log-odds shift is `log(p(A)/p(B) | fact A) − log(p(A)/p(B) | fact B)`, including the EOS probability of each whole candidate. A positive shift can occur while the same answer still ranks first. A skipped score or a single retained passage cannot contribute to the joint scored denominator. [Evaluator change](https://github.com/YiyuZh/minimind/commit/f63c77ae11e4d43ac627477ed51d5ad00ad9f411) · [Ubuntu CLI and combined tests](https://github.com/YiyuZh/minimind/actions/runs/46791722602)

## Training selection

Each fictional register contains two objects. The teacher sees two assignments of the facts, both choices of queried object and both passage orders. Four fields require one source. A fifth asks which receipt a group gets and requires joining an assignment to a register of receipt colours. Swapping a group’s assignment changes the correct answer while keeping the receipt register fixed. Training, development and test sites have disjoint names. [Inputs and selection plan generator](teacher_retrieval_cases.py)

The pool has 480 candidate groups, with 24 possible site families in each of 20 field/value strata. Before running any model, select the largest group in each stratum whose members match in native tokenized input length and supervised length in every slot, for each native empty-thought format. Draw the unfiltered control with a fixed RNG seed from the same eligible group. This retains 15 candidates per stratum, 300 in total. The two cohorts can select the same candidate.

Score both canonical answers with the frozen official MoE SFT teacher, using the unmodified scalar scorer on each sequence. An initial batched implementation differed from the native score by 0.0040 nats on a check and was discarded before selecting any data. A strict pass requires a positive gold-versus-alternative margin in all 16 conditions. For the ranking, first prefer a strict pass. Then maximize the weakest mean signed margin across the two queried objects and the two passage orders. For each query/order, average the two fact assignments and mix the stripped/retained empty-thought formats with weights 0.8/0.2. [Exact scoring, matching and selection](teacher_retrieval_select.py) · [Individual teacher scores](teacher_selection_candidate_scores.jsonl)

The ranked and unfiltered cohorts each contain 160 complete and 40 incomplete training examples. Both use the same slot order, canonical answers and missing-source targets. The native loader confirms equal non-padding lengths and identical supervised tokens in the same shuffled slots at each seed. Train the official 64M Dense SFT student under CE alone and under 0.5 CE + 0.5 native full-label KL against the same 198M-total MoE teacher. Two seeds (42 and 73), 40 AdamW updates per run, batch 5, learning rate 2 × 10⁻⁵, temperature 1.5 and maximum sequence length 192 give eight checkpoints. On CUDA the frozen inference entry point casts the model to FP16. The candidate scorer converts its output logits to FP32 before log-softmax and sequence scoring. Training uses a BF16 autocast student and the native FP32 teacher. [Native training driver](teacher_retrieval_train.py)

The primary measure is an exact greedy answer in both passage orders and an abstention after withdrawing all supporting sources on the **same** complete case. The fresh test has 40 complete cases forming 20 counterfactual pairs, plus eight incomplete joins where precisely one required source is retained. All eight checkpoints also score the previous 48-row transfer set. The smaller development set checks the original teacher/student before interpreting the trained checkpoints. The extra pretraining controls were added after all eight training trajectories were fixed. No development or test score selected a training group, cut-off or checkpoint. [Per-checkpoint observations](teacher_selection_observations.json) · [Generated answers, finish reasons and candidate scores](teacher_selection_answers.jsonl)

## Results

None of the 300 matched candidates passed the strict screen or had a positive worst mean margin. The median worst margin for the 20 ranked winners was -0.060 nats, versus -0.195 for the pre-drawn controls. The cohorts chose the same candidate in 1 of 20 strata.

For single-source questions with the empty-thought block removed, changing only the requested object left the teacher’s favourite unchanged in 945/960 comparisons. The median absolute change in A-versus-B log odds was 0.037 nats. Reversing the passages while holding the query fixed changed the log odds by a median of 0.610 nats. Scores and layouts are in the [full observations](teacher_selection_observations.json).

| Cohort and objective | Fresh joint / 40, seeds 42 and 73 | Prior joint / 40, seeds 42 and 73 | Fresh pairs exact in both facts and orders / 20 | Fresh abstentions after losing one join source / 8 |
| --- | --- | --- | --- | --- |
| Random / CE | 9, 6 | 7, 6 | 0, 0 | 4, 4 |
| Ranked / CE | 20, 11 | 14, 7 | 0, 0 | 6, 4 |
| Random / CE + KL | 9, 12 | 7, 8 | 0, 0 | 4, 7 |
| Ranked / CE + KL | 12, 13 | 11, 11 | 0, 0 | 8, 8 |

On the fresh set, ranking increased the joint count at both seeds under both objectives. The gains from ranking were larger under CE alone. On the previous set the relative effect of adding KL changed sign across seeds. The fresh all-four-generations measure stayed at 0/20 in every student run.

The ranked CE run at seed 42 reached 20/40 on the joint measure. In ranked order it finished both replies for every pair and gave the same non-abstaining answer in all 20 pairs, with exactly one fact assignment correct per pair. For example, the requested east venue's locker number changed from 3 to 8. The model returned 8 both times. On the fresh set the official teacher also kept the same preferred candidate in 37/40 comparisons that changed only which object the question asked about. [Per-case answers](teacher_selection_answers.jsonl) · [Object and passage-order controls](teacher_selection_observations.json)

| Official comparison on the fresh set | Whole answers in ranked order / 40 | Same pair generated exactly in all four conditions / 20 | Correct candidate preferred in all four / 20 | Positive evidence shift in both orders / 20 |
| --- | ---: | ---: | ---: | ---: |
| Pretrain, plain | 0 | 0 | 0 | 0 |
| Pretrain, chat | 0 | 0 | 0 | 0 |
| Dense SFT, chat | 0 | 0 | 0 | 2 |
| MoE SFT teacher, chat | 1 | 0 | 0 | 2 |

The new evaluator head reproduced all 144 recorded teacher prompt/reply/finish conditions and every previously reported candidate score. All eight saved student checkpoint SHA-256 values were independently rechecked.

### Pretraining target coverage

The same 5,661 public documents contain 1,159,430 content-token targets. The table counts distinct original positions seen over two passes. The two layouts contain the same total number of supervised token positions. A document’s natural EOS is tracked separately from content.

| Window | Content positions seen, prefix twice | Content positions seen, prefix then suffix | Document ends covered, fixed → mixed | Total supervised token positions, either two-pass layout |
| --- | ---: | ---: | ---: | ---: |
| 340 | 1,026,037 | 1,133,505 | 4,733 → 5,661 | 2,061,540 |
| 768 | 1,140,094 | 1,159,430 | 5,593 → 5,661 | 2,291,374 |

At 340 tokens, 83 documents still have unobserved middle targets even after one prefix and one suffix. This is a data coverage measurement. The effect on learned continuation and stopping likelihood needs a controlled training experiment. [Coverage output](teacher_selection_pretrain_coverage.json)

## Reproduction

Use a working folder on a single volume, with `validation-inputs`, `weights`, `results/retrieval-checkpoints` and `trees` below it. From a checkout containing the commits, export or create the following Git worktrees. Place the official `full_sft_768.pth`, `full_sft_768_moe.pth` and `pretrain_768.pth` in `WORK/weights`. Copy [the official-weight manifest](distill_scope_native_inputs.json) to `WORK/results/retrieval-checkpoints/native-trial.json` and the [previous transfer set](distill_scope_transfer.jsonl) to `WORK/validation-inputs/scope-transfer.jsonl`. Substitute an absolute working folder for `WORK`. The CUDA experiment used an RTX 4070 Ti SUPER, PyTorch 2.6.0+cu124 and Transformers 4.57.6. [Official checkpoints](https://huggingface.co/jingyaogong/minimind-3-pytorch)

```sh
git worktree add --detach WORK/trees/baseline 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
git worktree add --detach WORK/trees/retrieval-final-0352c920 0352c920a2ba46793ffaa4ab0a0e49d3a16e2682
git worktree add --detach WORK/trees/retrieval-orders-f63c77ae f63c77ae11e4d43ac627477ed51d5ad00ad9f411
python verification/teacher_retrieval_cases.py WORK/results/teacher-selection/inputs
python verification/teacher_retrieval_select.py WORK
python verification/teacher_retrieval_train.py WORK
python verification/teacher_retrieval_extra.py WORK f63c77ae11e4d43ac627477ed51d5ad00ad9f411
python verification/package_teacher_selection.py WORK/results/teacher-selection WORK/trees/retrieval-orders-f63c77ae WORK/results/teacher-selection
```

The [pretraining window audit](pretrain_window_coverage.py) independently compares two same-size passes over the same official documents. With the [document-boundary change](https://github.com/jingyaogong/minimind/commit/2d2c963c9b41c14f9a9d2173ba15800b9af7213e) checked out, run `python verification/pretrain_window_coverage.py SAMPLE.jsonl PRETRAIN_CHECKOUT OUTPUT.json`. Generate the corpus sample using `python verification/pretrain_sample_probe.py sample SAMPLE_DIRECTORY`. For each document the audit verifies the actual inputs and shifted labels against their original positions on both truncation sides. The reported coverage counts describe the training data a sampler could expose. [Window coverage measurements](teacher_selection_pretrain_coverage.json)
