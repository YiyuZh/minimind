# Native distillation supervision and vocabulary projection

The training-quality experiment varies the positions on which the frozen teacher supervises a student. The projection experiment computes the original loss over all its original supervised positions and measures the cost of materializing the vocabulary elsewhere. The training code is based on upstream `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. The retrieval evaluator is `0352c920a2ba46793ffaa4ab0a0e49d3a16e2682`. Python 3.12.10, PyTorch 2.6.0+cu124, Transformers 4.57.6 and an RTX 4070 Ti SUPER were used for the CUDA comparisons. [Upstream trainer](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_distillation.py) · [Retrieval evaluator](https://github.com/YiyuZh/minimind/tree/0352c920a2ba46793ffaa4ab0a0e49d3a16e2682)

## Which targets should receive KL?

All 20 arms use the same official dense SFT student, MoE SFT teacher, 160 training records, 32 updates, temperature 1.5 and the same greedy evaluation. The new 48-row transfer set was frozen before scoring any model. Its 40 answerable rows form 20 pairs with changed facts. Four rows lack a required source in the top two and four have no known answer. CE continues to supervise all original labels. For the mixed arms its coefficient is 0.5. [Plan](distill_scope_plan.json) · [Frozen transfer inputs](distill_scope_transfer.jsonl)

| Arm | KL term added to the CE objective |
| --- | --- |
| `ce` | CE only, with coefficient 1 |
| `all` | Mean across all native supervised positions |
| `visible` | Mean across the annotated visible answer tokens |
| `visible_sum` | Visible-token KL sum divided by the number of all supervised positions |
| `all_scaled` | Full-position mean KL multiplied by that batch’s visible/all token count ratio |

For fixed input order 42, native seeds 42, 73 and 107 independently control shuffling and empty-thought augmentation. One further block uses input order 17 with native seed 42. Deterministic algorithms were enabled for all 20 training runs. The saved full-KL reference for order 42 and seed 42 exactly matched an independently executed, unmodified native trainer. In the initial execution without this control, the maximum saved-weight difference relative to a historical checkpoint was 0.0001831. [Training traces and both evaluation sets](distill_scope_observations.json)

The primary readout counts cases where the model answers correctly with evidence and abstains on the same question after the support is removed. On the 40 new complete cases, visible-token mean KL scored zero in all four blocks. Full native KL scored 2, 0, 1 and 4. Visible-token sum with the full denominator scored 3, 2, 1 and 1. The matched coefficient applied to full KL scored 3, 3, 2 and 2. The full answers and candidate log probabilities are in the four files for [order 42, seed 42](distill_scope_answers_o42_s42.jsonl), [seed 73](distill_scope_answers_o42_s73.jsonl), [seed 107](distill_scope_answers_o42_s107.jsonl) and [order 17, seed 42](distill_scope_answers_o17_s42.jsonl).

CE alone scored 3, 4, 2 and 2 on that same readout. The visible-only mean removed all unnecessary abstentions on complete cases, while correct answers with evidence were 5, 7, 3 and 6 out of 40. Across the native full-KL runs, visible answer tokens contributed 272 of 742–772 supervised positions and 44.3–47.5% of the summed KL. The scope experiment did not establish a quality gain from changing the native training objective. The 20 runs produced 4,580 generations across 4,680 recorded conditions on the new and previous sets.

## What signal did the official checkpoints supply?

Each of 20 pairs uses the same question twice with two different facts. Candidate preference is a forced choice between the two canonical answers using their conditional log probabilities. The count requires the correct candidate to win under each fact assignment. The free-generation columns use a separate greedy decode. No model was fitted on this transfer set. [Checkpoint scores and conditioned student counts](distill_projection_precision_transfer.json) · [Generated answers and individual candidate scores](distill_projection_training_answers.jsonl)

| Official checkpoint and prompt | Correct free answer / 40 | Both answers generated exactly / 20 | Both correct candidates preferred / 20 | Same preference with passage order reversed / 20 |
| --- | ---: | ---: | ---: | ---: |
| Pretrain, plain | 0 | 0 | 3 | 1 |
| Pretrain, chat | 0 | 0 | 3 | 2 |
| Dense SFT, chat | 0 | 0 | 0 | 0 |
| MoE SFT teacher, chat | 0 | 0 | 2 | 3 |

The teacher's preference switched correctly on only two pairs in ranked order. Among all 20 student runs, none produced an exact answer on any of the eight held-out time questions or any of the eight held-out letter questions. On the eight questions requiring two sources, the best run answered one exactly. These results use the public MiniMind checkpoints, 160 synthetic training examples and the specified strict answer matcher.

### Reproducing the training matrix

To reproduce the matrix, prepare a working folder with `validation-inputs`, `results/retrieval-checkpoints`, `sources`, `trees` and `weights`. Put the official native weights in `weights`, and copy `distill_scope_native_inputs.json` to `results/retrieval-checkpoints/native-trial.json`. It contains the input and weight hashes required by the runner. Generate its inputs with `retrieval_checkpoint_cases.py EVALUATOR_CHECKOUT WORK/validation-inputs` and `distill_scope_cases.py WORK/validation-inputs`. Place `distill_scope_trial.py` in `validation-inputs`. Export the evaluator from its Git checkout with the following command, substituting the working folder path.

```sh
git archive --format=zip --output=WORK/sources/retrieval-0352c920.zip 0352c920a2ba46793ffaa4ab0a0e49d3a16e2682 model trainer dataset scripts tests eval_llm.py
python WORK/validation-inputs/distill_scope_trial.py WORK
```

## How much of the vocabulary projection contributes to the training loss?

The data sampler reads eight verified 256 KiB ranges from a fixed revision of the official `sft_t2t_mini.jsonl`, keeping 1,141 complete conversations. The native SFT dataset supplies the actual shifted labels. At length 340, 265,988 of 387,940 positions contribute to the loss. With batches of 32, projecting the union of active time columns still processes 367,339 rows. Per-example indices allow the student and teacher to project exactly 265,988. The backbone still processes every input token. [Sampler](distill_public_sample.py) · [Range hashes and native batch layouts](distill_projection_public_layout.json)

Candidate `7b6a6be0b44bcd5f3ec2dc30709c99502c46042f` exposes this option as `--supervised_logits` on `trainer/train_distillation.py`. The native full projection is the default. All existing supervised next-token labels, including supervised formatting and EOS, contribute in either mode. [Candidate source](https://github.com/YiyuZh/minimind/blob/7b6a6be0b44bcd5f3ec2dc30709c99502c46042f/trainer/train_distillation.py)

Each timing uses a separate process, an identical frozen batch, official weights, AdamW at zero learning rate, BF16 student autocast and the native FP32 teacher. After three warmup steps the runner measures five complete training steps, including both backbones and heads, backward, clipping and the optimizer. The two rounds reverse the order of the variants. The table reports the larger peak allocated memory and the median step time across the two rounds for each variant. [Raw CUDA measurements](distill_projection_cuda.json)

| Batch × length | Full peak (GiB) | Selected peak (GiB) | Saved (MiB) | Full (ms/step) | Selected (ms/step) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public 32 × 340 | 7.566 | 7.003 | 576.33 | 293.50 | 283.61 |
| Public 8 × 768 | 4.790 | 4.452 | 346.76 | 171.25 | 164.49 |
| Public 8 × 340 | 3.130 | 2.990 | 144.03 | 121.86 | 122.41 |
| Retrieval 5 × 160 | 2.059 | 2.012 | 47.59 | 121.94 | 119.52 |

With BF16 student autocast, the relative L2 gradient differences on the public batch at length 340 and the short retrieval batch were 1.037% and 0.820%. These are differences in gradients under two matrix shapes. Time varies by batch layout and device.

The gradient comparisons cover all 63,912,192 student parameter values on two real input batches. In full FP32 the relative L2 differences were 2.67 × 10⁻⁸ on the public batch and 1.56 × 10⁻⁶ on the short retrieval batch. The default path reproduced every saved upstream weight after 32 deterministic CUDA updates for each of two input orders. Enabling the option changed the relative L2 distance of the saved weights to 0.000361 and 0.000256, respectively. Of the greedy answers and finish reasons recorded under three evidence conditions, 282/288 matched on the 48 new cases and 167/180 on the 30 previous cases. For order 17 the joint correct-answer/abstention count on the new set went from 4/40 to 3/40. [Precision and trajectory measurements](distill_projection_precision_transfer.json) · [Individual responses](distill_projection_training_answers.jsonl)

Two Gloo ranks alternated which rank had an empty loss mask. Both ranks finished both CPU updates and produced identical weights to upstream. Compiled CPU forward and backward were checked on 4, 0, 1 and 10 selected positions with the AOT eager backend. The six dedicated tests pass on Windows and Ubuntu. The seven contribution heads together pass 63 tests on Ubuntu. [Distributed and compiled results](distill_projection_runtime.json) · [Native CLI and CPU regression checks](distill_projection_cpu.json) · [Ubuntu combined CI](https://github.com/YiyuZh/minimind/actions/runs/46731563077)

### Running the projection measurements

Use a fresh working folder on a single volume. Create `WORK/validation-inputs`, `WORK/results/retrieval-checkpoints`, `WORK/trees` and `WORK/weights`. Put the official `full_sft_768.pth` and `full_sft_768_moe.pth` in `WORK/weights`. Copy [the input and weight manifest](distill_scope_native_inputs.json) to `WORK/results/retrieval-checkpoints/native-trial.json`. The timing and gradient benchmarks can run independently of the 20-arm training experiment. From a Git checkout containing the upstream, evaluator and candidate commits, substitute the absolute working folder for `WORK` in these commands. [Official MiniMind weights](https://huggingface.co/jingyaogong/minimind-3-pytorch)

```sh
git worktree add --detach WORK/trees/baseline 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
git worktree add --detach WORK/trees/retrieval-final-0352c920 0352c920a2ba46793ffaa4ab0a0e49d3a16e2682
git worktree add --detach WORK/trees/projection-7b6a6be0 7b6a6be0b44bcd5f3ec2dc30709c99502c46042f
python verification/retrieval_checkpoint_cases.py WORK/trees/retrieval-final-0352c920 WORK/validation-inputs
python verification/distill_public_sample.py WORK/validation-inputs
python verification/distill_projection_layout.py WORK
python verification/distill_projection_benchmark.py WORK 7b6a6be0b44bcd5f3ec2dc30709c99502c46042f
python verification/distill_projection_runtime.py WORK 7b6a6be0b44bcd5f3ec2dc30709c99502c46042f
```

For the generation comparison, first reproduce the training matrix above and add the official `pretrain_768.pth` to `WORK/weights`. Copy `distill_projection_benchmark.py` and `distill_scope_trial.py` from `verification` to `WORK/validation-inputs`, then run `python verification/distill_projection_transfer.py WORK 7b6a6be0b44bcd5f3ec2dc30709c99502c46042f`. It checks two more native controls, two default trajectories, two opt-in trajectories and four official model/prompt combinations on the same frozen cases.
