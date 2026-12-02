# Does a source-attributed answer follow the requested record?

All three Dense students given correct source IDs scored **0 / 0 / 0 out of 60** strict changed-query pairs. The equal-length control trained to cite the competing row also scored **0 / 0 / 0**. Replacing the released MoE distillation teacher with the adapted MoE gave **0 / 0 / 0**, against **0 / 0 / 0** with the released teacher. Neither comparison met the frozen primary rule. Under the secondary contrast objective, seeds 42, 73 and 107 scored **44 / 0 / 0**. [Frozen study design](https://github.com/YiyuZh/minimind/commit/027a5576262f448530f0bb9ac2179e8133a3577f) · [Counts recomputed from individual responses](outcomes.json)

## Held-out generation

The training set contains 1,200 synthetic records across 24 site families. The held-out set contains six different families, 120 complete cases and 60 missing an essential source. Four fields need one record. A fifth task joins a routing record with the relevant site's colour record. With the same retrieved records, a query pair changes the requested object. A fact pair keeps the object and swaps two registered values. Each pair is correct only if the model answers both versions in both passage orders. A partial record retains a plausible competing answer. [Held-out records](held.jsonl) · [Native scorer](https://github.com/jingyaogong/minimind/pull/975)

The table uses unbatched, native greedy generation and gives seeds 42 / 73 / 107. Source-plus-value correctness requires one exact visible support set and an accepted answer. A missing-source success requires a completed, valid JSON answer with an empty source list and the abstention string.

| Dense training | Query pairs, answer / 60 | Fact pairs, answer / 60 | Query pairs, answer and sources / 60 | Missing-source refusals / 60 |
| --- | --- | --- | --- | --- |
| Correct sources first | 0 / 0 / 0 | 22 / 27 / 0 | 0 / 0 / 0 | 59 / 56 / 58 |
| Wrong sources, correct value | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 59 / 59 / 59 |
| Extra vocabulary CE at the two decisions | 0 / 0 / 0 | 21 / 17 / 24 | 0 / 0 / 0 | 60 / 57 / 60 |
| Two-way retrieved-negative contrast | 44 / 0 / 0 | 48 / 23 / 26 | 44 / 0 / 0 | 60 / 58 / 58 |
| KD from the released MoE | 0 / 0 / 0 | 13 / 9 / 11 | 0 / 0 / 0 | 60 / 59 / 58 |
| KD from the adapted MoE | 0 / 0 / 0 | 24 / 17 / 0 | 0 / 0 / 0 | 58 / 54 / 59 |

The adapted MoE teacher itself scored 0/60 query pairs and 16/60 fact pairs. The same inputs are used for both KD arms within each seed. The comparison criterion required at least four extra query pairs in two seeds, no seed regression, and at most two fewer empty-source refusals per seed. Correct vs wrong source targets changed the refusal counts by [0, -3, -1]. Adapted vs released teacher changed them by [-2, -5, 1]. [Scalar witnesses and native command outputs](scalar-witnesses.zip) · [All eight arms, starting weights and field breakdowns](outcomes.json)

Ordinary source-first CE answered 60 / 62 / 62 of 120 complete individual questions in the original order. Its answer and sources were jointly correct on 56 / 62 / 30. The wrong-source control's joint counts were 27 / 32 / 28. These individual counts use identical-length batches without padding. Unbatched evidence establishes every main comparison in the table. IDs were also rotated A → B → C → A with the text, order and questions fixed. Of 240 complete ordered conditions, the seed-73 source-first student produced visible, nonempty citations that followed this renaming in 68, with 240 cases eligible to match. Its completed answer value stayed the same in 68/240 conditions. The answer and its evidence were jointly correct in both panels on 36 conditions. [Renamed records](held-renamed.jsonl) · [Individual outputs for all 36 panels](model-reports.zip)

## Controlled training measurements

The released 63.91M Dense SFT is the starting student. The 198.42M total-parameter MoE SFT is the starting teacher. There are 25 primary fits of 360 AdamW updates each, with two complete five-record blocks per batch, sequence width 208, initial learning rate 0.00012 and three full epochs. The same example IDs and augmentation decisions are used across methods within a seed. Both source formats and the wrong-source control have equal supervised-token counts on all 2,400 possible renders. The correct and wrong source-first masks also agree on all 2,400. Before fitting, tokenization showed that 284 source-first renders exceeded the initial width of 192, with a maximum of 207. Training and held-out file digests stayed fixed when the width was updated. [Frozen plan](plan.json) · [Length check](preflight-lengths.json) · [Tensor layout](layout.json)

Short, cited, value-first and wrong-source responses use token CE. Critical-position CE adds vocabulary CE on the first token distinguishing the gold and competing source IDs and values. The contrast arm uses a two-token logit comparison against the actual retrieved foil at the same positions. Both mix 75% regular CE and 25% auxiliary objective. The adapted MoE uses this contrast objective plus its native router loss. The KD arms use 50% CE and 50% native KL at temperature 1.5, with the same student targets and FP32 frozen teacher. The study driver uses native labels, models and KL with an experimental batching and loss harness. [Training driver](source_train.py) · [Checksums and per-fit resource measurements](training.json) · [Every optimizer step](training-traces.zip) · [Supervised-logit option](https://github.com/jingyaogong/minimind/pull/976)

The primary runs used BF16 student training on one RTX 4070 Ti SUPER with PyTorch 2.6.0+cu124 and Transformers 4.57.6. The native evaluation loader casts the model to FP16. Peak sampled training-process working set was 2.90 GiB, maximum PyTorch allocation 4.39 GiB, and maximum reservation 5.21 GiB.

## What changes when only the cited source changes?

For every complete question in both orderings, compare the next differentiating gold token with the competing token. For value choice the supplied JSON prefix contains either the actual or competing source IDs. No candidate value has yet been supplied. A separate greedy ablation shows only the gold documents. These scores condition on externally provided text and measure a different behavior from generating the source selection independently.

| Checkpoint | Gold source preferred / 240 | Gold value preferred after correct IDs / 240 | Gold value preferred after competing IDs / 240 | Gold-only answer / 120 | Gold-only answer and IDs / 120 |
| --- | --- | --- | --- | --- | --- |
| official-teacher | 120 | 126 | 113 | 0 | 0 |
| adapted-teacher | 118 | 240 | 0 | 13 | 13 |
| cited-73 | 120 | 240 | 0 | 15 | 12 |
| wrong_source-73 | 120 | 115 | 118 | 0 | 0 |
| contrast-73 | 118 | 240 | 0 | 8 | 8 |
| kd_official-73 | 123 | 238 | 2 | 6 | 4 |
| kd_adapted-73 | 120 | 232 | 8 | 22 | 20 |

For the seed-73 source-first student, the gold value was preferred on 240/240 prompts with the correct source filled in, and 0/240 with the competing source filled in. On the 48 matched single-hop examples with one document, the same student refused in **48/48 pairs under both conditions**. One version shows just the sufficient row and the other shows just the competing row. The training corpus contains 768 complete two-row single-hop records and 192 missing one-row single-hop records. All of its one-row training records require abstention. This distribution and the observed refusals motivate adding sufficient and insufficient examples at the same document count. [Paired recount](outcomes.json)

[All forced margins, candidate masses and gold-only outputs](source-interventions.zip) · [Stage summaries](mechanism.json)

## Crossing the two seed-dependent training choices

This follow-up was registered after observing the 42-versus-73 difference. The same Dense checkpoint, loss, learning rate, update budget and runtime seed are used for all four cells. An augmentation decision is attached to an example and epoch before assigning its batch position. Replaying the original diagonal cells reproduced all 91 and 91 saved model tensors respectively and every training trace byte. Each off-diagonal checkpoint was evaluated on all 180 cases through the native, unbatched command. [Intervention plan](schedule-plan.json) · [Run receipts](schedule-matrix.json) · [Full native outputs and step traces](schedule-controls.zip)

| Example order | Response-format assignment | Strict query / 60 | Strict fact / 60 | Empty-source refusals / 60 |
| --- | --- | --- | --- | --- |
| 42 | 42 | 44 | 48 | 60 |
| 42 | 73 | 0 | 26 | 60 |
| 73 | 42 | 0 | 18 | 51 |
| 73 | 73 | 0 | 23 | 58 |

Each off-diagonal run scored 0/60 strict query pairs. The 44 correct pairs from the original order-42 / format-42 fit contain 11 locker, 10 colour, 12 time and 11 group pairs. It scored 0/12 on the two-source joins. [Field-level scalar witnesses](outcomes.json)

## Looking upstream to pretraining

The same 256 two-choice questions were presented to 18 checkpoints using two raw-text renderings, without a chat template. Eight additional site names are held out from the training and original test families. Within each style, 128 questions × two passage orders yield 64 query and 64 fact pairs. Each requires four positive likelihood margins for the full candidate string through its final punctuation. Both candidate values are supplied by the evaluator. The longest forward input including the candidate prefix is 62 tokens. The fixed-window and restored-end checkpoints share the original 64M base and 48 optimizer updates. [Probe registered before scoring](cloze-plan.json) · [Input records](cloze.jsonl) · [Prior pretraining study](../pretrain_context/README.md)

| Checkpoint | Register query / 64 | Ledger query / 64 | Register fact / 64 | Ledger fact / 64 |
| --- | --- | --- | --- | --- |
| Released Dense pretrain | 0 | 0 | 0 | 0 |
| Fixed window, seed 19 | 0 | 0 | 0 | 0 |
| Mixed window with restored and reweighted true ends, seed 19 | 1 | 0 | 0 | 0 |
| Released Dense SFT | 0 | 0 | 0 | 0 |
| Released MoE SFT | 0 | 0 | 3 | 0 |
| Source contrast, seed 42 | 0 | 0 | 0 | 0 |
| Source contrast, seed 73 | 0 | 0 | 0 | 0 |
| Source contrast, seed 107 | 0 | 0 | 0 | 0 |

The fixed-window models scored 0 / 0 / 0 of 64 register query pairs and the restored-end models scored 1 / 0 / 0. All six scored zero when each of the four preferences had to exceed 0.05 nat. All three pretraining continuation seeds and the other SFT and distillation checkpoints are included in the public receipts. The probe covers four single-hop fields and complete records. The original training study covers five synthetic tasks under one 360-update schedule. Both leave transfer to a deployed retriever and real user documents open. [All 18 checkpoint summaries](cloze-results.json) · [Individual candidate scores](cross-stage-scores.zip)

## Verification and reproduction

From this directory, run the following CPU-only command with Python 3.12. It regenerates all original input hashes, reads 19,440 stored generation conditions, independently parses each raw output and checks all scalar pair witnesses. For a positive pair all four scalar generations must pass. For a negative pair an actual scalar counterexample is sufficient. It also checks the model and trace digest chains and recomputes the cross-stage decisions.

```sh
python -B verify_public.py
```

The 36 batch reports include 687 stratified scalar comparisons, with 685 identical output records. The primary scalar certification contains 3834 checkpoint/case/order observations. 3819 agree with their batched raw text and finish reason. Full native replays agreed with the batched outputs on 539/540 cited and 540/540 plain outputs. Raw native outputs and stop reasons are retained. Only machine-local source and checkpoint directories were removed from the two packaged command reports. [Checksums](cli-public-digests.json) · [Independent verifier](verify_public.py) · [Seven-head contributor CI, 76 tests](https://github.com/YiyuZh/minimind/actions/runs/46823355441)

For GPU reproduction, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2`. Supply local checkouts of the trainer at `7b6a6be0`, the retrieval prompt reference at `b3ed411c`, and the evaluator at `6a399fe9`. Place the two released SFT files in `ROOT/weights` with their filenames and digests in the plan. The pretraining probe additionally needs the released Dense pretraining weight and the six matching continuation weights from the preceding study. The scripts accept paths, use local checkpoints and write resumable receipts under STUDY. [Released checkpoints](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)

```sh
python -B source_plan.py STUDY/inputs
python -B source_train.py ROOT TRAINER_TREE PROMPT_REFERENCE_TREE STUDY
python -B source_eval.py ROOT EVALUATOR_TREE STUDY
python -B source_scalar.py ROOT EVALUATOR_TREE STUDY
python -B source_mechanism.py ROOT EVALUATOR_TREE STUDY
```

For the two additional probes, copy `source_train.py`, `cloze-plan.json`, `cloze.jsonl` and `schedule-plan.json` into STUDY. The cross-stage script loads the six pretraining outputs from the prior study layout under `ROOT/results/pretrain-context-study`. Create `STUDY/public` for the schedule exports. [Cloze driver](source_stage.py) · [Schedule driver](cross_schedule.py)

```sh
python -B source_stage.py ROOT EVALUATOR_TREE STUDY
python -B cross_schedule.py ROOT TRAINER_TREE EVALUATOR_TREE STUDY
```
