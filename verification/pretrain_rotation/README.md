# Multi-epoch pretraining windows

A second pass over the opposite end of a long document exposes new next-token targets at the same update budget. On the official 64M checkpoint the apparent gain in held-out continuation loss depends on how the evaluator starts each window. A separate generation check found a sharp tendency to end unfinished texts around total sequence length 350. [Upstream change](https://github.com/jingyaogong/minimind/pull/974) · [Four-epoch CPU CLI and combined regression run](https://github.com/YiyuZh/minimind/actions/runs/46800689856)

## Inputs and controls

Eight fixed 512 KiB byte ranges of the pinned mini corpus supplied 5,661 complete rows. The sample SHA-256 is `ab8f794b49f9a542784f831bf39b398e4ef89c71f590ecd446ae7767e78f7acd`. Before training, the split builder excluded 288 document hashes used in the earlier boundary trial, duplicate texts and token sequences, short texts below 16 tokens, and texts containing special tokens. It selected 320 training documents (273 short, 43 long, 4 extended) and 96 held documents (48, 32, 16). The held set deliberately contains extra long documents. None of its documents shares a contiguous 32-token span with the training split. The original official pretraining may have included these texts. [Dataset revision](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/913a714cf00e7a36f6e71a807dadce034eafdf84/pretrain_t2t_mini.jsonl) · [Fixed split, metrics and controls](plan.json)

Every trial started at the same official dense checkpoint. Each of three seeds (17, 42, 73) ran four native two-epoch schedules. P takes the prefix of a long document and T the suffix. Short documents are identical in all conditions. Two passes use 80 AdamW updates, batch size 8, accumulation 1, width 340, BF16 autocast and the native cosine schedule from 1e-5. Actual loader traces give 57,097 supervised next-token targets in each epoch. A prefix epoch includes 273 genuine document ends and a suffix epoch includes 320. The sampler order matched across all four arms at each seed. [Native run matrix](matrix.json) · [Official starting weight](https://huggingface.co/jingyaogong/minimind-3-pytorch/blob/edba70ec15e06bc4280fbb96ac3383d73a7eab91/pretrain_768.pth)

## Registered held-out outcomes

FP32 evaluation scored every one of the 38,286 held targets once. After the first window it advanced by 170 targets, keeping at most 339 real preceding tokens. Interior windows can begin with a body token. The two primary outcomes are the loss on the final 32 body tokens (1,536 targets) and the genuine EOS loss (48 targets) in long documents. Values below are mean negative log likelihood in nats. Lower values give the true target more probability.

| Schedule | All targets | Last 32 body tokens in long texts | Genuine EOS in long texts | Genuine EOS in short texts |
| --- | ---: | ---: | ---: | ---: |
| Official starting weight | 2.584 | 3.537 | 0.522 | 0.548 |
| PP | 2.632 | 3.608 | 0.511 | 0.608 |
| PT | 2.093 | 2.323 | 1.270 | 0.799 |
| TT | 1.880 | 1.914 | 1.129 | 0.669 |
| TP | 1.889 | 1.947 | 1.237 | 0.659 |

| Seed | Last 32, PP → PT | Long EOS, PP → PT | All targets, PP → PT |
| --- | ---: | ---: | ---: |
| 17 | 3.593 → 2.339 | 0.503 → 1.241 | 2.629 → 2.102 |
| 42 | 3.617 → 2.354 | 0.492 → 1.238 | 2.629 → 2.109 |
| 73 | 3.613 → 2.275 | 0.539 → 1.333 | 2.638 → 2.070 |

Pairing arms and seeds for each document, the mean PT minus PP difference was −1.285 nats on the final content tokens and +0.759 nats on long EOS. The descriptive 95% document-bootstrap intervals were [−1.437, −1.139] and [+0.491, +1.066], respectively. Resampling preserved the two long-document strata and conditioned on the same three trained seeds. TT had the lowest mean strided content-tail loss. This also limits attribution of the difference to diversity of training targets. [All seeds, metrics and denominators](outcomes.json) · [Per-document loss sums, counts and generation hashes](held-documents.jsonl)

## Dependence on the evaluation context

After observing the primary results, we rescored the same targets using the whole true prefix from the original BOS. The longest document including markers had 1,463 tokens. For the same PP and PT models, the mean final-32 loss was **1.979 and 1.973**, respectively. The three paired changes were +0.004, −0.013 and −0.008 nats. Whole-document loss was **1.864 and 1.866**. The official starting weight scored 1.813 on that measure. Long EOS loss increased from 0.930 to 1.416. A second diagnostic kept the strided lengths fixed and replaced just the first token of interior windows with BOS. The mean tail losses for PP and PT then differed by less than 0.001 nat. These comparisons support a benefit specific to predicting from truncated, unmarked contexts in this experiment. [Context controls and native-loss cross-check](context.json)

The native shifted cross-entropy and the independently gathered per-token likelihoods matched to within 0.000001 nat per token on every document for the official model and PT at seed 42. Single-request greedy generation reproduced all 90 corresponding batched fingerprints.

## Stopping near total length 350

Forty-five held texts still have at least 16 real content tokens after a 339-token prompt. The official checkpoint and every trained checkpoint emitted EOS within 16 greedy steps on all 45. The official model stopped on step 11 for 44/45. At seed 42 both PP and PT stopped on step 11 for 45/45. The position count includes the initial BOS and the generated EOS.

In a follow-up, the 45 target continuations and most-recent context stayed fixed. Only the oldest body tokens after BOS were removed. With prompt lengths 331 and 335, the official model stopped within 16 steps on 1/45 and 45/45 respectively. With actual, unshortened 347-token document prefixes, all 45 terminated at total length 350. Supplying the **true** continuation after the 339-token prompt also made EOS the top choice on steps 11 and 12 for every document. Native generation with the KV cache disabled gave the same 45 fingerprints at that prompt for each of the five models tested. Longer prompts also produced completions beyond length 350. The observations characterize a position-dependent preference of these weights. The original training run is unavailable for establishing its cause. [Prompt-length, teacher-forcing and cache controls](stops.json)

### Does the same effect persist in the official SFT checkpoints?

The maintainer describes a 340-token pretraining window and a 2,048-token window in the full SFT run. We therefore replayed the identical unfinished raw documents, tokenizer and native generation settings with the official dense SFT model and MoE SFT teacher. On the 339-token prompt the number ending within 16 steps was **45/45 for pretrain, 2/45 for dense SFT and 6/45 for MoE SFT**. At 347 it was 45/45, 3/45 and 3/45. Each starts with BOS followed by document text. Attributing this difference to training length would require controlling for the different weights, data and learning objectives. [Maintainer's training-stage description](https://github.com/jingyaogong/minimind/issues/841#issuecomment-5566414060) · [Official-checkpoint comparison](official-stages.json)

## Corpus coverage and compatibility

| Width | First-pass distinct content positions | After two rotation passes | Complete content coverage in this sample |
| --- | ---: | ---: | --- |
| 340 | 1,026,037 | 1,133,505 | 1,159,430 by pass five |
| 768 | 1,140,094 | 1,159,430 | 1,159,430 by pass two |

The table starts from the default right truncation side. At width 340 every pass provided 1,030,770 supervised positions. After two passes 83 documents still had unseen content, after three 34, and after four 6. Both tokenizer sides were checked against the actual corpus tokens at every position and through every document's cycle. A rotating epoch after the first tokenizes each full input document. [Coverage by epoch, width and tokenizer side](coverage.json)

The default at seed 42 reproduced the parent revision's complete batch hashes and saved parameter tensors at both epochs. PP/PT and TT/TP reached identical first-epoch parameter tensors at each seed, respectively. A PT run saved the native checkpoint halfway through epoch two, exited and resumed. Its last 20 batches and final saved parameters matched uninterrupted PT exactly. Three four-epoch CPU runs on each of Windows and Ubuntu verified worker counts 0 and 2. On each OS both rotating runs saved identical tensors. Windows and Ubuntu each passed all five targeted unit tests. The seven submitted heads passed 67/67 combined tests in the contributor fork. [Windows CLI](windows-cli.json) · [Parent and candidate unit checks](unit-summary.json) · [Source and checkpoint hashes](receipt.json) · [Ubuntu run](https://github.com/YiyuZh/minimind/actions/runs/46800689856)

## Reproduction

Use absolute paths for `WORK`, `CANDIDATE`, `PARENT` and `EVIDENCE`. Check out candidate `ec67b62280f9c908a656b2ef0d8b5f81b6fe86f5` and parent `2d2c963c9b41c14f9a9d2173ba15800b9af7213e` from the contributor fork. `EVIDENCE` is this directory. Place the linked official weight in `WORK/weights/pretrain_768.pth`. The recorded environment used Python 3.12, PyTorch 2.6.0+cu124, Transformers 4.57.6, Datasets and psutil on an RTX 4070 Ti SUPER. Each CPU regression run can also use a temporary working directory through the linked CI script.

```sh
python "$EVIDENCE/../pretrain_sample_probe.py" sample "$WORK/validation-inputs"
python "$EVIDENCE/pretrain_rotation_plan.py" "$WORK/validation-inputs/pretrain-sample.jsonl" "$PARENT" "$WORK/results/pretrain-window-study/inputs"
python "$EVIDENCE/pretrain_rotation_train.py" "$WORK" "$CANDIDATE" "$PARENT"
python "$EVIDENCE/pretrain_rotation_score.py" "$WORK" "$CANDIDATE"
python "$EVIDENCE/pretrain_rotation_context.py" "$WORK" "$CANDIDATE"
python "$EVIDENCE/pretrain_rotation_stops.py" "$WORK" "$CANDIDATE"
python "$EVIDENCE/pretrain_rotation_stages.py" "$WORK" "$CANDIDATE"
python "$EVIDENCE/pretrain_rotation_coverage.py" "$WORK/validation-inputs/pretrain-sample.jsonl" "$CANDIDATE" "$WORK/results/pretrain-window-study/coverage.json"
```

For the stage comparison also place `full_sft_768.pth` and `full_sft_768_moe.pth` from the official model repository in `WORK/weights`. Its script checks the published weight hashes. The document-level JSONL stores `[count, sum_nll, sum_eos_probability, correct_top1_count]` for each metric. Hashes identify the source documents and generated token sequences. The scorer reports token-weighted and document-weighted means separately. Training rows, held text, parameter files and optimizer checkpoints are generated or obtained locally. The receipt preserves original on-host SHA-256 values and also lists published JSON hashes with LF line endings. The Windows CLI and unit summaries used CRLF on the host. [Official weight files](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)
