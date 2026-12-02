# Can a pretraining checkpoint learn to continue past its usual stopping position?

A native pretraining checkpoint often emitted EOS near total length 350 on unfinished public documents. This study changes the distribution of positions that receive true training targets and measures the tradeoff at genuine endings. The public evaluator accepts arbitrary prefix lengths and a local MiniMind checkpoint. [Pretraining PR](https://github.com/jingyaogong/minimind/pull/974) · [Previous official-checkpoint comparison](../pretrain_rotation/README.md) · [Ubuntu regression and real CLI replay](https://github.com/YiyuZh/minimind/actions/runs/46807962081)

Community questions cover how to measure training progress beyond perplexity and how pretraining length affects model behavior. The measurements here apply to raw document continuation. [Evaluation question #623](https://github.com/jingyaogong/minimind/issues/623) · [Pretraining configurations #739](https://github.com/jingyaogong/minimind/issues/739) · [Maintainer on context length #841](https://github.com/jingyaogong/minimind/issues/841#issuecomment-5566414060)

## Two independent held panels

Both panels use a pinned eight-range sample of the official pretraining corpus. The discovery split excludes the 704 documents used in the preceding continuation studies. It includes 192 training documents and 144 held documents. The training split contains 48 short documents, 48 ending near the region of interest and 96 longer than all training windows. The held split contains 48 short endings (64–279 body tokens), 32 nearby endings (332–365) and 64 long documents (431 or more). The confirmation split has the same panel sizes and excludes all 1,040 prior documents, including the discovery training and held rows. Neither held panel shares a contiguous 32-token span with the training documents. The two held panels also share no such span. The original released model may have seen these documents during its initial pretraining. [Public corpus and byte-range sampler](../pretrain_sample_probe.py) · [Discovery plan frozen before training](https://github.com/YiyuZh/minimind/commit/1a46d88792ebcc8972d7c089e36f506f96114df5) · [Confirmation plan frozen before seeing its outcomes](https://github.com/YiyuZh/minimind/commit/1795ff9feb94c421489bfbbf62094019a6b812e7)

All trials start from the same released 64M dense pretraining weight. The optimizer, cosine schedule, BF16 autocast, clipping and checkpoint writer are the native pretraining CLI. An experiment-only loader groups four pairs into eight actual documents per update. Each trial runs two epochs and 48 AdamW updates at an initial learning rate of 1e-5. Seeds are 19, 47 and 83. All training tensors are padded to 400 to hold the compute shape constant. [Native runner and batch checks](cross_train.py) · [Official checkpoint](https://huggingface.co/jingyaogong/minimind-3-pytorch/blob/edba70ec15e06bc4280fbb96ac3383d73a7eab91/pretrain_768.pth)

## Discovery

The fixed control takes two genuine width-340 native windows for every pair. The mixed run uses widths 296 and 384 for a pair of long documents and switches sides in the next epoch. Both use width 340 for short and near-ending documents. Every corresponding optimizer step has identical document order, effective label count and count of genuine EOS labels. Each run has 111,630 shifted targets and 120 genuine EOS targets. Training at total token position 350 receives zero targets in fixed and 96 genuine continuation targets in mixed. The word budget and label identity can be controlled separately.

In the three matched-label arms, each minibatch supervises exactly the same token IDs at the same absolute positions in the source texts. Each run has 102,976 targets and 192 genuine EOS labels. On long and near-ending documents, short_context removes 64 early body tokens after BOS. Long_context retains them. Donor_context substitutes the paired training document's first 64 tokens. The first supervised target follows a genuine shared predecessor, so the artificial join in the donor control carries no label. This intervention changes both visible history and position relative to BOS. [Frozen selection and objectives](plan.json) · [All 15 training receipts](matrix.json)

The table gives early stops on the same 64 long documents at a 339-token prompt (seeds 19, 47, 83). The remaining columns show three-seed mean negative log likelihood in nats. Lower NLL gives the true target greater probability. All-target NLL always uses the true continuous document prefix. The reported short and near-ending EOS losses have 48 and 32 genuine endings respectively.

| Discovery schedule | Early stops / 64 | Short EOS NLL | Near EOS NLL | All-target NLL |
| --- | --- | ---: | ---: | ---: |
| Official checkpoint | 64 | 0.907 | 0.382 | 1.719 |
| Fixed 340 | 64, 64, 64 | 1.275 | 0.723 | 1.761 |
| Mixed 296/384 | 36, 29, 33 | 1.576 | 1.264 | 1.698 |
| Short context, identical targets | 64, 64, 64 | 1.088 | 0.535 | 1.774 |
| Long context, identical targets | 12, 9, 9 | 1.434 | 0.993 | 1.699 |
| Donor context, identical targets | 18, 13, 11 | 1.625 | 1.099 | 1.720 |

Mixed reduced premature endings at all three seeds. Its average short and near-ending NLL rose by 0.301 and 0.541 nats, exceeding the preregistered limits. At seed 47 the number preferring EOS on the eleventh **true-context** continuation step fell from 64/64 to 1/64. The correct first generated token remained at 42/64 and neither checkpoint generated an entire 16-token reference span. The matched-label runs also reduced early EOS when an unrelated oldest prefix was supplied. This locates a training effect beyond which gold words were included, while leaving room for an effect of the added context. [Complete length sweep](outcomes.json) · [Paired document intervals](paired-intervals.json) · [Discovery document-level records](observations.jsonl.gz)

## Confirmation with genuine ends

The discovery run added supervision at long-document positions and left 36 of the 48 near-ending training documents cropped before their true EOS each epoch. The follow-up factors target placement and loss weight independently. **Restore** replaces one previously supervised body target in each of those documents with its actual EOS after all intervening true context. **Double** gives each genuine EOS twice the ordinary weight. In a row with n active targets and one EOS, every other active target has weight (n−2)/(n−1). Every weight stays positive and the row still carries n units of supervision. **Restore + double** was the only primary comparison chosen for the fresh panel. All three interventions reuse the discovery documents, shuffled order, seeds and mixed width schedule. Two epochs restore 72 real endings. Fixed and mixed control weights are reused. [Confirmation plan](confirmation-plan.json) · [Nine further training receipts](confirmation-matrix.json)

| Confirmation schedule | Early stops / 64 | Short EOS NLL | Near EOS NLL | All-target NLL |
| --- | --- | ---: | ---: | ---: |
| Official checkpoint | 64 | 0.511 | 0.308 | 1.768 |
| Fixed 340 | 64, 64, 64 | 0.724 | 0.437 | 1.812 |
| Mixed 296/384 | 27, 30, 30 | 0.927 | 0.843 | 1.744 |
| Mixed + restore | 30, 30, 30 | 0.759 | 0.557 | 1.744 |
| Mixed + double | 29, 30, 30 | 0.641 | 0.549 | 1.743 |
| Mixed + restore + double | 30, 30, 30 | 0.537 | 0.362 | 1.743 |

The preregistered combination passed on the confirmation panel. Relative to fixed width, early stops fell from 64/64 to 30/64 for all three seeds, a 53.1 percentage point reduction (paired, length-stratified document-bootstrap interval 43.8–63.0 points). Nineteen documents stopped early in all three runs and 42 did so in at least one. Mean short EOS NLL improved by 0.188 nat, with a descriptive 95% interval of −0.294 to −0.088 for the loss difference. The near-ending difference was −0.075 nat with an interval of −0.211 to +0.100. All-target continuous NLL improved by 0.069 nat. The official starting checkpoint still scored its genuine endings slightly better than the combined recipe. The intervals condition on the three specified seeds and these corpus strata.

At seed 47, all 30 remaining early stops in the combined confirmation run followed an earlier divergence from the reference text. Thirty-four prompts ran the full 16 steps, including two exact reference continuations. The replay verified the fingerprints of each generated sequence. More training contexts reached beyond the problematic length, but the held documents still leave substantial room for improvement in the continuation itself.

[All confirmation scores and per-seed decision](confirmation-outcomes.json) · [Confirmation document-level records](confirmation-observations.jsonl.gz) · [Greedy continuation trace](greedy-trace.json)

## Retrieval transfer at the middle seed

A secondary check ran the separate retrieval CLI on 48 previously frozen fictional cases using raw-text prompts, top two passages and a 48-token generation budget. The official checkpoint, fixed, mixed and restore + double all saw 40 questions with complete retrieved evidence. All four produced 0/40 exact ranked answers and 0/20 pairs with both facts answered in both passage orders. In the combined recipe, 2/20 pairs shifted the relative probabilities in the correct direction under both orders, while zero pairs preferred the correct candidate under all four conditions. All 136 generation calls for that checkpoint reached the configured token cap. The official replay reproduced the prior per-case outputs and candidate scores exactly. This is a transfer check on plain pretraining weights before instruction tuning. [Transfer measurements](retrieval-transfer.json) · [Retrieval evaluation PR](https://github.com/jingyaogong/minimind/pull/975)

## Verification

The checkpoint CLI in the upstream PR independently matched all nine stopping histograms and gold-context EOS top choices for 64 long documents on three actual GPU checkpoints. On the 48 short and 32 near endings its maximum difference from the independent NLL calculation was below 0.000001 nat. CPU checks compare to the model's native shifted cross-entropy and scalar greedy generation. Windows and Ubuntu both pass eight pretraining-specific unit tests. The seven submitted heads pass 70/70 tests together in the contributor fork. [CUDA CLI comparison](cuda-cli.json) · [Windows CPU CLI](windows-cli.json) · [Portable environment and hashes](receipt.json) · [Ubuntu checks](https://github.com/YiyuZh/minimind/actions/runs/46807962081)

During development a numerical guard on the first doubled-weight minibatch identified a 0.0000467-nat difference between native mean CE and an FP64 average of unreduced losses. The final runner retains the native mean and independently verifies the added weight correction against explicit FP64 weights on every batch. All nine follow-up runs were executed under this final check before confirmation evaluation. Both the maximum correction error and the native reduction difference are recorded per run. [Weight calculation and checks](end_train.py)

## Reproduction

Use absolute paths for WORK, SOURCE, CANDIDATE and HERE. HERE is this directory. Check out SOURCE at `ec67b62280f9c908a656b2ef0d8b5f81b6fe86f5` and CANDIDATE at `3e1580580531bfecaaeddff42010f1661cdf8f0e`. Place the official weight in `WORK/weights/pretrain_768.pth`. Copy the previous public [plan](../pretrain_rotation/plan.json) to `WORK/results/pretrain-window-study/inputs/plan.json`. The source text and the training checkpoints stay in the working directory. The study publishes content hashes, scores, token-generation fingerprints and complete experiment scripts. The environment uses Python 3.12, PyTorch 2.6.0+cu124, Transformers 4.57.6, Datasets and psutil.

```sh
python "$HERE/../pretrain_sample_probe.py" sample "$WORK/validation-inputs"
python "$HERE/cross_plan.py" "$WORK/validation-inputs/pretrain-sample.jsonl" "$WORK/results/pretrain-window-study/inputs/plan.json" "$SOURCE" "$WORK/results/pretrain-context-study/inputs"
python "$HERE/cross_train.py" "$WORK" "$SOURCE"
python "$HERE/cross_eval.py" "$WORK" "$SOURCE"
python "$HERE/cross_cli.py" "$WORK" "$CANDIDATE"
python "$HERE/end_plan.py" "$WORK" "$SOURCE"
python "$HERE/end_train.py" "$WORK" "$SOURCE"
python "$HERE/end_eval.py" "$WORK" "$SOURCE"
python "$HERE/trace_stops.py" "$WORK" "$SOURCE"
```

To repeat the secondary retrieval check, use a Git worktree at f63c77ae11e4d43ac627477ed51d5ad00ad9f411 for RETRIEVAL. Generate the public fixture with `python "$HERE/../teacher_retrieval_cases.py" "$WORK/results/teacher-selection/inputs"`, then run `python "$HERE/cross_transfer.py" "$WORK" "$RETRIEVAL"`.

The public command runs independently of this training experiment. From the candidate repository root, supply a JSONL file with one complete held document in each text field.

```sh
python scripts/eval_pretrain_boundaries.py --data_path held-out.jsonl --weight_path out/pretrain_768.pth --prefix_lengths 331 339 347 383 --horizon 16
```

A prefix length includes BOS. A document must have the full requested number of genuine future tokens to enter the premature-stop denominator. The separate natural-end denominator uses complete prompts up to `--end_max_tokens`, which defaults to the largest requested prefix. An empty group reports zero observations and a null mean. Rows containing embedded BOS, EOS or PAD are counted and skipped.
