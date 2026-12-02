# Does the student change its answer when the question changes?

Eighteen short distillation runs on the same retrieval conversations achieved **0/40** changed-question pairs with all four answers correct. This includes a controlled reversal of the teacher's preference and a positive control assigning 90% probability to the known answer's distinguishing token. At seed 42, every training arm answered 40 of 80 complete questions correctly in ranked order. Every arm also gave the same completed non-abstaining answer to both questions in all 40 pairs, in each passage order. [Independent outcomes](outcomes.json) · [Per-case answers and candidate scores](case-observations.jsonl.gz)

## Two comparisons on the same records

The panel contains four site names excluded from training, five fields (locker, colour, hour, group and a two-source join), 80 answerable records and 16 joins missing one required source. The top two passages contain all required sources on the 80 complete records. A **query pair** changes the requested entity in identical ranked passages. A **fact pair** changes the facts while keeping the question and ranking fixed. Each comparison is evaluated in both passage orders. A pair succeeds only when all four generations produce an accepted whole answer before the cap. We separately score the two full canonical short answers including EOS and count switches in both passage orders. [Frozen panel and training intervention](https://github.com/YiyuZh/minimind/commit/9e52ef5090776c89c7fbc2068122d00637c1b4f1) · [96 input cases](held.jsonl) · [Retrieval PR #975](https://github.com/jingyaogong/minimind/pull/975)

## Controlled teacher intervention

The 200 training records are byte-identical to the earlier teacher-ranked cohort. They contain 160 complete examples and 40 missing-source examples. Within each seed every token presented to the student, its CE labels, the shuffled slot order and the native chat rendering match across all six runs. Each run starts from the official 64M Dense SFT student with the same frozen MoE SFT teacher. Every arm trains for 40 native AdamW updates, batch size 5, one epoch, width 192, learning rate 2 × 10⁻⁵ and temperature 1.5. CE uses only hard labels. The other arms use 0.5 CE + 0.5 full-label KL. Native teacher and CE controls at seeds 42 and 73 reproduce earlier checkpoints. Both seed-107 controls reproduce direct native training. All 91 saved parameter tensors match in each of the six comparisons. [Training code](binding_train.py) · [Training receipts](training.json)

At the first different tokenizer ID of the two canonical answers, aligned supervision gives the larger of the two native teacher logits to the gold answer, and reversed supervision gives it to the competing entity's answer. This leaves the two-token mass and the full teacher entropy unchanged. The 90/10 and 10/90 oracle controls place all mass on these two tokens at this single position. All other positions and the 40 missing-source examples retain their native teacher distribution. These controls require a known gold answer and distractor. The vocabulary was never constrained during student evaluation. [Per-batch teacher and input traces](training-traces.zip)

| Training arm | Ranked exact / 80 | Same answer / completed query pairs | Missing-source abstentions / 16 |
| --- | --- | --- | --- |
| CE | 40, 40, 40 | 40/40, 40/40, 40/40 | 8, 8, 8 |
| Native CE + KL | 40, 38, 15 | 40/40, 36/37, 20/40 | 16, 16, 16 |
| Permute toward gold | 40, 37, 13 | 40/40, 38/39, 15/39 | 10, 16, 16 |
| Permute toward foil | 40, 38, 14 | 40/40, 38/38, 18/40 | 16, 16, 16 |
| 90/10 gold / foil | 40, 40, 39 | 40/40, 39/40, 40/40 | 10, 8, 8 |
| 10/90 gold / foil | 40, 40, 40 | 40/40, 40/40, 39/40 | 10, 8, 8 |

Values in each cell follow seeds 42, 73, 107. The repeated column requires a completed nonempty non-abstention and equality across questions in each order. A model can give different answers in the two passage orders and still repeat across questions within each order. The native teacher achieved 3/80 ranked exact and the starting Dense student 0/80. The 18 trained models scored 0/40 strict fact pairs and 0/20 eight-generation groups as well. The preregistered query-pair improvement criterion failed. These are fixed synthetic panels, one student and teacher, and one short training schedule. [Primary comparison and field-level results](outcomes.json)

## What the teacher actually placed on the answer

At temperature 1.5 the teacher favored the gold token over the annotated foil at 81, 78 and 79 of 160 positions across seeds. The median probability mass of the two tokens together was 0.173%, 0.177% and 0.177%. The native KL logit gradient pointed toward the gold token relative to the foil at 94, 93 and 90 positions. This gradient depends on the student distribution as well as the teacher. Reversing two teacher probabilities that together carry little mass makes a small direct change to this part of the gradient. The larger oracle interventions also failed the strict generation test. The 2,880 recorded position interventions passed an independent finite-difference check of the signed temperature-scaled KL logit contrast. [Diagnostics](teacher-diagnostics.json) · [Independent calculation](analyze_teacher.py)

A separate replay rendered all 160 supported examples both ways. With the empty thought block removed, the vocabulary winner at the factual position was `<think>` on 160/160. With that block already in the prompt, it was `根据` on 160/160. The official teacher's two candidate tokens never ranked first in either rendering, at either tested temperature and in either tested precision. With the FP32 training teacher and the empty block included at T=1.5, changing only the question flipped the preferred candidate on 0/80 comparisons. The median absolute A/B log-odds change was 0.024 for changing the question and 0.532 for reversing the passages. These are first-divergent-token measurements. The reported whole-answer scores include the remainder of the candidate and EOS. [1,280 measured distributions](prefix-calibration.json)

The native training teacher runs in FP32 and the student forward pass uses BF16 autocast. The CUDA retrieval CLI casts inference weights to FP16, then computes candidate log probabilities in FP32 from its output logits. The earlier teacher-selection reproduction note now describes that distinction. [Earlier teacher-selection method](../teacher_selection_reproduction.md)

## Giving the teacher an answer opening

After observing the vocabulary winners, we registered a separate diagnostic on four other site names. An empty cue, a neutral answer opening, a cue naming the requested subject and a cue naming the competing subject all receive the same underlying user questions and ranked passages. Neither the gold nor foil value appears in any cue. The correct-subject cue is generated from the question text. We scored complete candidate continuations and generated up to 12 new tokens **after** the supplied opening. Each arm produces 160 complete-condition continuations across both orders and 16 ranked partial-source continuations. [Diagnostic frozen before scoring](https://github.com/YiyuZh/minimind/commit/b8823c8c66b08f24d243171bf0c642858b1f841c) · [704 generated continuations](cue-observations.jsonl.gz)

| Supplied assistant opening | Median mass on gold + foil | Either candidate is the next-token vocabulary winner / 160 | Ranked exact / 80 | Four exact suffixes across changed queries / 40 |
| --- | ---: | ---: | ---: | ---: |
| Empty | 0.11% | 0 | 0 | 0 |
| Neutral | 4.94% | 3 | 1 | 0 |
| Requested subject and field | 81.19% | 149 | 38 | 0 |
| Competing subject and field | 81.89% | 150 | 30 | 0 |

Naming the requested subject raised the ordinary ranked exact count to 38/80. Naming the competing subject yielded 30/80. With the requested cue, neither query pairs nor fact pairs had a four-generation hit. Withdrawing a required source yielded 0/16 abstentions in each cue condition. In 176/176 paired inputs the two subject cues had equal tokenized length. The suffix scores refer to prompted teacher behavior. The earlier 18-checkpoint student panel used a 48-token cap and no answer cue. [Prefill outcomes](cue-outcomes.json) · [Prefix and question construction](cue_plan.py)

## Reproduction and verification

Run the public evidence check with Python 3.12 from this directory.

```sh
python verify_public.py
```

For a GPU reproduction, use the fork checkout containing this directory (`HERE`), a worktree at [distillation #976's tested head](https://github.com/YiyuZh/minimind/commit/7b6a6be0b44bcd5f3ec2dc30709c99502c46042f) (`TRAINER`), the [initial two-axis evaluation commit](https://github.com/YiyuZh/minimind/commit/e47b6fc70320851815a41d453657a3e7a4e5b562) (`EVAL`), and the [submitted repeated-answer evaluation commit](https://github.com/YiyuZh/minimind/commit/b3ed411cb8b39adbc358a09874fd038c4d425074) (`FINAL`). Use absolute paths. Place the official `full_sft_768.pth` and `full_sft_768_moe.pth` in `WORK/weights`. Keep `STUDY` on the same volume as the weight directory for the native trainer's hard links. The experiment used Python 3.12, PyTorch 2.6.0+cu124, Transformers 4.57.6, Datasets, psutil and an RTX 4070 Ti SUPER.

```sh
python "$HERE/binding_plan.py" "$STUDY/inputs" "$EVAL"
python "$HERE/binding_train.py" "$WORK" "$TRAINER" "$STUDY"
python "$HERE/binding_eval.py" "$WORK" "$EVAL" "$STUDY"
python "$HERE/binding_package.py" "$STUDY" "$STUDY/public"
python "$HERE/prefix_calibration.py" "$WORK" "$TRAINER" "$STUDY"
python "$HERE/resource_replay.py" "$WORK" "$TRAINER" "$STUDY"
python "$HERE/final_replay.py" "$WORK" "$EVAL" "$FINAL" "$STUDY"
python "$HERE/cue_plan.py" "$STUDY/cue-inputs"
python "$HERE/cue_probe.py" "$WORK" "$FINAL" "$STUDY"
```

Every training checkpoint was checked by SHA-256 before its evaluation. The public case records allow the 1,920 case outcomes to be recounted offline. The final report change added repeated-answer counts. We replayed it from all 20 full CLI reports and reran one 96-case checkpoint on the final CLI. Its generations, finish reasons and whole-answer scores matched. Native and Transformers CLI paths also passed the CPU cross-pair checks. Windows and Ubuntu each passed 15 retrieval tests. The seven PR heads together passed 73 tests on the contributor fork. [Final CLI replay](final-replay.json) · [Ubuntu CI](https://github.com/YiyuZh/minimind/actions/runs/46818220370)

On Windows the initial RSS counter in the training matrix observed the venv launcher. A separate 40-update replay measured the training worker and its descendants, reproduced the full saved state and every teacher trace, and recorded 2.58 GiB process-tree working set, 2.17 GiB peak allocated GPU memory and 2.43 GiB reserved. [Measured replay](training-resource-replay.json)
