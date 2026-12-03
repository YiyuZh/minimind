# Can MiniMind tell when one retrieved record is enough?

A single record can contain the requested value or a plausible value for a different object. An earlier MiniMind student refused both inputs. This study varies where the same distractor appears during training, tests which teacher transfers the behavior, and checks whether the same distinction can be learned during continued pretraining. All records about venues are synthetic. [Previous one-record experiment](../retrieval_source/README.md) · [Retrieval PR](https://github.com/jingyaogong/minimind/pull/975)

## Retrieval and distillation

Each training pair has one answer and one refusal. In the shortcut corpus, the extra document always goes with the answer. In the balanced corpus, it goes with the refusal on half the pairs. The question, two target strings, total input tokens and combined multiset of document IDs and text match for every pair. We crossed this change with fixed IDs or IDs rotated across worlds and epochs. Two 198M-parameter MoE teachers and 21 dense 64M students each received 360 optimizer updates. All three distillation arms used the same balanced student inputs and supervised labels within a seed. [Frozen protocol](plan.json) · [Actual training receipts](training.json)

The test uses six new venue names. Each of 48 single-record pairs requires a correct value and exact supporting ID for the sufficient record, plus an explicit refusal with an empty source list for the insufficient record. The seeds in each cell are 42, 73 and 107. The last column reuses the **same record** and changes only the object in the question. Each of the 48 such comparisons requires one grounded answer and one empty-source refusal.

| Student supervision | Complete pairs / 48 | Grounded answer on sufficient / 48 | Empty refusal on insufficient / 48 | Same record, changed question / 48 |
| --- | --- | --- | --- | --- |
| Fixed IDs, shortcut counts | 0 / 0 / 0 | 0 / 0 / 0 | 48 / 48 / 48 | 0 / 0 / 0 |
| Fixed IDs, balanced counts | 9 / 16 / 0 | 39 / 32 / 48 | 9 / 16 / 0 | 0 / 0 / 0 |
| Rotated IDs, shortcut counts | 0 / 0 / 0 | 2 / 0 / 0 | 46 / 48 / 48 | 0 / 0 / 0 |
| Rotated IDs, balanced counts | 16 / 3 / 32 | 32 / 7 / 48 | 32 / 38 / 32 | 16 / 0 / 32 |
| KD from released MoE | 5 / 9 / 14 | 39 / 29 / 25 | 5 / 12 / 19 | 0 / 0 / 0 |
| KD from shortcut-trained MoE | 0 / 0 / 1 | 0 / 0 / 1 | 48 / 48 / 48 | 0 / 0 / 1 |
| KD from balanced-trained MoE | 14 / 32 / 16 | 14 / 48 / 32 | 35 / 32 / 32 | 1 / 32 / 16 |

The balanced teacher improved the student's completed pairs by 14, 32 and 15. The students also lost 13, 16 and 16 correct missing-evidence refusals. All three comparisons missed the registered rule allowing at most four lost refusals per seed. The fixed-ID students illustrate how a positive aggregate can hide an object-selection failure. Their successful pair counts reached 9 and 16, while changing only the question on the same record produced zero correct response switches in every seed. [Per-seed decisions and field-level results](outcomes.json) · [Distillation PR](https://github.com/jingyaogong/minimind/pull/976)

The seed-73 balanced-teacher student saw `D 岚榭西馆的取件柜号是4。` alone. Asked for the west venue's locker number, it returned `{"sources":["D"],"answer":"4"}`. Asked for the east venue's number on that identical input, it returned `{"sources":[],"answer":"资料不足"}`. Across the 24 two-object blocks it handled all four response decisions in 16. Its 32/48 complete pairs survived a permutation within A–E. Substituting U–Y for the same IDs reduced that score to 0/48. All 21 students scored 0/30 on the separate multi-record test requiring both questions and both ranks to return the correct value and sources. [Held records](held-main.jsonl) · [Raw responses](retrieval-reports.zip)

## Continued pretraining

Nine runs started from the same released dense pretraining checkpoint. Each step used eight factual documents and two ordinary-text windows. Each group has the same multiset of sentences at every position and the same target-token histogram across the three arms. The factual documents either repeat the target record, describe two objects with the same value, or describe two objects with competing values. Each arm ran 288 native pretraining updates at each of seeds 19, 47 and 83. [Frozen protocol](pretrain-plan.json) · [Step traces](pretraining-traces.zip)

| Checkpoint | Correct first clause on new values / 256 | All four changed-question outputs correct / 64 | Mean ordinary-text token NLL |
| --- | --- | --- | --- |
| Released pretraining checkpoint | 127 | 0 | 1.7684 |
| Repeat the target record | 106 / 78 / 107 | 0 / 0 / 0 | 2.5998 / 2.5761 / 2.5902 |
| Two objects with equal values | 105 / 71 / 106 | 0 / 0 / 0 | 2.5803 / 2.5813 / 2.5966 |
| Two objects with competing values | 0 / 0 / 5 | 0 / 0 / 0 | 2.5974 / 2.5837 / 2.5823 |

The competing-value layout produced no additional strictly correct question pairs on eight new venue names and new values. Relative to the official checkpoint, its mean token loss rose by 0.8194 nats on 144 held ordinary documents, and its mean short-document end-token loss rose by 1.2499 nats. The registered allowances were 0.05 and 0.15. The same texts and training budget isolate the effect of arranging these facts. The results apply to this mixture, these steps and this checkpoint. [Individual generations and document losses](pretraining-reports.zip) · [Pretraining PR](https://github.com/jingyaogong/minimind/pull/974)

## Reproduce the measurements

From the root of this verification branch, run the following command with Python 3.11 or newer. It regenerates both synthetic protocols, verifies training and report hashes, parses the generated answers and citations, and recomputes all decisions.

```sh
python verification/retrieval_sufficiency/recount.py
```

There are 30,960 retrieval condition outputs across 43 panels. Identical prompts share a completion. Every primary one-document prompt was decoded individually. Of 4,472 scalar comparisons with equal-length batching, 4,458 matched. The primary scores use the scalar responses. Two full native CLI runs each matched all 720 reported conditions. All 2,560 primary pretraining continuations were decoded individually. The other wording and vocabulary panels use equal-length batches. The natural-text measurements use a separate FP32 model and reproduce the released checkpoint's earlier reference scores. [Full native CLI reports](native-commands.zip) · [Training and evaluation receipts](pretrain-evaluation.json) · [CPU regression and CLI checks](https://github.com/YiyuZh/minimind/actions/runs/46837957325)

To rerun the GPU experiments, generate the synthetic inputs with `sufficiency_plan.py` and `pretrain_plan.py`. Use the source revisions and released weight hashes in their plans. `sufficiency_train.py` and `sufficiency_eval.py` use the training and batched-decoding helpers in the sibling retrieval study. `pretrain_matched.py` runs the native training CLI with whole matched groups. `pretrain_measure.py` scores free continuations, candidate likelihoods and held natural texts. The 192 ordinary training documents and 144 evaluation documents use the earlier public corpus selection. [Retrieval helpers](../retrieval_source/) · [Ordinary corpus preparation](../pretrain_context/README.md) · [Source PR heads and integration run](https://github.com/YiyuZh/minimind/actions/runs/46837957325)

Use Git checkouts at `7b6a6be0` (TRAINER), `6a399fe9` (REFERENCE), `377e4d55` (EVALUATOR) and `3e158058` (PRETRAIN). Set HERE to this directory, ROOT to the experiment root, and STUDY to an output directory. Place the released `full_sft_768.pth`, `full_sft_768_moe.pth` and `pretrain_768.pth` in `$ROOT/weights`. The ordinary corpus recipe above writes training data, the independent evaluation panel and its official reference under `$ROOT/results/pretrain-context-study`. [Versioned official weights](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$STUDY/natural-reference"
cp "$HERE/../pretrain_context/cross_eval.py" "$HERE/../pretrain_context/cross_plan.py" "$HERE/../pretrain_context/cross_train.py" "$STUDY/natural-reference/"
python -B "$HERE/sufficiency_plan.py" "$STUDY/inputs"
python -B "$HERE/pretrain_plan.py" "$STUDY/pt-inputs" "$HERE/../pretrain_context"
python -B "$HERE/sufficiency_train.py" "$ROOT" "$TRAINER" "$REFERENCE" "$HERE/../retrieval_source" "$STUDY"
python -B "$HERE/sufficiency_eval.py" "$ROOT" "$EVALUATOR" "$HERE/../retrieval_source" "$STUDY"
python -B "$HERE/pretrain_matched.py" "$ROOT" "$PRETRAIN" "$HERE/../retrieval_source" "$STUDY"
python -B "$HERE/pretrain_measure.py" "$ROOT" "$PRETRAIN" "$HERE/../retrieval_source" "$STUDY"
```
