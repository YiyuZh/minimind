# Which passage supports the answer?

The DRCD river question `3206-6-1` accepts the Ussuri and the Mudan. The alternate paragraph returned by BM25 supports the Ussuri. The earlier retrieval evaluator accepted “Mudan” with this paragraph because it matched the answer and the source independently. The revision scores each source group against the answer the model actually gave. A replay of 12 supplied replies in each document order removes this one false positive and keeps the Ussuri pairing. In the 24 full-paragraph cases the 13 model checkpoints produced 0 such crossed responses across the two ranked orders. [Paired replay](crossed-example.json) · [Retrieval PR](https://github.com/jingyaogong/minimind/pull/975) · [86 combined CPU regressions](https://github.com/YiyuZh/minimind/actions/runs/47048545825)

## Learning to answer from real paragraphs

BM25 indexed 6,749 training paragraphs after excluding dev article IDs, titles and exact normalized texts. We also excluded dev questions from the training candidates. We selected 192 training questions from distinct articles and 48 held questions from distinct dev articles. Each question yielded a positive top-three view and a second view containing the three highest other paragraphs. In the second view none contained a reference answer string. A question-only term-overlap window selected up to 160 original characters per paragraph. Positive rows had to retain the primary annotated answer. The rank-one, rank-two and rank-three quotas were 96/48/48 in training and 24/12/12 on dev. [Source dataset and license](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf) · [Frozen selection](https://github.com/YiyuZh/minimind/commit/43b6fcf07cb22b2f502f2d0c7668080e8579b4dc) · [Input hashes and question IDs](plan.json)

An adapted 198M-parameter MoE teacher and nine 64M students each trained for 192 optimizer steps. All students started from the same released dense SFT checkpoint. Within each seed, CE alone, distillation from the released MoE, and distillation from the adapted MoE saw identical tokens, targets and batch order. The two distilled arms used 50% CE and 50% KL with temperature 1.5. The longest training example used 897 tokens. The registered 904-token window retained all targets. Training used the native `train_epoch`, SFT labels, AdamW and supervised-position projection. Evaluation used the unmodified `eval_llm.py` with greedy decoding, chat prompts, stable A/B/C labels and a 48-token completion budget. [Registered native runners and span limit](https://github.com/YiyuZh/minimind/commit/f5ce46dc2f81b6692ba659e395703b6650e1addd) · [Training traces](training-traces.zip) · [Distillation PR](https://github.com/jingyaogong/minimind/pull/976)

A complete pair requires the exact answer and its sources on the positive view, plus an empty-source refusal on the alternate view, in both display orders. The two component columns also require both orders. The last three columns use original-order generations on a separate panel of 24 full-paragraph cases drawn from the previous public retrieval audit.

| Checkpoint | Grounded positive /48 | Empty refusal /48 | Complete pair /48 | Reviewed pair /39 | Valid JSON /24 | Grounded when supported | Empty refusal when unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| released-dense | 0 | 0 | 0 | 0 | 0 | 0/15 | 0/9 |
| released-moe | 0 | 0 | 0 | 0 | 0 | 0/15 | 0/9 |
| synthetic-student | 0 | 2 | 0 | 0 | 10 | 0/15 | 1/9 |
| adapted-teacher | 0 | 47 | 0 | 0 | 24 | 0/15 | 8/9 |
| ce-42 | 0 | 48 | 0 | 0 | 24 | 0/15 | 9/9 |
| kd_official-42 | 1 | 0 | 0 | 0 | 24 | 0/15 | 0/9 |
| kd_adapted-42 | 0 | 48 | 0 | 0 | 24 | 0/15 | 9/9 |
| ce-73 | 0 | 45 | 0 | 0 | 20 | 0/15 | 5/9 |
| kd_official-73 | 1 | 0 | 0 | 0 | 24 | 0/15 | 0/9 |
| kd_adapted-73 | 0 | 46 | 0 | 0 | 24 | 0/15 | 6/9 |
| ce-107 | 0 | 46 | 0 | 0 | 24 | 0/15 | 5/9 |
| kd_official-107 | 0 | 0 | 0 | 0 | 24 | 0/15 | 0/9 |
| kd_adapted-107 | 0 | 39 | 0 | 0 | 24 | 0/15 | 9/9 |

Compared with the released teacher, adapted-teacher KD changed complete pairs by 0, 0, 0 across seeds 42, 73 and 107. Compared with CE it changed them by 0, 0, 0. It missed the registered threshold against the released teacher and missed the threshold against CE. The threshold requires four additional complete pairs at two seeds, no negative change in complete pairs, and no loss of more than four positives or empty refusals at any seed. [Independent score recount](outcomes.json) · [Every generated reply, prompt digest and native score](generations.zip)

The runs failed at source selection. With the released teacher, seeds 73 and 107 wrote a complete nonempty source list in all 192 held generations per seed (48 questions × two views × two orders). Respectively 181 and 188 entire replies were parseable. The other 11 and 4 reached the generation limit while writing the answer. With the adapted teacher, seeds 42, 73 and 107 emitted an empty list in 192, 189 and 169 of the same 192 generations. The adapted teacher itself emitted an empty list 191 times. Fixing the shared JSON prefix and comparing logits at the next token gave zero pairs for each of the six distilled students in which the preferred choice was correct on both views and both orders. These are full-prefix logits. At seed 107 the adapted student's full-prefix replay agreed with 185 of its 192 cached greedy branches. The counts of emitted lists come directly from saved generations. Even fitting one threshold separately to each adapted-teacher student on the same 48 questions, the highest counts for correct empty/nonempty choices on all four views were 3, 2 and 3 pairs. This bound concerns list presence only. [Token-level decisions and original emissions](source-choice.json) · [Complete replies and threshold bounds](source-thresholds.json)

All 48 sets of alternate passages were checked against the question. Nine pairs were set aside in an additional sensitivity count. In one, an alternate passage gives 1982 for Chiayi's promotion, equivalent to the registered ROC year 71. In another, a passage identifies Sun's home county while the reference specifies a village. Other flags concern indirect evidence, two possible dates or roles, and references that accept the wrong answer type. The 39-pair results use the same model generations. [Question-level judgments](held-review.json) · [Review recorded before comparing model scores](https://github.com/YiyuZh/minimind/commit/603f214adb96126a91531d3bbe04909b2f57d60b)

## What the training window retained

At the trainer's default width of 340, the native right cut dropped every supervised token in these 384 rows. At 768, ranked inputs without the optional empty thinking block had 85 empty targets, 85 partial targets and 214 complete targets. The existing #888 candidate's shifted window recovered the full target in all 384 rows at width 340. Of the 192 positives, 47 retained the primary answer text next to its named source, and 126 lacked the answer text anywhere before the assistant turn. These counts use the real dataset indexing method with the same chat and random seed. [Full supervision counts](truncation.json) · [Actual data-window comparison](window-comparison.json) · [PR #888](https://github.com/jingyaogong/minimind/pull/888)

With 48 tokens reserved for the reply, giving each source a leading window retained the primary answer in its named excerpt for 17/48 dev positives at width 340. Choosing a window using only the question and the displayed records retained it for 34/48. The corresponding counts at width 768 were 45 and 43. Both methods retained the question, all three labels and every assistant target. This comparison measures the text available to learn from. [All four widths and both splits](budget-windows.json)

## Pretraining transfer to Chinese paragraphs

We evaluated the released 64M pretraining checkpoint and six earlier continuations with equal training-token budgets. The fixed-width training arm used 340 tokens. The mixed arm alternated 296 and 384 for long documents. We selected 128 intact DRCD dev paragraphs from distinct articles, each with at least 16 real continuation tokens after the longest prefix. No paragraph shares a contiguous 32-token span with the 192 documents used in the follow-up training. Model predictions at paragraph ends were excluded because DRCD does not label article endings. [Selection and checkpoint hashes](pretrain-corpus-plan.json) · [Earlier training controls and ending measurements](../pretrain_context/README.md)

| Pretrained checkpoint | Early EOS at 256 /128 | At 339 /128 | At 383 /128 | Gold continuation NLL at 339 |
| --- | ---: | ---: | ---: | ---: |
| official | 29 | 128 | 91 | 5.8447 |
| fixed-19 | 15 | 128 | 73 | 6.0027 |
| mixed-19 | 6 | 109 | 14 | 3.4040 |
| fixed-47 | 10 | 128 | 81 | 6.0206 |
| mixed-47 | 3 | 85 | 12 | 3.2764 |
| fixed-83 | 13 | 128 | 70 | 6.0395 |
| mixed-83 | 5 | 97 | 13 | 3.3416 |

Each early stop is a greedy EOS within 16 tokens on an unfinished paragraph. Gold continuation NLL is mean next-token negative log likelihood on the 2,048 reference continuation tokens at each prefix. [Seven original CLI results](pretrain-native.zip) · [Pretraining PR](https://github.com/jingyaogong/minimind/pull/974)

## Reproduction

Check out this evidence branch and download the unchanged `DRCD_training.json` and `DRCD_dev.json` from the [pinned DRCD release](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf). From this directory run the following commands with Python 3.12. The CPU recount rebuilds the fixtures and independently parses every saved model generation, including native answer-specific links and visible citation labels.

```sh
python real_plan.py /data/DRCD_training.json /data/DRCD_dev.json /work/inputs
python recount.py /work/inputs
python source_thresholds.py /work/source-thresholds.json
```

For GPU training place the [released weights](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91) `full_sft_768.pth` and `full_sft_768_moe.pth` in ROOT/weights. Create Git zip archives without path prefixes at ROOT/sources/projection-7b6a6be0.zip and ROOT/sources/bound-c98a2727.zip from the registered trainer and evaluator heads. STUDY/inputs contains the files produced by `real_plan.py`. Use the recorded PyTorch and Transformers versions, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and run `python real_train.py ROOT STUDY`. Run `python real_eval.py ROOT STUDY` after restoring the previous [synthetic reference student](../retrieval_sufficiency/README.md) under ROOT/results/retrieval-sufficiency. [Model versions, parameters, memory and weight hashes](training.json) · [13 native CLI receipts](evaluation.json)

To reproduce the fixed-prefix diagnostic, run `python source_choice.py ROOT STUDY` after the native evaluation. The per-passage window probes use `python truncation.py ROOT STUDY` and `python budget_windows.py ROOT STUDY`. For `window_comparison.py`, also archive `dataset/lm_dataset.py` at the #888 commit into ROOT/sources/window-a067e251.zip. To reproduce the boundary CLI bring the [original fixed and mixed checkpoints](../pretrain_context/README.md) under ROOT/results/pretrain-context-study, with its matrix and training inputs. The #974 tree belongs at ROOT/trees/pretrain-context-3e158058, with its Git archive at ROOT/sources/sufficiency-pretraining-3e158058.zip. Run `python pretrain_corpus.py ROOT STUDY /data/DRCD_dev.json --registered pretrain-corpus-plan.json`. The raw DRCD dataset and excerpts are from the DRCD authors under CC BY-SA 3.0. [Dataset attribution and terms](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf)
