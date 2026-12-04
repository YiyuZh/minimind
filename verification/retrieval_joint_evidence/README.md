# When a retrieval answer needs two records

A question asks for the capacity of the Lahore Eagles’ home ground. One sentence names Gaddafi Stadium as their home ground. Another gives its capacity as 27,000. If the first sentence is removed, the capacity is still visible, and an article about the Lahore Lions still names the stadium. The remaining text does not establish where the Eagles play. [Original questions and displayed passages](inputs.zip)

## Training targets

In MiniMind, `answer_spans` lists quotes that can each support an answer. With that representation either of the two records above produces an answer target. The grouped `answer_span_sets` representation preserves both premises. The training exporter can skip partial evidence or emit an empty-source refusal. One excerpt covering both quotes can supply both premises. [Implementation in #975](https://github.com/jingyaogong/minimind/commit/04c9dfb18bcb0907d29856494f13f18171519a22)

We screened 145 HotpotQA bridge questions and retained 56 after checking the two premises and the three distractors individually. The first 32 questions supplied four training views each. The remaining 24 supplied one complete view, one with each premise individually and one with neither premise. Every view displays three sentences. All 280 article titles are distinct across the 56 questions. [Selection protocol](protocol.json) · [Decisions](review.json) · [Data and input hashes](inputs-manifest.json)

| Training representation | Answer targets in 128 training rows | Refusals | Answer targets in 96 held rows | Refusals |
| --- | ---: | ---: | ---: | ---: |
| Either quote | 128 | 0 | 72 | 24 |
| Both quotes required | 64 | 64 | 24 | 72 |

The 48 held rows displaying a single necessary premise all changed from an answer with one citation to a refusal. Across the public distractor validation split, 7,404 of 7,405 questions had all supporting sentences available. Removing one published fact at a time yielded 18,001 views. The flat representation still produced an answer in every view. Grouping all published facts produced none. This full-split count measures agreement with the published sentence groups. Alternative evidence was reviewed individually for the 56-question panel. [Corpus replay and four prior span-file hashes](corpus.json)

The four prior Chinese evaluation files and all six prior training files reproduced byte for byte. Windows and Ubuntu each passed 43 retrieval tests. The seven PR heads passed 101 tests together on Ubuntu. The CLI check exported two identical cited answers for the complete case in forward and reverse order, then two empty-source refusals for the partial case. [Validation](validation.json) · [CI](https://github.com/YiyuZh/minimind/actions/runs/47094855877)

## What the released teacher selected

The released 198M MoE saw the question, the reference answer and three passages. Four single-token codes represented the three possible citation pairs and abstention. We rotated the code assignments four ways in each passage order, averaged log probabilities for each option and accepted selections agreed on by both orders. The Chinese DRCD probe used individual citations as its three source options. [Method](teacher.py) · [Raw probabilities and Chinese extracts](teacher-output.zip)

Among the four codes, `1` had the highest probability on all 2,176 prompts. Only one unrestricted next-token prediction was one of the four codes. After rotating and averaging, the teacher selected an empty set on all 96 held English views, including the 24 complete ones. On 24 Chinese pairs it selected the correct source on 12 supported rows and an empty set on five missing rows. It got both views right on two pairs. All five correct empty sets came from disagreement between passage orders. Separately, 80 of 96 freely generated Chinese quote requests reached the 96-token cap. None returned the registered relation as a verbatim extract or the exact requested refusal. [Independent recount](teacher-scores.json)

## What the students generated

We fitted 15 dense 64M students from the same released checkpoint. Five policies used the same 32 questions, three seeds, six epochs, 192 updates per fit and a 512-token cap. KD combined cross entropy with the released MoE teacher's logits. The shuffled control reassigned the joint targets within each question. It retained the exact target multiset and the same number of supervised tokens per seed. [Training receipts](training.json) · [All 2,880 training steps](training-traces.zip) · [Matched control](matched-control.json)

Each cell lists counts out of 24 in seed order 42, 73, 107. A component must hold in both passage orders. The supported input requires the value and both correct citations. Each missing input requires a refusal with empty citations.

| Hard targets and loss | Both citations on supported input | False refusal on supported input | Correct refusal with value alone | Correct refusal with bridge alone | Correct refusal with neither |
| --- | --- | --- | --- | --- | --- |
| Either quote, KD | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Both quotes, KD | 5 / 2 / 2 | 0 / 1 / 4 | 0 / 2 / 6 | 0 / 4 / 2 | 0 / 2 / 3 |
| Teacher-selected pair, KD | 0 / 0 / 0 | 24 / 24 / 24 | 24 / 24 / 24 | 24 / 24 / 24 | 24 / 24 / 24 |
| Both quotes, CE | 3 / 2 / 0 | 10 / 10 / 24 | 10 / 12 / 24 | 8 / 7 / 24 | 9 / 10 / 24 |
| Shuffled joint targets, KD | 0 / 6 / 2 | 24 / 0 / 6 | 24 / 0 / 7 | 24 / 0 / 5 | 24 / 0 / 5 |

None of the 17 checkpoints completed a four-view question. The two released models included the reference string somewhere in 20 of their 96 raw supported replies, with zero exact scored answers. The 15 fitted students included it in zero of 720 such replies, even after case and whitespace normalization. The source-group fix corrects training targets. This training comparison yielded no improvement in complete answers. The native CLI made 4,488 distinct generations for 4,896 scored conditions. [Raw replies](raw-generations.zip) · [Per-question results](outcomes.json) · [Evaluation receipts](evaluation.json)

## When another passage supplies the missing link

We then screened 538 additional questions using 2,690 article titles absent from the original panel. Given the reference answer, a rule proposed the answer-bearing article and another sentence that named its title. Requiring the second article to also name a subject from the question returned the published pair on 254 of 538 complete views and another pair on two. In 16 views with the published bridge removed it still proposed a pair. Reading all 16 showed seven genuine alternative explanations, five missing relations, two questions with an answer-attribute problem and two with independent clues. [Frozen audit rules](entity-probe.json) · [All counts](entity-results.json) · [All 16 decisions](entity-review.json)

For example, a question asks about the winner who plays Sean Tully. When the original bridge is removed, another excerpt explicitly names Antony Cotton as the actor. His biography supplies the finalist he defeated. Encoding both complete explanations recovered the seven supported answers in both passage orders. On the same 28 rows, the native exporter produced seven cited answers with the original groups and 14 with both explanations. [Exporter replay](alternative-replay.json)

## Replay

Run these commands from this directory. `PRODUCT` is the #975 checkout at `04c9dfb`. The corpus replay uses DuckDB 1.4.3 and the pinned validation parquet. [Parquet revision](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor)

```text
python -m zipfile -e inputs.zip extracted
python corpus.py PRODUCT extracted replay-corpus.json VALIDATION_PARQUET
python score_teacher.py inputs.zip teacher-output.zip replay-teacher.json
python score.py . replay-models.json
python literal_links.py inputs.zip replay-literal-links.json
python entity_probe.py VALIDATION_PARQUET replay-entity.json
python replay_alternatives.py PRODUCT VALIDATION_PARQUET replay-alternatives.json
```

For a fresh GPU run, place the two released `full_sft_768.pth` and `full_sft_768_moe.pth` files in `WORK/weights`. Use a fork clone containing the three commits pinned in `reproduce.py`. The preparer reads Git objects directly, verifies the input hashes and uses the native trainer and evaluation CLI. [Official weights](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)

```text
python reproduce.py FORK_CLONE WORK --prepare-only
python reproduce.py FORK_CLONE WORK
```

The English question and sentence excerpts are adapted from HotpotQA by Yang, Qi, Zhang and colleagues. The selected excerpts, shortened contexts and reordered views are distributed under CC BY-SA 4.0. The Chinese questions and original excerpts come from the DRCD authors under CC BY-SA 3.0. [HotpotQA and license](https://hotpotqa.github.io/) · [DRCD and license](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf)
