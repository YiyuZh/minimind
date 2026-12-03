# Which evidence survived a 340-token retrieval window?

A DRCD question asks which organization performed a flyover. The full passage attributes the flight to the US Air Force and the music to the US Air Force Band. The short query-selected excerpt cuts the flight subject down to its final character. The complete phrase “US Air Force” survives inside the band name. A document ID and an answer-string search both accept a supplied reply citing this excerpt. Its original evidence interval falls outside the excerpt. [DRCD data and license](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf) · [Per-question replay](reference-replay.json)

The MiniMind converter accepts the parent source, a zero-based Unicode character offset and the text of each retrieved chunk and evidence quote. Two overlapping chunks can independently support the same answer. A cropped neighboring chunk keeps its own ID. For evidence about a relationship, annotate the clause that establishes it. The final converter accepts mixed answerable and unanswerable rows. It reproduced all four frozen exports byte for byte. Windows and Linux passed 34 retrieval tests each, and the seven upstream contributions together passed 92 Linux tests. Both native and Transformers CLI loaders consumed a converted corpus. [Upstream retrieval PR](https://github.com/jingyaogong/minimind/pull/975) · [Converter](https://github.com/YiyuZh/minimind/commit/7ac2b46e07b9e276120cf61046a872af9dd9474f) · [Linux evidence](https://github.com/YiyuZh/minimind/actions/runs/47062286927)

## Coverage across all 3,524 DRCD development questions

Of the 3,524 questions from 383 articles, 3,452 retrieved the annotated paragraph among the first three results. Starting from the full ranked paragraphs, leading windows preserved at least one annotated answer occurrence in 645 questions, and query-selected windows in 2,044. Of the matched questions, 1,645 gained the annotation and 246 lost it, 399 kept it in both and 1,234 in neither. Looking only for an accepted answer string in the named chunk gave higher counts of 855 and 2,131. These are measurements of the text shown to the model. This full-corpus comparison uses all questions and starts with full paragraphs. [Corpus counts](corpus-window-results.json) · [Every original offset](corpus-window-cases.jsonl.gz)

## What remained in the 48-question experiment

We reused the preceding study's 192 training and 48 held questions from distinct DRCD articles. Each question has a positive view containing its annotated paragraph and an alternate view containing three other passages. This historical training panel was selected using 160-character excerpts and fixed quotas for three source ranks. Both window methods reserve 48 tokens for the reply, divide the rest among the three passages, and preserve the question and citation labels. The leading window keeps the start of each passage. The query window uses terms shared with the question to choose a contiguous excerpt. Selection never receives the answer or the source annotation. [Frozen experiment](https://github.com/YiyuZh/minimind/commit/950bda23814c26086d6324192f344858836104f0) · [Original question selection](https://github.com/YiyuZh/minimind/tree/8106771c3911b6ea806012de8513220640a4b486/verification/retrieval_answer_sources) · [Inputs, text and coordinates](prepared.zip)

| Coverage requirement | Leading train /192 | Query train /192 | Leading held /48 | Query held /48 |
| --- | ---: | ---: | ---: | ---: |
| Original document ID present | 192 | 192 | 48 | 48 |
| Primary answer string in the named chunk | 63 | 138 | 17 | 34 |
| Primary answer at its DRCD offset | 56 | 134 | 16 | 31 |

On held data, both methods retained the annotated occurrence in 10 questions, the query window alone in 21 and the leading window alone in 6. Both missed the occurrence in the other 11. On the 39 questions retained by the previous manual review, the original answer location survived in 13 leading and 26 query windows. We identified one contiguous supporting clause per question before inspecting new student generations. Nine leading windows and 20 query windows retained the full selected clause. These counts measure the coverage of those annotations. [39 annotated clauses](https://github.com/YiyuZh/minimind/commit/ce58be34ff6fe636aab7dd32644dd0680a558426) · [Original review](https://github.com/YiyuZh/minimind/blob/8106771c3911b6ea806012de8513220640a4b486/verification/retrieval_answer_sources/held-review.json)

## Native generation after matched training

The 64M student started at the released dense SFT checkpoint. CE was compared with a 50/50 CE and KL mixture from the released 198M MoE teacher, temperature 1.5. Each of 12 fits used two epochs, batch size four and 192 optimizer steps, for 2,304 total updates. The same questions, hard targets, order, learning rate and teacher were used across the two windows at each seed. The active assistant token sequences and the order of the training batches matched across methods at each seed. The training targets remained the original document-level targets even when the crop removed their evidence. Peak sampled process RSS was 2.90 GiB and peak reserved GPU memory was 2.42 GiB. [Training receipts](training.json) · [Step traces](training-traces.zip) · [Native distillation implementation](https://github.com/jingyaogong/minimind/pull/976)

All 17 checkpoints ran the original greedy MiniMind CLI on both selections with stable A/B/C labels. Each window has 96 held rows. Ranked, reversed and support-removed inputs gave 9,792 recorded conditions and 7,327 actual generation calls after per-case reuse. A complete pair requires a correct value and its cited evidence in both orders, and an empty-source refusal in both orders of the alternate view. Each measurement column shows **leading / query at evaluation time**. The checkpoint name indicates which context the student saw during training. The 48-pair denominator includes positives whose annotated evidence was lost.

| Checkpoint | Supported and cited /48 | Empty refusal on alternates /48 | Complete /48 | Complete /39 reviewed | Positive correct under document-only citations /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| released-dense | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| released-moe | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| previous-ce-73 | 0 / 0 | 27 / 23 | 0 / 0 | 0 / 0 | 0 / 0 |
| previous-kd_official-73 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| previous-kd_adapted-73 | 0 / 0 | 48 / 48 | 0 / 0 | 0 / 0 | 0 / 0 |
| leading-ce-42 | 0 / 0 | 48 / 48 | 0 / 0 | 0 / 0 | 0 / 0 |
| leading-kd_official-42 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| leading-ce-73 | 0 / 0 | 41 / 42 | 0 / 0 | 0 / 0 | 0 / 0 |
| leading-kd_official-73 | 0 / 0 | 0 / 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| leading-ce-107 | 0 / 0 | 22 / 20 | 0 / 0 | 0 / 0 | 0 / 0 |
| leading-kd_official-107 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| query-ce-42 | 0 / 0 | 48 / 48 | 0 / 0 | 0 / 0 | 0 / 0 |
| query-kd_official-42 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| query-ce-73 | 0 / 0 | 23 / 18 | 0 / 0 | 0 / 0 | 0 / 0 |
| query-kd_official-73 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| query-ce-107 | 1 / 0 | 1 / 2 | 0 / 0 | 0 / 0 | 1 / 0 |
| query-kd_official-107 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Switching both training and evaluation to query-selected windows changed complete-pair counts by 0, 0, 0 for CE and 0, 0, 0 for KD across seeds 42, 73 and 107. CE missed the registered threshold and KD missed it. The threshold required four additional pairs at two seeds, no reduction in complete pairs, and no loss of more than four empty refusals at any seed. [Independent recount](outcomes.json) · [Individual generations](raw-generations.zip) · [Per-question comparisons](per-question.json)

All 17 checkpoints finished with zero complete pairs out of 48 on both evaluation windows. The query-trained KD student at seed 73 did answer and cite one supported question correctly in both orders. Its ranked excerpt says that the Taiwan Cultural Foundation was founded in 1995. After that excerpt was replaced, the same model returned “199年” in the ranked view and “1993年” in the reversed view. The latter cited a passage that gives 1993 as the founding year of Anita Mui's charity. For CE, the number of alternate views with the correct empty-source refusal in both orders changed from 48, 41 and 22 with leading windows to 48, 18 and 2 with query windows. [Question 6171-50-3 and alternate passages](prepared.zip) · [Native outputs](raw-generations.zip)

The table below partitions the active targets actually seen by seed 42. Tokens touching the serialized answer value or source list are assigned to those fields. The remaining targets cover JSON fields, optional thinking markers and turn endings. Answer tokens from positives whose primary occurrence was cropped still contributed to the training objective.

| Window | Positive answer tokens with evidence | Positive answer tokens with cropped evidence | Refusal answer tokens | Source-list tokens | Other tokens | All supervised tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| leading | 764 | 1848 | 768 | 2688 | 12342 | 18410 |
| query | 1636 | 976 | 768 | 2688 | 12342 | 18410 |

The same accounting was repeated for seeds 73 and 107. [All seeds](supervision-mix.json)

Four query-selected positive training excerpts still contained the primary answer at an unannotated location. In DRCD question `4779-12-3`, the remaining text lists Sun Ke alongside two other vice-presidential candidates and does not establish whom Chiang supported. In question `1049-23-3`, the remaining text identifies Han Tuozhou in a second description of the failed expedition and its political aftermath. A training relabeling study can adjudicate alternate evidence before changing cropped positives to refusal targets. [Actual training views and source locations](prepared.zip)

## Does the student track the source under renaming?

For each positive input we rotated the three source labels and tested both passage orders. The shared nonempty JSON prefix was supplied, then the three candidate label logits were compared. The first two columns require the correct label to be the unique highest-scoring choice. A constant label cannot be correct in all three renamings. Separately we supplied each source label before the primary answer and measured the mean negative log likelihood of its identical target tokens. A positive NLL difference means the correct label made that answer more probable than the average wrong label. These are conditional forward scores. The preceding table contains the independently generated answers. [Registered secondary comparison](https://github.com/YiyuZh/minimind/commit/99ef1ca3dfd6a89f0e2afa34d9ceab81c1a399aa) · [Recorded logits and likelihoods](source-probe.zip)

Results again show leading / query. Denominators are 16 and 31 questions with the primary occurrence visible. The label-invariance count requires the same unique label to win across all six conditions.

| Checkpoint | Correct in both original orders | Correct in all six views | Same label in all six | Wrong minus correct answer NLL |
| --- | ---: | ---: | ---: | ---: |
| released-dense | 0 / 0 | 0 / 0 | 0 / 0 | 0.0176 / 0.0107 |
| released-moe | 2 / 0 | 0 / 0 | 1 / 1 | 0.0625 / 0.0541 |
| previous-ce-73 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0009 / 0.0008 |
| previous-kd_official-73 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0011 / -0.0000 |
| previous-kd_adapted-73 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0008 / 0.0008 |
| leading-ce-42 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0000 / 0.0002 |
| leading-kd_official-42 | 5 / 14 | 0 / 0 | 9 / 21 | -0.0000 / -0.0001 |
| leading-ce-73 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0001 / 0.0000 |
| leading-kd_official-73 | 2 / 3 | 0 / 0 | 1 / 1 | 0.0005 / 0.0005 |
| leading-ce-107 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0003 / 0.0001 |
| leading-kd_official-107 | 3 / 11 | 0 / 0 | 10 / 20 | 0.0002 / 0.0000 |
| query-ce-42 | 7 / 18 | 0 / 0 | 16 / 31 | 0.0012 / 0.0005 |
| query-kd_official-42 | 7 / 17 | 0 / 0 | 16 / 29 | 0.0012 / 0.0008 |
| query-ce-73 | 4 / 15 | 0 / 0 | 13 / 29 | -0.0003 / 0.0001 |
| query-kd_official-73 | 7 / 17 | 0 / 0 | 13 / 25 | 0.0078 / 0.0019 |
| query-ce-107 | 5 / 8 | 0 / 0 | 10 / 21 | 0.0004 / 0.0002 |
| query-kd_official-107 | 6 / 11 | 0 / 0 | 8 / 15 | 0.0010 / 0.0003 |

At the original labels the query-trained KD student at seed 73 preferred the correct source in both orders for 17 of the 31 query-window questions with the primary answer visible. It did so under all three renamings in zero questions. In 25 questions, A won in every order and renaming. For the query-trained CE student at seed 42, A won in all six views for all 31 questions. No tested checkpoint tracked the correct source through all six views for any question with the primary span visible in either window. The official MoE's mean correct-label answer advantage was 0.05413 nats per answer token on these 31 questions, and the seed-73 query-trained KD student's advantage was 0.00187. [Recount from the recorded scores](probe-outcomes.json)

## Reproduction

Run the following commands in `verification/retrieval_context_budget` within the evidence checkout. Unpack `prepared.zip` directly into `/work/prepared`. Read `protocol.json` for frozen inputs, optimizer and decision rules. Recalculate the supplied-reply replay and both sets of model scores with Python 3.12.

```sh
python reference_replay.py /path/to/minimind/scripts /work/prepared relation-quotes.json /work/replay.json
python score_windows.py
python score_probe.py
python verify_corpus.py /data/DRCD_dev.json .
```

To rebuild the inputs from DRCD, run `coordinates.py ORIGINAL_INPUTS DRCD_training.json DRCD_dev.json coordinates.json`. ORIGINAL_INPUTS comes from the [earlier selection script](https://github.com/YiyuZh/minimind/blob/8106771c3911b6ea806012de8513220640a4b486/verification/retrieval_answer_sources/real_plan.py). Put the original trainer and evaluator Git archives and released weights under ROOT as described in the [previous GPU reproduction](https://github.com/YiyuZh/minimind/blob/8106771c3911b6ea806012de8513220640a4b486/verification/retrieval_answer_sources/README.md). Use the [original offset converter](https://github.com/YiyuZh/minimind/commit/72db5a9ca9ccd882aebe8c54ecac4cc2fefb984b) for the frozen tool digest. The latest converter emits the same evaluation files for this corpus.

```sh
python build_windows.py ROOT STUDY ORIGINAL_INPUTS coordinates.json /path/to/minimind/scripts/prepare_retrieval_spans.py
python run_windows.py ROOT STUDY train
python run_windows.py ROOT STUDY eval
python corpus_windows.py ROOT STUDY /data/DRCD_dev.json
python supervision_mix.py ROOT STUDY
python probe_sources.py ROOT STUDY
```

The three 904-token student controls load their original fitted weights from ROOT/results/retrieval-answer-sources/weights. For an input-only reproduction, extract prepared.zip directly into STUDY/inputs and use the recorded generations for the scoring commands. The registered evaluator and trainer are pinned in [protocol.json](protocol.json). The CUDA runtime used PyTorch 2.6.0+cu124 and Transformers 4.57.6 with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. DRCD text and excerpts are attributed to the DRCD authors under CC BY-SA 3.0. [Data provenance](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf)
