# How MiniMind cites a retrieved record

A 64M student answered 48 of 48 single-record questions correctly before and after relabeling A–E as U–Y. Under U–Y it still emitted A–E on every answer. In one case it read a locker number of 4 next to X and returned the value 4 with D as its source. We tested two changes on six new venue names and then ran a real Chinese passage-retrieval baseline. [Original outputs](../retrieval_sufficiency/retrieval-reports.zip) · [Frozen protocol](plan.json)

## Train with more source labels or translate them at inference

Six students used the same original 64M initialization and 360 updates. Three used cross-entropy (CE). Three used CE and distillation (KD) from the same trained 198M MoE teacher. The source labels in these six runs rotated among A–E, F–J, K–O and P–T. We matched each student to the earlier A–E-only run at the same seed. Every step retained its batch order, supervised positions, number of targets and learning rate. Both native chat layouts matched at 5,760 rows. Every changed token was a declared reference substitution. A seventh run replayed the original KD student at seed 73 and reproduced all 360 trace entries and all 91 weight tensors. [Training traces](training-traces.zip) · [Weights and training receipts](training.json)

For inference, a local label identifies a passage by its original rank among the displayed candidates. The same label stays with the passage under reversal and withdrawal. The evaluator maps model-emitted labels back to the visible external IDs. The four external naming schemes produced identical prompt hashes in local mode. The three seeds in each table cell are 42, 73 and 107. A complete pair requires the correct value and exact source when the evidence suffices, and an explicit refusal with an empty source list when it does not.

| Student and displayed references | Correct value / 48 | Correct value and source / 48 | Empty refusal on missing / 48 | Complete pair / 48 |
| --- | --- | --- | --- | --- |
| Original CE, U–Y | 32 / 4 / 48 | 0 / 0 / 0 | 32 / 43 / 32 | 0 / 0 / 0 |
| Wider CE, U–Y | 28 / 0 / 48 | 0 / 0 / 0 | 44 / 48 / 25 | 0 / 0 / 0 |
| Original KD, U–Y | 12 / 48 / 32 | 0 / 0 / 0 | 36 / 32 / 32 | 0 / 0 / 0 |
| Wider KD, U–Y | 9 / 0 / 48 | 0 / 0 / 0 | 42 / 48 / 0 | 0 / 0 / 0 |
| Original KD, opaque keys | 18 / 21 / 35 | 0 / 0 / 0 | 15 / 32 / 26 | 0 / 0 / 0 |
| Original KD, local labels | 14 / 48 / 32 | 14 / 48 / 32 | 35 / 32 / 31 | 14 / 32 / 15 |
| Wider KD, opaque keys | 0 / 0 / 43 | 0 / 0 / 0 | 48 / 48 / 0 | 0 / 0 / 0 |
| Wider KD, local labels | 10 / 0 / 48 | 10 / 0 / 48 | 41 / 48 / 0 | 3 / 0 / 0 |

For each comparison the registered rule required a gain of at least eight complete pairs in two seeds, a nonnegative gain in every seed and at most four fewer empty refusals in any seed. Widening training labels missed that rule for both CE and KD. Translating the references at inference passed it on the original KD students. On F–J, which the wider training used, CE students completed 28 / 0 / 26 pairs and KD students completed 5 / 0 / 0. [All seeds and endpoints](outcomes.json)

With the first JSON source string already opened on the raw U–Y prompts, the original seed-73 KD student put 97.87% of the next-token probability on A–E on average. The mean probability on the actual displayed source was 0.0027%. These are probabilities conditional on that prefix. The table above uses free generation. [Per-letter log probabilities and raw completions](model-reports.zip)

## Does the model select a document?

One visible document always receives local label A. Selection needs competing documents. For the same original KD students, the first two counts below compare the model's citations to assigning its generated value to the first displayed passage. Each of 48 cases has one supporting record among distractors and two orders. The last column requires the correct value and both supporting IDs in both orders for 24 additional cases.

| Seed | Exact value and source / 96 orders | First shown with the same value / 96 | One support, both orders | Two supports, both orders |
| --- | --- | --- | --- | --- |
| 42 | 11/96 | 10/96 | 4/48 | 12/24 |
| 73 | 11/96 | 15/96 | 5/48 | 12/24 |
| 107 | 18/96 | 17/96 | 9/48 | 12/24 |

Twelve of the two-support cases show exactly the two necessary records. The original KD students got both orders correct on 12 / 11 / 12 of those 12. With a third, irrelevant record present, they got 0 / 1 / 0 of 12. [Results by number of required and displayed records](outcomes.json)

All 48 panels together contain 24,192 condition records. Identical prompts can share a completion. All 4,608 primary prompt/model/panel combinations used individual greedy decoding. Of 4,800 comparisons with equal-length batching, 15 differed, including 15 primary comparisons. Three independent native CLI exports reproduced 720/720 condition outputs. [Native CLI exports](native-replays.zip) · [Evaluation receipts](evaluation.json)

## Real Chinese paragraph retrieval

We indexed all 1,000 development paragraphs from Delta Reading Comprehension Dataset (DRCD) and searched with each of its 3,524 questions. The BM25 index uses paragraph text, Chinese character bigrams and alphanumeric words. It receives the question alone. The annotated paragraph appeared first for 3,310 questions and in the top three for 3,452. In 12 of the remaining 72, another returned passage contained an accepted answer string. Reviewing the 12 cases found 8 alternative supporting paragraphs for 7 questions. In the other 5, none of the three paragraphs established the requested relation. In the eye question, the retrieved paragraph used the correct shape word for a galaxy. In a river question only one of the two accepted answer strings was supported by the returned boundary agreement. The returned biography for question `2496-9-1` gives the year of Tito's death in its opening dates. The following scores use DRCD's original annotated source. [Delta Research Center dataset, CC BY-SA 3.0](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf) · [Rank counts and sample IDs](corpus-results.json) · [All 12 relevance judgments by answer and passage](corpus-relevance.json)

Four question IDs per stratum were selected deterministically by hash. The strata were rank one, rank two or three, missing annotated paragraph with an answer-string match, and missing annotated paragraph without one. The model saw the three actual BM25 results. The table reports ranked greedy responses using a 48-token generation budget on this 16-question sample.

| Checkpoint and references | Valid JSON | Length limit | Exact value with annotated passage | Exact value and annotated source | Empty refusal when annotated passage absent |
| --- | --- | --- | --- | --- | --- |
| Released 64M, DRCD IDs | 0/16 | 11/16 | 0/8 | 0/8 | 0/8 |
| Released 64M, local labels | 0/16 | 9/16 | 0/8 | 0/8 | 0/8 |
| KD seed 73, local labels | 6/16 | 0/16 | 0/8 | 0/8 | 1/8 |

The released model produced zero valid JSON replies in either reference mode. The student produced six valid replies with local labels. Of the eight questions missing their annotated paragraph, two have a confirmed alternative in the top three. The student grounded zero of the ten ranked questions with confirmed evidence. Across the three runs, none of the 48 ranked raw outputs contained an accepted answer string. [Checkpoint and CLI receipts](corpus-receipts.json) · [Scores with reviewed alternative sources](corpus-reviewed-scores.json) · [Compact generated replies](corpus-generations.json) · [All three document orders and four strata](corpus-native-scores.json)

## Reproduce

From the root of this branch run `python -B verification/retrieval_labels/recount.py` with Python 3.11 or newer. The command regenerates the fixtures, checks every trace, re-parses generated strings and recomputes the paired results. To rebuild the separate corpus index and verify its three native CLI runs, download `DRCD_dev.json` at the revision linked above and run `python -B verification/retrieval_labels/corpus_answers.py DRCD_dev.json`. To export the same 16 cases for a different checkpoint, run `python -B verification/retrieval_labels/corpus_retrieval.py DRCD_dev.json --fixture drcd-sample.jsonl`.

With the evaluator from [retrieval PR #975](https://github.com/jingyaogong/minimind/pull/975), use a local native checkpoint and its matching tokenizer to run the evaluation.

```sh
python eval_llm.py --weight full_sft --retrieval_eval drcd-sample.jsonl report.json --retrieval_prompt chat --retrieval_k 3 --max_new_tokens 48 --retrieval_citations local
```

To repeat training, follow the [matched control and teacher setup](../retrieval_sufficiency/README.md). Set ROOT to its experiment root, BASE to its completed study output, HELPERS to the sibling `retrieval_source` directory, NEW to a fresh output directory and HERE to this directory. Use the trainer at `7b6a6be0`, reference prompt at `6a399fe9` and evaluator at `8067583d`. The original controls and teacher in BASE are reused by digest.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B "$HERE/label_plan.py" "$NEW/inputs" "$BASE/inputs/plan.json"
python -B "$HERE/label_train.py" "$ROOT" "$TRAINER" "$REFERENCE" "$BASE" "$HELPERS" "$NEW"
python -B "$HERE/label_eval.py" "$ROOT" "$EVALUATOR" "$BASE" "$HELPERS" "$NEW" 8067583d60f1e1a8fb82a2a1b4755e30f2238eb8
```

The native and offline Transformers paths both exercised source IDs and local labels in the [82-test integration run](https://github.com/YiyuZh/minimind/actions/runs/47037379271). [Distillation PR #976](https://github.com/jingyaogong/minimind/pull/976)
