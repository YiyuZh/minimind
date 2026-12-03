# Training on the evidence visible in a short retrieval window

We reviewed all three passages in 58 cropped training rows. For 37 rows the passages could not answer the question, so we changed the target to an empty-source refusal. On 24 new questions all three reviewed CE students refused every time, with and without the supporting passage. Distillation also produced more refusals. None of the 18 students completed a new question across both evidence conditions and both passage orders. [Native results](outcomes.json) · [Raw replies](raw-generations.zip)

## What the students generated

A complete question requires the accepted answer and its correct citation with the supporting passage, and an explicit empty-source refusal with three distractors. Both must hold in the original and reversed passage orders. The 24 fresh questions come from 24 separate DRCD articles. Their articles never appear in the training displays. Five of these articles had appeared as distractors in the older evaluation, with zero identical gold excerpts or questions. Sixteen fresh gold passages ranked first, eight ranked second. No rank-three candidate met the registered exclusions and window checks. [Frozen admissions and reasons](fresh-review.json) · [All 48 fresh inputs](fresh.jsonl)

Each cell below gives the counts at seeds 42, 73 and 107. The protocol required at least two additional complete fresh questions over both controls at two seeds, with guards on the third seed and old positives. Both losses fell short. All 18 models also had zero complete pairs on the original 48 questions. [Per-question outcomes](paired-outcomes.json) · [Pre-registered comparison](protocol.json)

| Loss | Training labels | Complete /24 | Grounded positive /24 | Refused missing /24 | Refused supported /24 |
| --- | --- | --- | --- | --- | --- |
| CE | Original | 0 / 0 / 0 | 0 / 0 / 0 | 24 / 5 / 1 | 24 / 4 / 1 |
| CE | Reviewed | 0 / 0 / 0 | 0 / 0 / 0 | 24 / 24 / 24 | 24 / 24 / 24 |
| CE | Shuffled control | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 24 / 24 | 0 / 24 / 24 |
| CE + KL | Original | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| CE + KL | Reviewed | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 18 / 24 | 2 / 19 / 24 |
| CE + KL | Shuffled control | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 2 |

At seed 107 the original-label KD student correctly answered 1958 and cited passage A in both orders when asked when Brazil first won the championship in Sweden. Replacing that passage yielded 1980 in both orders. The reviewed student answered “资料不足” with no source in all four conditions. The shuffled student gave 1958 in only one of the supported orders. Across the 18 models, the native evaluator made 4,836 new greedy generation calls and reused 576 previously verified case records for the six unchanged controls. [Inputs](fresh.jsonl) · [Native receipts](evaluation.json)

## What changes at the source-list decision?

We supplied the six shared native tokens at the start of the compact JSON response. At the first position that distinguishes an empty citation list from a nonempty one, we compared their logits on the two evidence conditions. All 1,728 fresh replies reached this prefix. The recomputed highest-scoring token matched the native choice in 1,725. The last column chooses the best threshold on the same questions and measures how many could be separated before answering. [Registered diagnostic](https://github.com/YiyuZh/minimind/commit/565da918ff2d5d34ed1f5112c3d225eeaec0f7dd) · [Per-condition logits](branch-logits.zip)

| Loss | Training labels | Positive margin rises in both orders /24 | Zero threshold separates all four /24 | Best common threshold on this panel /24 |
| --- | --- | --- | --- | --- |
| CE | Original | 10 / 6 / 7 | 0 / 0 / 0 | 4 / 1 / 2 |
| CE | Reviewed | 3 / 6 / 3 | 0 / 0 / 0 | 1 / 3 / 2 |
| CE | Shuffled control | 7 / 8 / 8 | 0 / 0 / 0 | 4 / 1 / 3 |
| CE + KL | Original | 6 / 7 / 7 | 0 / 0 / 0 | 1 / 1 / 1 |
| CE + KL | Reviewed | 4 / 4 / 7 | 0 / 0 / 0 | 0 / 0 / 1 |
| CE + KL | Shuffled control | 12 / 5 / 7 | 0 / 0 / 0 | 2 / 0 / 0 |

With reviewed KD, the median nonempty-minus-empty margin on the supported displays moved from +0.316, +0.172 and +0.543 to −0.059, −0.168 and −0.770. On the missing displays it moved from +0.312, +0.164 and +0.578 to −0.051, −0.141 and −0.742. Even choosing a separate best threshold for each reviewed student correctly separated all four displays for only 0, 0 and 1 of the 24 questions. The shift affected both evidence conditions. [Recomputed scores](branch-outcomes.json)

## Which training labels changed?

Each of 192 DRCD questions has two training rows. Both show three BM25 passages. One includes the annotated document. The other replaces it with the next retrieved document. The two rows use the same question and the same 340-token budget. On 58 of the first 192 rows, cropping removed every annotated answer occurrence. Reading all three excerpts yielded 37 questions with insufficient evidence, five with a sufficient alternative formulation, and 16 unresolved cases. We changed only the 37 insufficient targets to `{"sources":[],"answer":"资料不足"}`. The five answerable rows and the 16 uncertain rows kept their original targets. [All 58 decisions](train-review.json) · [Original excerpts and source locations](../retrieval_context_budget/prepared.zip)

For example, one question asks which vice-presidential candidate Chiang supported. The excerpt lists Sun Ke, Li Zongren and Mo Dehui. It gives no preference. A different excerpt identifies Ireland as the second-largest European island using its shorter name. The two rows received different decisions even though both lost the original annotated occurrence.

The original labels yield 192 answers and 192 refusals. Both the reviewed policy and the shuffled control yield 155 answers and 229 refusals. The control chooses 37 rows by a fixed hash, preserving the original citation rank and teacher-forced target length within each stratum. Sixteen rows overlap with the reviewed set. At seeds 42, 73 and 107 the two policies expose exactly 17,690, 17,798 and 17,816 supervised tokens. At a fixed seed the initial student, teacher, batches, passage order and empty-thinking variants match. [Registered comparison](https://github.com/YiyuZh/minimind/commit/0fb901a35481960e046c8e05c298552250ab792f) · [Assignments by row](policy.json)

Both objectives start from the released 64M dense SFT model. One uses cross-entropy (CE). The other uses 50% CE and 50% KL from the released 198M MoE teacher at temperature 1.5. Each fit uses 192 AdamW updates, batch size four, two epochs and a peak learning rate of 0.00012. The 12 intervention runs and two original-label replays took 396.11 seconds of recorded fit time. Both seed-73 replays exactly reproduced the original step traces and saved model hashes. Peak process memory was 2.91 GiB and peak reserved GPU memory was 2.42 GiB. [Native trainer](train.py) · [Training receipts](training.json) · [Step traces](training-traces.zip)

## What the exporter writes

The shipped SFT exporter selects a complete citation for the answer in the displayed passages. It retains rank labels when the display order is reversed. A missing annotated span can mean a different excerpt still answers the question. On the 384 span-annotated training rows, the default skips 250 rows and emits 268 cited conversations from 134 supported rows in both orders. With `--missing abstain` the same input emits 500 additional refusals. Ten of those conversations come from the five independently answerable questions and 32 from the 16 unresolved questions. [Scored exports](export-replay.json)

With `--max-seq-len 340`, the optional length check caught a full training turn needing 809 tokens. It kept the existing output file. All six fitted training files were reproduced byte for byte after enabling the check on the pre-windowed inputs. The Windows and Ubuntu suites each passed 39 retrieval tests. The seven-PR Ubuntu suite passed all 97 tests. [Exporter in #975](https://github.com/jingyaogong/minimind/pull/975) · [Dataset and token counts](export-validation.json) · [CI run](https://github.com/YiyuZh/minimind/actions/runs/47081076182)

## Reproduce the comparison

From this directory in the evidence checkout, run the commands below with Python 3.12. `PRODUCT` is the [MiniMind checkout with the SFT exporter](https://github.com/YiyuZh/minimind/commit/a6a37dc6cf4dd45ea2a672c2f82397d10e77c2f2). The first two commands use the saved generations and conditional logits. The third also reconstructs the six training files and compares their hashes to those recorded by the trainer.

```sh
python score.py
python score_branch.py
python replay_export.py PRODUCT export-replay.json
```

For a CUDA rerun, restore the [previous study](../retrieval_context_budget/README.md) under `ROOT/results/retrieval-context-budget` with its six query-window CE and KD checkpoints and both receipts. Unpack its `prepared.zip` into `inputs/` and `raw-generations.zip` into `raw/` under that study. Put the released checkpoints in `ROOT/weights` and the pinned trainer and evaluator archives in `ROOT/sources` as described in the [training setup](../retrieval_answer_sources/README.md). Use `ROOT/results/retrieval-supervision` as `STUDY`. Extract [the exporter used at fit time](training-exporter.zip) into `FIT_PRODUCT`. The evaluator commit and training recipe are pinned in [protocol.json](protocol.json).

Run this Python block from the current directory to build the input file. Set `study` to the same directory used by the three commands below.

```python
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

study = Path("ROOT/results/retrieval-supervision")
study.mkdir(parents=True, exist_ok=True)
with ZipFile("../retrieval_context_budget/prepared.zip") as archive:
    prior_rows = archive.read("combined.jsonl").splitlines(keepends=True)
old = b"".join(line for line in prior_rows if json.loads(line)["id"].startswith("query/"))
combined = old + Path("fresh.jsonl").read_bytes()
assert hashlib.sha256(combined).hexdigest() == json.loads(Path("evaluation.json").read_bytes())["signature"]["combined"]
(study / "combined.jsonl").write_bytes(combined)
```

```sh
python train.py ROOT STUDY FIT_PRODUCT
python evaluate.py ROOT STUDY
python branch.py ROOT STUDY
```

The CUDA run used PyTorch 2.6.0+cu124, Transformers 4.57.6 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. DRCD excerpts are from the DRCD authors under CC BY-SA 3.0. [Original dataset](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf)
