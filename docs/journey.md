# How I got there

The path from an empty repository to 0.426, in the order it happened (October 2026). All numbers are
measured; local numbers come from a fixed holdout of 500 clips, and hidden-test numbers came out
about 1.4 to 1.5 times higher.

## The task

About 2,000 queries, about 600 unseen clips, macro R-Precision. The system is a Docker image that runs
on one A100 80 GB, without network, in at most 6 hours, with Apache-2.0 compatible components. Five
submissions in total.

## Submissions

| | What was in it | All | Easy | Medium | Hard |
|---|---|---|---|---|---|
| S1 | Qwen3-VL-Embedding-2B, zero-shot | 0.170 | 0.263 | 0.194 | 0.057 |
| S2 | verifier ensemble R1 + V2, query groups | 0.415 | 0.556 | 0.418 | 0.281 |
| S3 | R1 + V2 + D4v2 + ego head | exceeded the 6 h limit | | | |
| **S4** | F2 + R1 + F4 + ego head, time budgets | **0.426** | **0.557** | **0.436** | **0.293** |
| S5 | S4 with the ego head running first | did not beat S4 | | | |

## 1. Data and yardsticks

- CASCADE: 2,066 annotated clips, 7,454 training queries in 711 paraphrase families (a family shares
  one match set), 3,108 validation queries in 298 families.
- Three frozen folds of 500 clips. Everything was judged on fold 0, with the official metric over
  queries that have at least 3 matching clips.
- **The most important finding:** the reviewed match sets go beyond the annotations. Many matching
  clips do not contain the queried entity in their annotation file. A perfect parser over perfect
  annotations reaches only about 0.83, so predicting annotations and running logic on them has a low
  ceiling. A model should learn the reviewed matches from video directly.

## 2. Baselines

| Local, fold 0 | R-Precision |
|---|---|
| Random ranking | 0.023 |
| Dense 2B embedding, zero-shot | 0.122 |
| Symbolic engine on ground-truth annotations (ceiling) | 0.83 |

On 100 clips, the zero-shot 4B model asked "does this clip satisfy the query?" already beat the
embedding (0.161 against 0.119), and fusion gave the embedding a weight of zero. Generating an event
timeline per clip with the same model degenerated into repeated lines. That decided the direction:
verifier first.

## 3. The verifier

| Step | What changed | Local All |
|---|---|---|
| Run 1 | LoRA r=16, 12 questions per sample, 500 steps | 0.214 |
| R1 | continued for 600 steps at half the learning rate | 0.240 |
| V2, step 500 | 48 questions per sample (block-diagonal), contrast negatives | 0.258 |
| V2, step 1000 | second epoch | 0.245 |
| R1 + V2 | mean of z-scored logits | 0.271 |
| D4v2 alone | V2 recipe at 4 fps, 448x256 | 0.257 |
| R1 + V2 + D4v2 | | 0.281 |

- Block-diagonal batching made it practical: one video prefix, many question suffixes, each seeing
  exactly what it would see on its own. In training that is 48 labels per encoded clip, in inference
  about 1,000 queries per clip.
- The second epoch raised pointwise AUC (0.901 to 0.918) and lowered retrieval (0.258 to 0.245).
  Held-out AUC stopped being a useful signal.
- Grouping queries by parsed meaning instead of by the true families cost only 0.004.

## 4. The ego-motion head

Error analysis of the S2 ensemble: 76 % of the false top hits violate exactly one condition of the
query, and only 7 % fail on temporal or causal logic. The most frequent misses are the ego vehicle's
own manoeuvres. With perfect ego manoeuvres the score would rise from 0.271 to 0.354.

So a small separate model: DIS optical flow at 10 fps, flow statistics, lane-marking and lane-tracking
features, one gradient-boosted classifier per manoeuvre, all on the CPU.

| Manoeuvre | Held-out AUC |
|---|---|
| turns | 0.98 |
| reversing | 0.99 |
| stopping | 0.93 |
| lane change left / right | 0.81 / 0.88 |
| nudge | 0.71 |
| deceleration | 0.69 |

Fused only for turns, lane changes and nudges, it added 0.015 on top of the three-member ensemble
(0.281 to 0.296). Adding the weak families lowered the score.

## 5. Making it fit the container

- Docker `ENV` is not part of a delta layer. The first reconstructed container could not import its
  own package and still wrote a valid, empty predictions file. The environment moved to
  `submission.yaml`, and the smoke test started failing on empty rankings.
- The predictions file is written at start and rewritten after every stage, so a crash keeps the last
  valid ranking.
- S3 took longer than 6 hours on the evaluator. Since then all time limits count from container start:
  no new ensemble member after 3.25 h, the verifier stops at 4.25 h, a watchdog exits at 5 h.
- A 4-bit/8-bit base model shrank the artifact from 10.8 to 6.8 GB but cost the whole ensemble gain (0.271 to 0.250), so
  it was dropped.

## 6. The final two submissions

S4 retrained the V2 recipe on all 2,066 clips and both public query sets (F2, and F4 at 4 fps). That
leaves no local holdout for those two members, so S4 was checked only for running cleanly. It scored
0.426, while the projection had been 0.47 to 0.49.

The first guess was that the ego head had been dropped on a slow evaluator, so S5 ran it first on all CPUs
and accepted partial results. It did not beat S4, so that guess was probably wrong. A more likely
reading is that part of the local gain from D4v2 and the ego head came from tuning on the same
holdout.

## What did not work

| Idea | Result |
|---|---|
| Event timelines generated by the video model | degenerate output |
| Fusing the dense embedding | weight tuned to zero |
| Negatives mined from the verifier's own false positives | 0.247 against 0.254; the top "false" hits are often true matches missing from the labels |
| A second epoch over the same data | -0.013 |
| Quantised base model | ensemble gain gone |
| Deceleration, yield, stop, follow in the ego fusion | lower score |

## Running it on one 16 GB card

- LoRA rank 16 on the language model, vision tower frozen, gradient checkpointing, output head only at
  label positions. A 48-question step peaks at 12 GiB and takes about 53 s; 500 steps train overnight.
- A long run stalled once without crashing. The training scripts restart it and resume exactly if the
  log stops moving for 15 minutes.
