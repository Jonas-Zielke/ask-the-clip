# Ask the Clip

My entry for NVIDIA's
[AV Causal Scenario Retrieval Challenge](https://huggingface.co/spaces/nvidia/AV-Causal-Scenario-Retrieval-Challenge):
rank 20-second dashcam clips for natural-language queries about temporal and causal driving events.
Built by one person on one consumer GPU (RTX 4070 Ti SUPER, 16 GB), without cloud compute.

| Hidden test (macro R-Precision) | All | Easy | Medium | Hard | MAP |
|---|---|---|---|---|---|
| Best entry, 3rd place | **0.426** | 0.557 | 0.436 | 0.293 | 0.453 |

- [How I got there](docs/journey.md): every step, every measured number, and what did not work
- [Technical report](docs/technical-report/av_crc_technical_report.pdf)
- [How the devkit query engine behaves](docs/devkit-query-semantics.md)

## How it works

Instead of describing a clip and matching the description, a video-language model is asked whether
the clip satisfies the query.

```mermaid
flowchart LR
    Q[queries] --> P[rule parser:<br>group paraphrases]
    V[clips] --> L[Qwen3-VL-4B<br>yes/no verifier, 3 LoRA adapters]
    V --> E[ego-motion head<br>optical flow + GBDT]
    P --> L
    P --> E
    L --> F[fusion per query]
    E --> F
    F --> R[top 100 clips]
```

- **Verifier.** The score is the log-odds of `yes` against `no`. Each clip is encoded once and about
  1,000 queries are answered from that prefix under a block-diagonal attention mask.
- **Training data.** Human-reviewed match sets, plus hard negatives and minimally edited contrast
  negatives.
- **Parser.** Queries with the same meaning form one group, which cuts about 3,100 queries to 1,100
  texts.
- **Ego-motion head.** Dense optical flow and gradient boosting on the CPU, for the manoeuvres the
  verifier gets wrong most often.

## Layout

| Path | Content |
|---|---|
| `src/avcsr/data` | corpus, queries, holdout folds, video fetch and decoding |
| `src/avcsr/parser` | query text to intermediate representation |
| `src/avcsr/engine` | evaluator for that representation on annotations |
| `src/avcsr/synth` | contrast negatives and mined negatives |
| `src/avcsr/perception` | verifier, LoRA training, embedding baseline, ego-motion head |
| `src/avcsr/rank` | query groups, fusion, predictions |
| `src/avcsr/eval` | local gate and proxy metrics |
| `src/avcsr/runtime` | what runs inside the submission container |
| `submission` | Docker context for the challenge's prep kit |
| `scripts` | data preparation, training, experiments, container build |

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). Training and inference need Linux or WSL2 with an
NVIDIA GPU; the scripts are Bash.

```bash
git clone --recursive https://github.com/Jonas-Zielke/ask-the-clip.git
cd ask-the-clip
uv sync --extra train --extra ego --extra dev
source .venv/bin/activate
pytest
```

Tests that need the dataset are skipped until it is downloaded.

## Data

No dataset content, trained adapter or model weight is part of this repository. Both datasets are
under NVIDIA's license; CASCADE is gated, so request access first.

```bash
hf download nvidia/cascade --repo-type dataset --local-dir data/cascade
hf download nvidia/PhysicalAI-Autonomous-Vehicles clip_index.parquet --repo-type dataset --local-dir data/paiav
avcsr fetch-videos
```

`fetch-videos` streams only the 2,066 annotated front-camera clips (about 27 GB).

## Reproduce

Run in this order. GPU times are for the 4070 Ti SUPER.

| Step | Script | Time |
|---|---|---|
| Folds and training rows | `scripts/data/prepare.sh` | CPU |
| First adapter (R1) | `scripts/train/r1.sh` | about 12 h |
| 48 questions per clip (V2) | `scripts/train/v2.sh` | about 8 h |
| Same at 4 fps (D4v2) | `scripts/train/d4v2.sh` | about 9 h |
| Retrain on all clips (F2, F4) | `scripts/train/final.sh` | about 16 h |
| Ego-motion head | `scripts/egoflow/train.sh` | CPU |

Score any result on the local holdout:

```bash
python -m avcsr.eval.gate --verifier outputs/verify/r1b.canon_r2.pooled.jsonl --clips-from-verifier
```

`scripts/experiments` holds the runs that did not make it into the final entry.

## Container

Needs Docker with GPU support. This stages the models of the scored build (F2, R1, F4 and the ego
head) and builds the delta layers:

```bash
bash scripts/container/download_models.sh
bash scripts/container/stage.sh submission/fusion_weights.s4.json \
  outputs/adapters/f2_all/adapter outputs/adapters/v4b_verify_r1b/adapter outputs/adapters/f4_all/adapter
bash scripts/container/build.sh
python scripts/container/make_smoke_fixture.py
bash scripts/container/run_artifact.sh submission/smoke/input submission/smoke/output
```

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The report's style file is CC BY 4.0.
