#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

[[ -f data/splits/folds.json ]] || "$PY" -m avcsr.cli make-splits

"$PY" -m avcsr.perception.sft_data --out outputs/sft
"$PY" -m avcsr.perception.sft_data --out outputs/sft_v2 --pos-per-family 60 --neg-per-family 120
"$PY" -m avcsr.synth.contrast --out outputs/sft_v2/verify.contrast.train.jsonl \
  --merge-with outputs/sft_v2/verify.train.jsonl --merged-out outputs/sft_v2/verify.v2.train.jsonl
"$PY" -m avcsr.rank.canonical texts --split val --reps 2 --out "$TEXTS"
"$PY" scripts/data/make_final_data.py --out outputs/sft_all
