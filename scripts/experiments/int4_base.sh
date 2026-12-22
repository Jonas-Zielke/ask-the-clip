#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

SRC="${1:?usage: int4_base.sh <Qwen3-VL-4B snapshot dir>}"
ROUNDTRIP="${ROUNDTRIP:-$HOME/models/Qwen3-VL-4B-q4rt}"

"$PY" -m avcsr.perception.quant_store pack --src "$SRC" --out submission/models/Qwen3-VL-4B-q4
"$PY" -m avcsr.perception.quant_store roundtrip --src "$SRC" --out "$ROUNDTRIP"

canonical_matrix v2s500.q4rt outputs/adapters/v2_bd_s500 --model "$ROUNDTRIP"
canonical_matrix r1b.q4rt outputs/adapters/v4b_verify_r1b/adapter --model "$ROUNDTRIP"

"$PY" -m avcsr.perception.train_lora --model "$ROUNDTRIP" --out outputs/adapters/v2_q4 \
  --resume outputs/adapters/v2_bd_s500 --blockdiag --verify outputs/sft_v2/verify.v2.train.jsonl \
  --holdout outputs/sft_v2/verify.holdout.jsonl --turns 48 --max-tokens 9000 --steps 250 \
  --lr 3e-5 --warmup 10 --grad-accum 8 --eval-every 125 --save-every 50 --holdout-n 200 \
  --seed 20261013 --workers 3
canonical_matrix v2q4.q4rt outputs/adapters/v2_q4/adapter --model "$ROUNDTRIP"
