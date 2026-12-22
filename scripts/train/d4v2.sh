#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

D4=outputs/adapters/d4v2_bd
args=(--resume outputs/adapters/v4b_verify_r1b/adapter --blockdiag
  --verify outputs/sft_v2/verify.v2.train.jsonl --holdout outputs/sft_v2/verify.holdout.jsonl
  --fps 4 --width 448 --height 256 --turns 48 --max-tokens 9000 --steps 3000 --stop-after 500
  --lr 1e-4 --warmup 30 --grad-accum 8 --eval-every 250 --save-every 50 --holdout-n 200
  --seed 20261026 --workers 3)
train_watchdog $D4 500 "${args[@]}"
four_fps $D4/adapter
canonical_matrix d4v2 $D4/adapter --fps 4 --width 448 --height 256
