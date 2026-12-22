#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

common=(--resume outputs/adapters/v4b_verify_r1b/adapter --blockdiag
  --verify outputs/sft_all/verify.all.train.jsonl --holdout outputs/sft_v2/verify.holdout.jsonl
  --turns 48 --max-tokens 9000 --steps 3000 --stop-after 500 --lr 1e-4 --warmup 30 --grad-accum 8
  --eval-every 250 --save-every 50 --holdout-n 200 --workers 3)

train_watchdog outputs/adapters/f2_all 500 "${common[@]}" --seed 20261027
train_watchdog outputs/adapters/f4_all 500 "${common[@]}" --seed 20261028 \
  --fps 4 --width 448 --height 256
four_fps outputs/adapters/f4_all/adapter
log "final retrain done"
