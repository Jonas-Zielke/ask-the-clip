#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

V2=outputs/adapters/v2_bd
args=(--resume outputs/adapters/v4b_verify_r1b/adapter --blockdiag
  --verify outputs/sft_v2/verify.v2.train.jsonl --holdout outputs/sft_v2/verify.holdout.jsonl
  --turns 48 --max-tokens 9000 --steps 3000 --stop-after 500 --lr 1e-4 --warmup 30 --grad-accum 8
  --eval-every 250 --save-every 50 --holdout-n 200 --seed 20261010 --workers 3)
train_watchdog $V2 500 "${args[@]}"
mkdir -p ${V2}_s500
cp $V2/adapter/* ${V2}_s500/
canonical_matrix v2_bd_s500 ${V2}_s500
