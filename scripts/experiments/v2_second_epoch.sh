#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

V2=outputs/adapters/v2_bd
"$PY" -m avcsr.perception.train_lora --out $V2 --resume-state $V2 --blockdiag \
  --verify outputs/sft_v2/verify.v2.train.jsonl --holdout outputs/sft_v2/verify.holdout.jsonl \
  --turns 48 --max-tokens 9000 --steps 3000 --stop-after 1000 --lr 1e-4 --warmup 30 \
  --grad-accum 8 --eval-every 250 --save-every 50 --holdout-n 200 --seed 20261010 --workers 3
mkdir -p ${V2}_s1000
cp $V2/adapter/* ${V2}_s1000/
fold_matrix v2_bd_s1000 ${V2}_s1000
