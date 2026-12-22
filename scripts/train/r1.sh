#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

RUN1=outputs/adapters/v4b_verify_r16
R1=outputs/adapters/v4b_verify_r1b

"$PY" -m avcsr.perception.train_lora --out $RUN1 --steps 500 --grad-accum 8 --turns 12 \
  --eval-every 100 --save-every 100 --holdout-n 120 --workers 3
"$PY" -m avcsr.perception.train_lora --out $R1 --resume $RUN1/adapter \
  --steps 600 --lr 5e-5 --warmup 10 --seed 20261008 --grad-accum 8 --turns 12 \
  --eval-every 100 --save-every 100 --holdout-n 200 --workers 3
canonical_matrix r1b $R1/adapter
