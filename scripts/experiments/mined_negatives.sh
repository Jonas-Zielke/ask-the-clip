#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

clips=outputs/verify/train_clips.fold0.txt
"$PY" -c "from avcsr.data.splits import train_clips; print('\n'.join(sorted(train_clips(0))))" >$clips
"$PY" -m avcsr.perception.verify_matrix --adapter outputs/adapters/v2_bd_s500 --split train \
  --batched 64 --clips-list $clips --out outputs/verify/v2s500.train.jsonl
"$PY" -m avcsr.synth.mine --matrix outputs/verify/v2s500.train.jsonl \
  --out outputs/sft_v3/mined.jsonl --merge-with outputs/sft_v2/verify.v2.train.jsonl \
  --merged-out outputs/sft_v3/verify.v3.train.jsonl --base-ratio 1.0

V3=outputs/adapters/v3_bd
args=(--resume outputs/adapters/v2_bd_s500 --blockdiag
  --verify outputs/sft_v3/verify.v3.train.jsonl --holdout outputs/sft_v2/verify.holdout.jsonl
  --turns 48 --max-tokens 9000 --steps 300 --lr 5e-5 --warmup 15 --grad-accum 8
  --eval-every 150 --save-every 50 --holdout-n 200 --seed 20261022 --workers 3)
train_watchdog $V3 300 "${args[@]}"
canonical_matrix v3 $V3/adapter
