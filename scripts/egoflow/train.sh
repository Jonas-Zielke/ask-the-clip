#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

export OMP_NUM_THREADS=1
EGO=outputs/egoflow
WORKERS="${WORKERS:-12}"
ego() { nice -n 19 "$PY" -m avcsr.perception.egoflow "$@"; }
mkdir -p $EGO

ego features --out $EGO/feats_v2 --workers "$WORKERS"
ego features --out $EGO/feats_v3x --version -3 --workers "$WORKERS"
ego merge --feats $EGO/feats_v2 --extra $EGO/feats_v3x --out $EGO/feats_v3

export OMP_NUM_THREADS=16
ego train --feats $EGO/feats_v3 --version 3 --out $EGO/model_v3.pkl
ego eval --feats $EGO/feats_v3 --model $EGO/model_v3.pkl >$EGO/eval_fold0_v3.json
"$PY" -m avcsr.rank.egofuse \
  --verifier outputs/verify/r1b.canon_r2.pooled.jsonl \
  --verifier outputs/verify/v2_bd_s500.canon_r2.pooled.jsonl \
  --model $EGO/model_v3.pkl --feats $EGO/feats_v3 \
  --families left_turn,right_turn,lane_change_left,lane_change_right,nudge --weights 0,0.5,0.75,1,1.5

ego train --feats $EGO/feats_v3 --version 3 --all-clips \
  --fuse-families left_turn,right_turn,lane_change_left,lane_change_right,nudge \
  --out $EGO/model_container.pkl
