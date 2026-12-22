#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

"$PY" -m avcsr.perception.embed videos --video-dir data/videos \
  --out outputs/embed/videos.fold0.npz --fold 0
"$PY" -m avcsr.perception.embed queries --split val --out outputs/embed/queries.val.npz
"$PY" -m avcsr.perception.embed eval --videos outputs/embed/videos.fold0.npz \
  --queries outputs/embed/queries.val.npz --write outputs/embed/pred.val.fold0.jsonl
"$PY" -m avcsr.perception.infer_hf verify --limit 400 --out outputs/zs/verify.4b.holdout.jsonl
"$PY" -m avcsr.perception.infer_hf timeline --limit 8 --out outputs/zs/timeline.4b.holdout.jsonl
