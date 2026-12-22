#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

TAG="${1:-container}"
"$PY" third_party/cascade-devkit/self-evaluation-kit/self_eval.py \
  --artifact "$ROOT/submission/.cascade-build" --base-image "$BASE_IMAGE" \
  --dataset-root "$ROOT/data/cascade" --video-root "$ROOT/data/videos" \
  --split-name cascade-v1.0 --split val --gpus all \
  --workdir "$ROOT/outputs/self_eval_work_$TAG" --out "$ROOT/outputs/self_eval.$TAG.json"
