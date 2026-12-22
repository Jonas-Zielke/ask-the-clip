#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && { pwd -W 2>/dev/null || pwd; })"
cd "$ROOT"

export MSYS_NO_PATHCONV=1
export AVCSR_ROOT="$ROOT"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PY:-python}"
BASE_IMAGE="python:3.12@sha256:2575347025c314e37d89d4b353904edbe1824a6117b8eeffe52254879e4f6146"
PREP_KIT="$ROOT/third_party/cascade-devkit/docker-prep-kit"
TEXTS="outputs/verify/texts.val.r2.jsonl"
STALL_SECONDS="${STALL_SECONDS:-900}"

log() { echo "[$(date '+%F %T')] $*"; }

train_watchdog() {
  local out=$1 total=$2
  shift 2
  local attempt
  for attempt in 1 2 3 4; do
    local resume=()
    if [[ -f $out/trainer_state.pt ]]; then resume=(--resume-state "$out"); fi
    log "train $out attempt $attempt ${resume[*]}"
    "$PY" -m avcsr.perception.train_lora --out "$out" "$@" "${resume[@]}" &
    local pid=$! started
    started=$(date +%s)
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local changed
      changed=$(stat -c %Y "$out/train_log.jsonl" 2>/dev/null || echo 0)
      if ((changed < started)); then changed=$started; fi
      if (($(date +%s) - changed > STALL_SECONDS)); then
        log "no progress for ${STALL_SECONDS}s, killing $pid"
        pkill -9 -P $pid || true
        kill -9 $pid || true
        break
      fi
    done
    local code=0
    wait $pid || code=$?
    local step
    step=$(cat "$out/adapter/step.txt" 2>/dev/null || echo 0)
    log "train $out exit $code at saved step $step"
    if ((step >= total)); then return 0; fi
  done
  return 1
}

fold_matrix() {
  local name=$1 adapter=$2
  shift 2
  "$PY" -m avcsr.perception.verify_matrix --adapter "$adapter" --n-clips 500 --batched 64 \
    --out "outputs/verify/$name.fold0.500.jsonl" "$@"
}

canonical_matrix() {
  local name=$1 adapter=$2
  shift 2
  "$PY" -m avcsr.perception.verify_matrix --adapter "$adapter" --n-clips 500 --batched 64 \
    --texts-file "$TEXTS" --out "outputs/verify/$name.canon_r2.fold0.500.jsonl" "$@"
  "$PY" -m avcsr.rank.canonical pool --split val --reps 2 \
    --matrix "outputs/verify/$name.canon_r2.fold0.500.jsonl" \
    --out "outputs/verify/$name.canon_r2.pooled.jsonl"
}

four_fps() {
  echo '{"fps": 4, "width": 448, "height": 256}' >"$1/video.json"
}
