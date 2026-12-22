#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

WEIGHTS="${1:?usage: stage.sh <fusion_weights.json> <adapter dir> [<adapter dir> ...]}"
shift
if [[ $# -lt 1 ]]; then
  echo "need at least one adapter" >&2
  exit 1
fi
HF="${HF_HOME:-$HOME/hf}"

if [[ -n "${STAGE_Q4:-}" && ! -f submission/models/Qwen3-VL-4B-q4/quant_meta.json ]]; then
  mkdir -p submission/models/Qwen3-VL-4B-q4
  cp -r --preserve=timestamps "$HOME/models/Qwen3-VL-4B-q4/." submission/models/Qwen3-VL-4B-q4/
fi
for model in ${STAGE_FULL_MODELS:-Qwen3-VL-4B-Instruct}; do
  target=submission/models/$model
  if [[ -f $target/config.json ]]; then
    log "kept $target"
    continue
  fi
  snapshot=$(ls -d "$HF"/hub/models--Qwen--"$model"/snapshots/*/ | head -1)
  mkdir -p "$target"
  cp -rL --preserve=timestamps "$snapshot". "$target/"
  log "staged $model"
done

rm -rf submission/adapters
index=1
for adapter in "$@"; do
  target=submission/adapters/a$index
  mkdir -p "$target"
  cp --preserve=timestamps "$adapter"/adapter_config.json "$adapter"/adapter_model.safetensors "$target/"
  if [[ -f $adapter/video.json ]]; then cp "$adapter/video.json" "$target/"; fi
  log "a$index <- $adapter"
  index=$((index + 1))
done
cp "$WEIGHTS" submission/fusion_weights.json

rm -rf submission/ego
mkdir -p submission/ego
EGO="${EGO_MODEL-outputs/egoflow/model_container.pkl}"
if [[ -n $EGO && -f $EGO ]]; then
  cp "$EGO" submission/ego/model.pkl
  log "ego <- $EGO"
else
  touch submission/ego/.none
  log "no ego model"
fi
