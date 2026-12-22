#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

INPUT="${1:?usage: run_artifact.sh <input dir> <output dir>}"
OUTPUT="${2:?usage: run_artifact.sh <input dir> <output dir>}"
rm -rf "$OUTPUT"
mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && { pwd -W 2>/dev/null || pwd; })"
INPUT="$(cd "$INPUT" && { pwd -W 2>/dev/null || pwd; })"

start=$(date +%s)
if [[ -n "${CPUS:-}" ]]; then
  docker run --rm --network none --gpus all --cpus "$CPUS" --memory "${MEM:-32g}" \
    -v "$ROOT/submission/.cascade-build:/artifact:ro" \
    -v "$PREP_KIT/_apply_layers.py:/cascade/_apply_layers.py:ro" \
    -v "$INPUT:/input:ro" -v "$OUTPUT:/output" \
    "$BASE_IMAGE" python3 /cascade/_apply_layers.py /artifact
else
  "$PY" "$PREP_KIT/reconstruct_submission.py" \
    --artifact "$ROOT/submission/.cascade-build" --base-image "$BASE_IMAGE" \
    --input "$INPUT" --output "$OUTPUT" --network none --gpus all
fi
log "wall time $(($(date +%s) - start)) s"

"$PY" "$PREP_KIT/validate_submission.py" --predictions "$OUTPUT/predictions.jsonl" \
  --queries "$INPUT/queries.jsonl" --videos "$INPUT/videos.jsonl" --top-k 100
"$PY" scripts/container/check_rankings.py "$OUTPUT/predictions.jsonl"
cat "$OUTPUT/timings.json"
