#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

push_args=(--no-push)
if [[ "${1:-}" == "--push" ]]; then
  push_args=(--repo-id "${AVCSR_REPO_ID:?set AVCSR_REPO_ID to your submission repository}")
  shift
fi
rm -rf submission/src
mkdir -p submission/src
cp -r src/avcsr submission/src/avcsr
find submission/src -name __pycache__ -type d -exec rm -rf {} +

"$PY" "$PREP_KIT/build_submission.py" \
  --context "$ROOT/submission" --base-image "$BASE_IMAGE" --image-tag avcsr-submission:local \
  --output-dir "$ROOT/submission/.cascade-build" "${push_args[@]}" "$@"
