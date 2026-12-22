#!/usr/bin/env bash
source "$(dirname "$0")/../lib.sh"

for model in Qwen/Qwen3-VL-Embedding-2B Qwen/Qwen3-VL-4B-Instruct; do
  log "$model"
  hf download "$model" --exclude "*.gguf" | tail -1
done
