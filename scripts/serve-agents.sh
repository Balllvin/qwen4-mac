#!/bin/sh
# Local Qwen4-35B-NVFP4 on a shared 64 GiB Apple Silicon host.
set -eu
cd "$(dirname "$0")/.."
model=${MODEL_DIR:-"$HOME/models/qwen4/Qwen4-35B-NVFP4"}
exec ./splash serve \
  --model local/Qwen4-35B-NVFP4 --model-dir "$model" \
  --draft-model "$model/dflash2" --lora-adapter "$model/adapters/peft" \
  --offline --no-webui --host 127.0.0.1 --port "${PORT:-8097}" \
  --max-context 262144 --max-concurrent-requests "${LANES:-16}" \
  --decode-share "${DECODE_SHARE:-0.5}" \
  --max-memory "${MAX_MEMORY:-32G}" --ple-memory "${PLE_MEMORY:-536870912}" \
  --kv-format nvfp4 --state-format fp32 --cached-states exact \
  --weights fast --activations bf16 --idle-release off \
  --persistent-cache --cache-dir "${CACHE_DIR:-$HOME/.bs/kv-cache-splash}" \
  --max-cache-disk "${CACHE_DISK:-32G}" --cache-history-spacing "${HISTORY_SPACING:-4096}" \
  "$@"
