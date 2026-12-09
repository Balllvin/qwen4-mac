#!/usr/bin/env bash
set -euo pipefail

# Serve OBLITERATUS/Qwen4-35B-A3B-OBLITERATED (qwen4_exp copy) on vLLM with runtime LoRA.
# Usage: bash serve_vllm.sh <qwen4_exp_dir> [lora_name=lora_path] [port=8000]

MODEL_DIR=${1:?pass qwen4_exp model dir}
LORA_SPEC=${2:-}
PORT=${3:-8000}
VLLM_BIN=${VLLM_BIN:-/content/vllm-venv/bin/vllm}
LOG=${VLLM_LOG:-/content/vllm.log}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PY_BIN="${PY_BIN:-$([ -x /content/train-venv/bin/python ] && echo /content/train-venv/bin/python || command -v python3)}"

# Compute physical context limit dynamically from config.json + free GPU VRAM
PHYS_CTX=$("$PY_BIN" -c "
import torch, sys
sys.path.insert(0, '$PIPELINE_DIR/qad')
from qwen4_physics import compute_physical_context_limit
free_b, total_b = torch.cuda.mem_get_info(0)
# Reserve room for weights + LoRA slots; compute safe physical KV limit
print(compute_physical_context_limit('$MODEL_DIR', int(total_b * 0.25), batch_size=8))
")

QUANT_ARGS=()
TOTAL_VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
if [ "${TOTAL_VRAM_GB:-0}" -lt 50000 ]; then
  echo "[serve_vllm] GPU VRAM=${TOTAL_VRAM_GB} MiB (<50 GiB); enabling --quantization bitsandbytes --load-format bitsandbytes"
  QUANT_ARGS=(--quantization bitsandbytes --load-format bitsandbytes)
elif [ "${TOTAL_VRAM_GB:-0}" -lt 90000 ]; then
  echo "[serve_vllm] GPU VRAM=${TOTAL_VRAM_GB} MiB (<90 GiB); enabling --quantization fp8"
  QUANT_ARGS=(--quantization fp8)
fi

LORA_ARGS=(
  --enable-lora
  --max-lora-rank 32
  --max-loras 4
  --lora-target-modules q_proj k_proj v_proj o_proj
)
if [ -n "$LORA_SPEC" ]; then
  LORA_ARGS+=(--lora-modules "$LORA_SPEC")
fi

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

nohup "$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name Qwen4-35B-A3B-OBLITERATED \
  --host 127.0.0.1 \
  --port "$PORT" \
  --dtype bfloat16 \
  "${QUANT_ARGS[@]}" \
  "${LORA_ARGS[@]}" \
  --mm-encoder-attn-backend TORCH_SDPA \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --max-model-len "$PHYS_CTX" \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  > "$LOG" 2>&1 < /dev/null &

echo $! > /content/vllm.pid
echo "[serve_vllm] Started vLLM PID $(cat /content/vllm.pid) on port $PORT (max_model_len=$PHYS_CTX), waiting for /health..."
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[serve_vllm] READY on port $PORT"
    exit 0
  fi
  if ! kill -0 "$(cat /content/vllm.pid)" 2>/dev/null; then
    echo "[serve_vllm] DIED prematurely! Tail of $LOG:"
    tail -n 60 "$LOG"
    exit 1
  fi
  sleep 5
done
echo "[serve_vllm] Timed out waiting for /health"
tail -n 60 "$LOG"
exit 1
