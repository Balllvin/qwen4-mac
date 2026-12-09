# Agent Optimization Guide: Qwen4-35B-A3B & Hybrid MoE Models

This guide is for AI agents and systems engineers tuning Qwen4-35B-A3B (and similar hybrid Gated DeltaNet + sparse MoE + PLE n-gram models) on Apple Silicon (`qwen4-mac` Metal 4 + MLX) and NVIDIA GPUs (`vLLM` / `SGLang`).

---

## 1. Architecture memory physics

Qwen4-35B-A3B splits into three memory components:

1. **Weights (linear, attention, DeltaNet, MoE experts):**
   - `FP8` (`F8_E4M3` per-channel): 54.0 GB weights on disk (55.0 GB bundle), 41.3 GiB resident in RAM when streaming PLE (`33.5 GiB` with `--expert-memory 23G` on 64 GB Macs).
   - `NVFP4` (pure `W4A16_NVFP4`): 43.1 GB weights on disk (44.0 GB bundle), 20.8 GiB weights (`25.5 GiB` fixed runtime at 5 lanes; `26.3 GiB` at 16 lanes) in RAM when streaming PLE (`4.16M` KV token room at 5 lanes on 64 GB Macs; `5` parallel `256K` agents use only `7.8 GiB` `NVFP4` KV cache).
   - `GGUF` (4-bit `Q4_K_M`): 36.4 GB on disk (`35.5 GB` weights + `0.9 GB` vision `mmproj`; `37.2 GB` bundle), 25.9 GiB fixed in RAM when streaming PLE.
2. **PLE n-gram embedding table (~14-39 GB depending on checkpoint layout):**
   - Accessed sparsely per token ID. Streaming from SSD via `--ple-memory 1G` or `2G` keeps hot rows in host RAM while saving GPU/unified memory with zero decode speed penalty.
3. **Hybrid context state (attention KV + fixed DeltaNet recurrent state):**
   - Only 10 of 40 layers are indexed full attention (`2` KV heads, `head_dim=256`, plus compressed indexer keys).
   - The remaining 30 layers are Gated DeltaNet (`linear_attention`), whose recurrent state is fixed-size per lane regardless of context length.
   - Exact attention KV + indexer footprint per lane (`pipeline/release/model_cards.py::_kv_gib`), in GiB:

| KV format (`--kv-format`) | 256K context | 512K context | 1M context |
| --- | ---: | ---: | ---: |
| `nvfp4` (recommended) | 1.56 | 3.12 | 6.25 |
| `int8` | 2.66 | 5.31 | 10.62 |
| `bf16` | 5.16 | 10.31 | 20.62 |

---

## 2. Apple Silicon tuning (`qwen4-mac` Metal 4)

### Hardware-tier checklist

| Unified memory | Recommended release | `--kv-format` | `--ple-memory` | `--expert-memory` | `--max-concurrent-requests` | Target context |
| --- | --- | --- | --- | --- | --- | --- |
| 32 GB - 36 GB | `balllvin/Qwen4-35B-NVFP4` | `nvfp4` | `1G` | omit | 1 - 2 | 128K - 256K |
| 48 GB | `balllvin/Qwen4-35B-NVFP4` or `GGUF` | `nvfp4` | `1G` - `2G` | omit | 2 - 8 | 256K - 512K |
| 64 GB (`NVFP4`) | `balllvin/Qwen4-35B-NVFP4` | `nvfp4` | `1G` | omit | 5 (`7.8 GiB` KV for 5x 256K; max `16`) | 256K - 1M |
| 64 GB (`FP8`) | `balllvin/Qwen4-35B-FP8` | `nvfp4` | `1G` | `23G` | 8 - 12 | 256K - 512K |
| 96 GB - 128 GB+ | `balllvin/Qwen4-35B-FP8` | `nvfp4` | `2G` | omit | 12 - 16 | 512K - 1M |

Always pass `--weights fast` on `NVFP4` for maximum Apple Silicon throughput (`Q8_0` HyperConnection + `AF6_G64` dense/head while keeping on-disk safetensors strictly `W4A16_NVFP4`; use `--weights original` for exact stored layout on `FP8`/`GGUF` or exact verification). Pass `--weights auto` only for unquantized `BF16` weights.

### Recommended `qwen4-mac` launch command

For `64 GB` Macs running `NVFP4` (`21.35 ms` `B1` / `49.18 ms` `B5` fused step latency, `190.1` greedy / `158.7` coding / `108.8-119.5` open `C=1`, `333.9-343.1` coding / `260.4-268.2` open `C=5` tok/s, `BSD-1.0-Flash` `3.84/4.00` quality):

```bash
./splash serve \
  --model local/Qwen4-35B-NVFP4 \
  --model-dir "$HOME/models/Qwen4-35B-NVFP4" \
  --draft-model "$HOME/models/Qwen4-35B-NVFP4/dflash2" \
  --lora-adapter "$HOME/models/Qwen4-35B-NVFP4/adapters/peft" \
  --offline --host 127.0.0.1 --port 8097 --no-webui \
  --max-context 262144 --ple-memory 2G \
  --kv-format nvfp4 --state-format fp32 --cached-states exact \
  --activations bf16 --weights fast --verify-rows auto \
  --max-concurrent-requests 5 \
  --persistent-cache --max-cache-disk 32G
```

For `64 GB` Macs running `FP8` (keep `--expert-memory 23G` so macOS memory pressure stays `normal` across 12 concurrent lanes; omit `--expert-memory` on `96 GB+` Macs or on `NVFP4`/`GGUF`):

```bash
./splash serve \
  --model local/Qwen4-35B-FP8 \
  --model-dir "$HOME/models/Qwen4-35B-FP8" \
  --draft-model "$HOME/models/Qwen4-35B-FP8/dflash2" \
  --lora-adapter "$HOME/models/Qwen4-35B-FP8/adapters/peft" \
  --offline --host 127.0.0.1 --port 8097 --no-webui \
  --max-context 262144 \
  --ple-memory 1G --expert-memory 23G \
  --kv-format nvfp4 --state-format fp32 --cached-states exact \
  --activations bf16 --weights original \
  --max-concurrent-requests 12 \
  --persistent-cache --max-cache-disk 32G
```

For `GGUF` in `--model-dir` mode, also pass `--mmproj "$HOME/models/Qwen4-35B-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf"` if you need vision (omit `--mmproj` or pass `--language-only` for text-only).

### Key flags

- `--kv-format nvfp4`: Native `E2M1` + per-16 `FP8 E4M3` QSA KV kernels (`qwen4-mac` accepts `nvfp4`, `int8`, `bf16`).
- `--ple-memory 1G`: Streams the PLE n-gram table from SSD via a bounded host row cache.
- `--expert-memory 23G`: Bounds streamed FP8 MoE expert cache on `64 GB` hosts to prevent macOS memory pressure warnings under concurrency.
- `--lora-adapter <dir>`: Applies an exact `BF16`/`FP16`/`F32` PEFT QSA LoRA (`q_proj, k_proj, v_proj, o_proj`) over quantized weights without modifying base weights.
- `--draft-model <dir>`: Attaches the DFlash2 speculative drafter (`dflash2/`) for multi-token verification per step. `qwen4-mac` always requires a DFlash2 draft; omit `--draft-model` only when `RadixArk/Qwen4-35B-A3B-Dflash2` is already in your Hugging Face cache.
- `--state-format fp32 --cached-states exact --activations bf16`: Keeps Gated DeltaNet recurrent states exact across long multi-turn sessions and persistent SSD prefix restores.

### Concurrency sweep protocol (`1..16` lanes)

1. Start at `--max-concurrent-requests 4` and check `/status` (`ready`, `memory_pressure`, `thermal_state`, `maximum_context_tokens`).
2. Sweep `1 -> 4 -> 8 -> 12 -> 16` lanes and verify `memory_pressure` stays `normal`.
3. Choose the highest lane count that avoids claim waits or pressure warnings.

---

## 3. Native MLX serving (`oMLX` / `mlx_vlm`)

Run from the cloned `qwen4-mac` repo (`torch` and `safetensors` required). `export-mlx` reads `FP8`, `NVFP4`, or `BF16` checkpoints (not `.gguf`) and converts base weights only:

```bash
python3 -m pipeline.cli qad export-mlx \
  --src-dir "$HOME/models/Qwen4-35B-NVFP4" \
  --mode nvfp4 \
  --out-dir "$HOME/models/Qwen4-35B-NVFP4-MLX"
```

Serve with the pre-converted runtime adapter (`--adapter-path "$HOME/models/Qwen4-35B-NVFP4/adapters/mlx"` in `mlx_vlm.server` / `oMLX`), or pass `--lora-dir "$HOME/models/Qwen4-35B-NVFP4/adapters/peft"` to `export-mlx` to merge the adapter into standalone MLX weights. Run `python3 -m pipeline.cli adapter peft-to-mlx --src-dir <peft_dir> --out-dir <mlx_dir>` only if converting a custom PEFT adapter.

---

## 4. NVIDIA GPUs (`vLLM` / `SGLang`)

### Physics-only context sizing

Never hardcode `--max-model-len` blindly. Run from the cloned `qwen4-mac` repo (`torch` + `safetensors`), subtract GPU-resident weight bytes (all `.safetensors` tensors except `ngram_embedding`, plus `4 GiB` headroom, matching `pipeline/qad/run_phase4_evals.sh`) from free GPU VRAM, and compute the physical KV ceiling:

```bash
VIEW_DIR="$HOME/models/Qwen4-35B-FP8-vllm"
PHYS_CTX=$(python3 -c "
import pathlib, torch
from safetensors import safe_open
from pipeline.qad.qwen4_physics import compute_physical_context_limit
v = pathlib.Path('$VIEW_DIR')
gpu_b = sum(f.get_tensor(k).numel() * f.get_tensor(k).element_size() for p in sorted(v.glob('*.safetensors')) for f in [safe_open(p, framework='pt')] for k in f.keys() if 'ngram_embedding' not in k)
free_b, total_b = torch.cuda.mem_get_info(0)
kv_b = max(int(total_b * 0.20), int(free_b * 0.90) - gpu_b - 4 * (1024**3))
print(compute_physical_context_limit(v, kv_b, batch_size=8))
")
```

### FP8 (`H100` / `A100` / `RTX PRO 6000`)

Build the fused 3D MoE `vllm_view` (symlinked, zero extra weight copy), then serve (`use $HOME`, not `~` after `=`; leave `--quantization` unset so `vLLM` reads the `compressed-tensors` config written into `vllm_view/config.json`):

```bash
python3 -c "
from pathlib import Path
from pipeline.qad.export_fp8_qwen4 import create_vllm_fp8_view
create_vllm_fp8_view(Path('$HOME/models/Qwen4-35B-FP8'), Path('$HOME/models/Qwen4-35B-FP8-vllm'))
"

vllm serve "$HOME/models/Qwen4-35B-FP8-vllm" \
  --dtype bfloat16 --max-model-len "$PHYS_CTX" \
  --max-num-seqs 16 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --enable-lora --max-lora-rank 32 --lora-modules adapter="$HOME/models/Qwen4-35B-FP8/adapters/peft"
```

Under `SGLang`, pass `--model-path "$HOME/models/Qwen4-35B-FP8-vllm" --context-length "$PHYS_CTX" --lora-paths adapter="$HOME/models/Qwen4-35B-FP8/adapters/peft"`.

### Pure `W4A16_NVFP4` (`Blackwell B200` / `RTX PRO 6000`)

1. Build the fused-expert `vllm_view` and verify tied `weight_scale_2` groups (`bf16_ffn_layers=[]`, shared `w1/w3` scale):
   ```bash
   python3 -c "
   from pathlib import Path
   from pipeline.qad.export_nvfp4_qwen4 import create_vllm_fused_view
   create_vllm_fused_view(Path('$HOME/models/Qwen4-35B-NVFP4'), Path('$HOME/models/Qwen4-35B-NVFP4-vllm'))
   "
   python3 -m pipeline.cli qad fused-scales "$HOME/models/Qwen4-35B-NVFP4-vllm" --arch generic
   ```
2. Serve with `vllm serve "$HOME/models/Qwen4-35B-NVFP4-vllm" --quantization modelopt --max-model-len "$PHYS_CTX" --enable-lora --max-lora-rank 32 --lora-modules adapter="$HOME/models/Qwen4-35B-NVFP4/adapters/peft"`.
3. Check vLLM logs via `pipeline.qad.fused_scales.serve_log_errors` to confirm zero `weight_scale_2` mismatch warnings.

---

## 5. End-to-end retraining and calibration loop

1. **Score & shape RL rollouts** with `BSD-1.0-Flash` (`python3 -m pipeline.cli bsd --mode shape-shard --keep-zero-var-for-bsd`).
2. **Train QSA LoRA** (`python3 -m pipeline.cli adapter grpo`) and gate on refusal rate `<= 5.0%` (`adapter eval-refusal`) and `BSD-1.0-Flash` AutoRL wave gates (`bsd --mode meta-advise`).
3. **Recalibrate FP8 / NVFP4** via QAD (`train_qad_fp8.py` / `train_qad_nvfp4.py`) and verify long-horizon BF16 agreement (`qad eval`).
4. **Distill DFlash2** (`python3 -m pipeline.cli dflash2 train-colab`).
5. **Publish** via `python3 -m pipeline.cli publish` and verify cards with `python3 -m pipeline.cli cards --verify-all` against `pipeline/release/MODEL_CARD_TEMPLATE.md`.
