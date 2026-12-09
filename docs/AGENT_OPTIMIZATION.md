# Agent Optimization Guide: Qwen4-35B-A3B & Hybrid MoE Models

This guide is written for AI agents and systems engineers tuning Qwen4-35B-A3B (and similar hybrid Gated DeltaNet + sparse MoE + PLE n-gram models) on **Apple Silicon (`qwen4-mac` Metal 4 + MLX)** and **NVIDIA GPUs (`vLLM` / `SGLang`)**.

---

## 1. Architecture Memory Physics (Why Qwen4 Scales Differently)

Qwen4-35B-A3B combines three distinct state/weight components:

1. **Sparse MoE + Dense Attention/DeltaNet Weights:**
   - `FP8` (`F8_E4M3` per-channel): `54.0 GB` total on disk (`~42.5 GiB` resident when streaming PLE).
   - `GGUF` (`Q4_K_M`): `33.0 GB` main file (`~24.0 GiB` resident when streaming PLE).
   - `NVFP4` (`W4A16_NVFP4`, pure E2M1): `~24.0 GB` on disk (`~20.5 GiB` resident when streaming PLE).
2. **PLE N-Gram Embedding Table (`~11.5 - 14 GB`):**
   - Accessed sparsely per token ID. Streaming from SSD via `--ple-memory 2G` keeps hot rows in host RAM while reclaiming `10+ GiB` of wired GPU memory for context and concurrency.
3. **Hybrid Context State (Attention KV + Fixed DeltaNet Recurrent State):**
   - Only `10` of `40` layers are indexed full attention (`2` KV heads, `head_dim=256`, plus compressed indexer keys).
   - The remaining `30` layers are Gated DeltaNet (`linear_attention`), whose recurrent state is **fixed-size per lane** regardless of context length.
   - Exact attention KV + indexer footprint per lane (`pipeline/release/model_cards.py::_kv_gib`):

| KV Format (`--kv-format`) | 256K Context | 512K Context | 1M (1,048K) Context | Ratio vs NVFP4 |
| --- | ---: | ---: | ---: | ---: |
| `nvfp4` (Recommended) | `1.56 GiB` | `3.12 GiB` | `6.25 GiB` | `1.0x` |
| `int8` | `2.66 GiB` | `5.31 GiB` | `10.62 GiB` | `1.7x` |
| `bf16` | `5.16 GiB` | `10.31 GiB` | `20.62 GiB` | `3.3x` |

---

## 2. Apple Silicon Tuning (`qwen4-mac` Metal 4)

### Hardware-Tier Checklist

| Unified Memory | Recommended Release | `--kv-format` | `--ple-memory` | `--weights` | `--max-concurrent-requests` | Target Context |
| --- | --- | --- | --- | --- | --- | --- |
| `32 GB - 36 GB` | `balllvin/Qwen4-35B-NVFP4` | `nvfp4` | `1G` - `2G` | `original` | `1` - `2` | `128K` - `256K` |
| `48 GB` | `balllvin/Qwen4-35B-NVFP4` or `GGUF` | `nvfp4` | `2G` | `original` | `2` - `4` | `256K` - `512K` |
| `64 GB` | `balllvin/Qwen4-35B-FP8` (daily driver) | `nvfp4` | `2G` | `original` | `4` - `8` | `256K` - `512K` |
| `96 GB - 128 GB+` | `balllvin/Qwen4-35B-FP8` | `nvfp4` | `4G` or `off` | `original` | `8` - `16` | `512K` - `1M` |

### Recommended `qwen4-mac` Launch Command

```bash
./splash serve \
  --model local/Qwen4-35B-FP8 \
  --model-dir ~/models/Qwen4-35B-FP8 \
  --draft-model ~/models/Qwen4-35B-FP8/dflash2 \
  --lora-adapter ~/models/Qwen4-35B-FP8/adapters/peft \
  --offline --host 127.0.0.1 --port 8097 \
  --max-context 262144 \
  --ple-memory 2G \
  --kv-format nvfp4 \
  --state-format fp32 \
  --cached-states exact \
  --activations bf16 \
  --weights original \
  --max-concurrent-requests 4
```

### Key Flag Decisions for Agents

- **`--kv-format nvfp4`:** Uses native `E2M1` + per-16 `FP8 E4M3` QSA KV kernels with vectorized path commits, saving `3.3x` KV RAM vs `bf16` and `1.7x` vs `int8`.
- **`--weights original`:** Loads quantized weights (`FP8` / `NVFP4` / `GGUF`) in their exact calibrated layout without re-quantizing projections at startup. Use `--weights auto` only if serving an unquantized `BF16` checkpoint that benefits from `Q8_0` projection packing.
- **`--ple-memory 2G`:** Streams the `~14 GB` PLE n-gram table from SSD through a `2 GiB` host cache. Only pass `--ple-memory off` on `96 GB+` machines when latency on cold random tokens matters more than RAM headroom.
- **`--lora-adapter <dir>`:** Attaches an exact `BF16`/`FP16`/`F32` PEFT QSA LoRA (`q_proj, k_proj, v_proj, o_proj`) on top of quantized `FP8` / `NVFP4` / `GGUF` base weights at runtime without touching base weights. Omit to serve the base model alone.
- **`--draft-model <dir>`:** Attaches a `DFlash2` speculative drafter (`dflash2-BS-r4`) for multi-token verification per decode cycle. Pair a LoRA-tuned drafter when serving with `--lora-adapter`.
- **`--state-format fp32 --cached-states exact --activations bf16`:** Preserves exact recurrent Gated DeltaNet precision across long multi-turn agentic sessions (`100-200+` turns) and SSD prefix-cache restores.
- **Persistent SSD Prefix Cache:** Add `--persistent-cache --max-cache-disk 32G` for agent loops that repeatedly replay repository/system prefixes across server restarts.

### Concurrency Sweep Protocol (`1..16` Lanes)

`qwen4-mac` supports up to `16` concurrent lanes (`--max-concurrent-requests 16`) via `AddressTable`-based per-lane bindings. When tuning for a new Mac:

1. Start at `--max-concurrent-requests 4` and verify `/status` (`capabilities.max_context_tokens` and `memory_plan.budget.concurrent_requests`).
2. Sweep `1 -> 2 -> 4 -> 8 -> 16` lanes under your target prompt/reply workload while checking:
   - Single-lane tok/s vs aggregate tok/s across active lanes.
   - Whether `memory_plan` begins spilling or shrinking `max_context_tokens`.
3. Choose the highest lane count that fits target context (`>= 256K`) without triggering weight/expert streaming thrash.

---

## 3. Native MLX Serving (`oMLX` / `mlx_vlm`)

1. Export base `FP8` or `NVFP4` weights to MLX format (runs on either Linux CUDA or macOS):

```bash
python3 -m pipeline.cli qad export-mlx \
  --src-dir ~/models/Qwen4-35B-FP8 \
  --mode fp8 \
  --out-dir ~/models/Qwen4-35B-FP8-MLX
```

2. Convert or reuse `adapters/mlx`:

```bash
python3 -m pipeline.cli adapter peft-to-mlx \
  --src-dir ~/models/Qwen4-35B-FP8/adapters/peft \
  --out-dir ~/models/Qwen4-35B-FP8/adapters/mlx
```

---

## 4. NVIDIA GPUs (`vLLM` / `SGLang`, `NVFP4` & `FP8`)

### Physics-Only Context Sizing

Never hardcode `--max-model-len` blindly. Compute the physical ceiling from `config.json` and free VRAM:

```bash
python3 -c "
import torch
from pipeline.qad.qwen4_physics import compute_physical_context_limit
free_b, _ = torch.cuda.mem_get_info(0)
print(compute_physical_context_limit('/path/to/model', int(free_b * 0.85), batch_size=8))
"
```

### FP8 (`H100` / `A100` / `RTX 4090` / `RTX 6000`)

- **vLLM:**
  ```bash
  vllm serve /path/to/vllm_view \
    --quantization fp8 \
    --dtype bfloat16 \
    --max-model-len "$PHYS_CTX" \
    --max-num-seqs 16 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --enable-lora --max-lora-rank 32 --lora-modules bs=/path/to/adapters/peft
  ```
- **SGLang:**
  ```bash
  python3 -m sglang.launch_server \
    --model-path /path/to/vllm_view \
    --quantization fp8 \
    --context-length "$PHYS_CTX" \
    --lora-paths bs=/path/to/adapters/peft
  ```

### Pure `W4A16_NVFP4` (Blackwell `B200` / `RTX 5090`)

1. Enforce strict NVFP4 invariants before serving:
   - Zero BF16 FFN fallbacks (`bf16_ffn_layers=[]`).
   - Fused projections (`q_proj/k_proj/v_proj`, `gate_proj/up_proj`, `w1/w3`) must share identical `weight_scale_2`:
     ```bash
     python3 -m pipeline.cli qad fused-scales /path/to/nvfp4_model --arch generic
     ```
2. Build the fused-expert `vllm_view` (symlinked, zero weight duplication) via `pipeline/qad/export_nvfp4_qwen4.py`.
3. Check vLLM logs after startup with `pipeline.qad.fused_scales.serve_log_errors` to confirm zero `weight_scale_2` mismatch warnings.

---

## 5. End-to-End Retraining & Calibration Loop

When adapting Qwen4 to a new tool harness or domain:

1. **Score & shape RL rollouts** with `BSD-1.0-Flash` (`python3 -m pipeline.cli bsd --mode shape-shard`), keeping zero-variance groups upstream (`--keep-zero-var-for-bsd`).
2. **Train QSA LoRA** (`python3 -m pipeline.cli adapter grpo`) and gate every checkpoint on:
   - Refusal compliance `<= 5.0%` (`python3 -m pipeline.cli adapter eval-refusal`).
   - `BSD-1.0-Flash` AutoRL wave gate (`python3 -m pipeline.cli bsd --mode meta-advise`).
3. **Recalibrate FP8 / NVFP4** via `bscode-splash` QAD (`train_qad_fp8.py` / `train_qad_nvfp4.py`) and verify Tier-1 long-horizon agreement (`101-200+` turns) via `python3 -m pipeline.cli qad eval`.
4. **Distill DFlash2** (`python3 -m pipeline.cli dflash2 train-colab`) so speculative acceptance stays calibrated to the updated policy.
5. **Publish** with `python3 -m pipeline.cli publish` and verify cards via `python3 -m pipeline.cli cards --verify-all`.
