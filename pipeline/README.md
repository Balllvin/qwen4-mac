# Repeatable Qwen4 Optimization & Release Pipeline

Standalone toolkit for reproducing the complete `qwen4-mac` optimization stack on Qwen4-35B-A3B and similar hybrid Gated DeltaNet + MoE + PLE models:

1. **BSD-1.0-Flash** curation, RL reward shaping, and AutoRL meta-control (`pipeline/adapter/bsd_tuner.py`).
2. **LoRA GRPO** + PEFT-to-MLX conversion + refusal gating (`pipeline/adapter/`).
3. **QAD Quantization** for `F8_E4M3` and pure `W4A16_NVFP4` + native MLX (`pipeline/qad/`).
4. **DFlash2** speculative drafter distillation (`pipeline/dflash2/`).
5. **3-Repo Hugging Face Release** (`pipeline/release/`).

All scripts enforce physics-only context limits (`compute_physical_context_limit`, `max_seq_len=0`), Natural Thinking ON (`enable_thinking=True`), and repetition-loop stopping (`detect_repetition_loop`) with zero artificial token caps.

---

## Unified CLI

Inspect every subcommand with:

```bash
python3 -m pipeline.cli --help
python3 -m pipeline.cli adapter --help
python3 -m pipeline.cli qad --help
python3 -m pipeline.cli dflash2 --help
```

---

## Stage 1: BSD-1.0-Flash Scoring, Shaping & Curation

Run `BSD-1.0-Flash` locally on Apple Silicon via `bs-decider-metal` (zero CUDA VRAM cost) or against any OpenAI-compatible judge (`--bsd-url`):

```bash
# Shape RL rollout shard (produced with --keep-zero-var-for-bsd) and recompute Dr. GRPO advantages
python3 -m pipeline.cli bsd \
  --mode shape-shard \
  --in-file rollouts_raw.jsonl.gz \
  --out-file rollouts_shaped.jsonl.gz

# Curate and leak-check SFT / QAD trajectories against sealed eval locks
python3 -m pipeline.cli bsd \
  --mode curate-jsonl \
  --in-file candidates.jsonl.gz \
  --out-file curated.jsonl.gz \
  --sealed-locks sealed_eval.lock.json \
  --min-quality 2.5

# AutoRL wave gate: select checkpoint and compute next-wave LR / KL / curriculum
python3 -m pipeline.cli bsd \
  --mode meta-advise \
  --in-file wave1_summary.json wave2_summary.json
```

Environment overrides: `BSD_MODEL_DIR` (default `~/models/BSD-1.0-Flash`), `BSD_METAL_PY` (default `~/src/bs-decider-metal/python`).

---

## Stage 2: QSA LoRA Training & MLX Export

1. **Serve teacher/rollout policy with vLLM + dynamic physics context:**

```bash
bash pipeline/adapter/serve_vllm.sh /path/to/qwen4_bf16
```

2. **Collect grouped rollouts & run refusal gate (`<= 5.0%`):**

```bash
python3 -m pipeline.cli adapter rollout --mode rollout --tasks-jsonl train_tasks.jsonl ...
python3 -m pipeline.cli adapter eval-refusal --vllm-url http://127.0.0.1:8000/v1 --served-model Qwen4-35B-A3B-OBLITERATED
```

3. **Train QSA LoRA (`q_proj, k_proj, v_proj, o_proj` on attention layers) with GRPO + LoRA+:**

```bash
python3 -m pipeline.cli adapter grpo \
  --model-dir /path/to/qwen4_bf16 \
  --shards-dir /path/to/shaped_shards \
  --out-dir /path/to/peft_out \
  --max-seq-len 0
```

4. **Convert PEFT LoRA to native MLX (`adapters/mlx`):**

```bash
python3 -m pipeline.cli adapter peft-to-mlx \
  --src-dir /path/to/peft_out \
  --out-dir /path/to/mlx_adapter \
  --dtype preserve
```

---

## Stage 3: Quantization-Aware Distillation (FP8 & Pure W4A16_NVFP4)

1. **Extract passing multi-turn RL trajectories into QAD chat JSONL.GZ (leak-checked):**

```bash
python3 -m pipeline.cli qad extract \
  --input /path/to/rollouts/*.jsonl.gz \
  --sealed-locks sealed_eval.lock.json \
  --output /path/to/qad_chat.jsonl.gz
```

2. **Cache BF16 (+ optional LoRA) sparse top-128 teacher logits + tail logprob:**

```bash
python3 -m pipeline.cli qad cache-logits \
  --model-dir /path/to/qwen4_bf16 \
  --lora-dir /path/to/peft_out \
  --input /path/to/qad_chat.jsonl.gz \
  --out-dir /path/to/teacher_shards \
  --max-seq-len 0
```

3. **Run 3-Pass QAD & export:**

- **FP8 (`F8_E4M3` per-channel):**
  `python3 -m pipeline.cli qad train-fp8 --mode init-ptq ...` -> `pass3a` -> `pass3b` -> `pass3c-rollout` -> `pass3c-train` -> `bscode-splash` -> `export-fp8` (or run `python3 -m pipeline.cli qad run-fp8`).
- **Pure `W4A16_NVFP4` (`bf16_ffn_layers=[]`, `group_size=16`, tied `ws2`):**
  `python3 -m pipeline.cli qad init-nvfp4 ...` -> `train-nvfp4` (`pass3a` -> `pass3b` -> `pass3c-rollout` -> `pass3c-train` -> `bscode-splash`) -> `export-nvfp4` (or run `python3 -m pipeline.cli qad run-nvfp4`).
- **Verify tied NVFP4 `weight_scale_2` invariants before serving/upload:**

```bash
python3 -m pipeline.cli qad fused-scales /path/to/exported_nvfp4 --arch generic
```

- **Convert FP8 or NVFP4 checkpoints to native MLX:**

```bash
python3 -m pipeline.cli qad export-mlx \
  --src-dir /path/to/exported_fp8 \
  --mode fp8 \
  --out-dir /path/to/exported_fp8_mlx
```

- **Tier-1 Long-Horizon Drift Eval (`1..200+` turns):**

```bash
python3 -m pipeline.cli qad eval --mode http --student-url http://127.0.0.1:8000/v1 --dataset eval_ref.jsonl.gz --max-seq-len 0
```

---

## Stage 4: DFlash2 Speculative Drafter Distillation

Extract 5-layer hidden features (`layers 19, 23, 27, 31, 35`) and top-128 teacher logits, then train DFlash2 with acceptance-directed `accept_mal` loss:

```bash
# 1. Extract features & top-128 logits on CUDA
python3 -m pipeline.cli dflash2 train-colab \
  --mode extract \
  --model-dir /path/to/qwen4_bf16 \
  --lora-dir /path/to/peft_out \
  --input /path/to/qad_chat.jsonl.gz \
  --out-dir /path/to/dflash_data \
  --max-seq-len 0

# 2. Train DFlash2 drafter on CUDA (or `train-local` on Apple Silicon MPS)
python3 -m pipeline.cli dflash2 train-colab \
  --mode train \
  --base-dir /path/to/dflash2_base \
  --data-dir /path/to/dflash_data \
  --out-dir /path/to/dflash_out \
  --steps 400 --selector-top-k 16 --loss-mode accept_mal
```

---

## Stage 5: Consolidated 3-Repo Hugging Face Release

Follow [`pipeline/release/MODEL_CARD_TEMPLATE.md`](release/MODEL_CARD_TEMPLATE.md), verify model card rendering (zero em-dashes, exact KV math, selective `--exclude` flags, precision-specific setup), and publish any of the 3 consolidated repos (`balllvin/Qwen4-35B-FP8`, `balllvin/Qwen4-35B-NVFP4`, `balllvin/Qwen4-35B-GGUF`) with optional `adapters/peft`, `adapters/mlx`, and `dflash2`:

```bash
python3 -m pipeline.cli cards --verify-all

python3 -m pipeline.cli publish \
  --repo balllvin/Qwen4-35B-FP8 \
  --model-dir /path/to/exported_fp8 \
  --peft-dir /path/to/adapters_peft \
  --mlx-dir /path/to/adapters_mlx \
  --dflash2-dir /path/to/dflash2_final \
  --metrics-json /path/to/metrics.json
```
