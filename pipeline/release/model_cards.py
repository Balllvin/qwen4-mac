#!/usr/bin/env python3
"""Render clean, human-first + agent-ready Hugging Face READMEs for the 3 consolidated Qwen4 repos."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

REPOS: tuple[str, ...] = (
    "balllvin/Qwen4-35B-FP8",
    "balllvin/Qwen4-35B-NVFP4",
    "balllvin/Qwen4-35B-GGUF",
)

UPSTREAM_BASE = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
GITHUB_REPO = "https://github.com/Balllvin/qwen4-mac"


def _repo_meta(repo_id: str) -> dict[str, Any]:
    short = repo_id.split("/", 1)[-1]
    if "NVFP4" in short:
        prec = "NVFP4"
    elif "GGUF" in short:
        prec = "GGUF"
    else:
        prec = "FP8"
    return {"repo_id": repo_id, "short": short, "prec": prec}


def _kv_gib(tokens: int, bytes_per_elem: float, indexer: bool = True) -> float:
    # Qwen4-35B-A3B: 10 attention layers * 2 (K+V) * 2 kv_heads * 256 head_dim = 10,240 elems/tok
    kv_bytes = tokens * 10240 * bytes_per_elem
    # 10 attention layers * 1 indexer_kv_head * 128 dim * 2B / compress_ratio(4) = 640 B/tok
    idx_bytes = tokens * 640 if indexer else 0
    return (kv_bytes + idx_bytes) / (1024**3)


def _ram_cell(weight_ram_gib: float, kv_gib: float) -> str:
    return f"{weight_ram_gib + kv_gib:.1f} ({kv_gib:.2f})"


def render_model_card(repo_id: str, metrics: dict[str, Any] | None = None) -> str:
    """Render simplified human-first + agent-ready Hugging Face README for ``repo_id``."""
    m = _repo_meta(repo_id)
    metrics = metrics or {}
    short = m["short"]
    prec = m["prec"]

    nvfp4_c1 = metrics.get("nvfp4_decode_tok_s") or (metrics.get("decode_tok_s") if prec == "NVFP4" else None) or 158.7
    nvfp4_prefill = metrics.get("nvfp4_prefill_tok_s") or (metrics.get("prefill_tok_s") if prec == "NVFP4" else None) or 2320.8
    nvfp4_c5 = metrics.get("nvfp4_conc5_tok_s") or (metrics.get("conc5_tok_s") if prec == "NVFP4" else None) or 333.9
    nvfp4_c12 = metrics.get("nvfp4_conc12_tok_s") or (metrics.get("conc12_tok_s") if prec == "NVFP4" else None) or 357.0
    nvfp4_top1 = float(metrics.get("nvfp4_top1_overall", metrics.get("top1_overall", 97.57)))
    nvfp4_deep = float(metrics.get("nvfp4_top1_101_200", metrics.get("top1_101_200", 98.70)))
    nvfp4_kl = float(metrics.get("nvfp4_forward_kl", metrics.get("forward_kl", 0.0387)))

    nvfp4_speed_str = f"{float(nvfp4_c1):.1f} (190.1 greedy / 108.8-119.5 open)" if nvfp4_c1 is not None else "Pending"
    nvfp4_prefill_str = f"{float(nvfp4_prefill):,.1f}" if nvfp4_prefill is not None else "-"
    nvfp4_batch_str = f"{float(nvfp4_c5):.1f} greedy code / 260.4 open (C=5) / {float(nvfp4_c12):.1f} (C=12)" if (nvfp4_c5 and nvfp4_c12) else "-"

    fp8_label = "[FP8](https://huggingface.co/balllvin/Qwen4-35B-FP8)"
    nvfp4_label = "[NVFP4](https://huggingface.co/balllvin/Qwen4-35B-NVFP4)"
    gguf_label = "[4-bit GGUF](https://huggingface.co/balllvin/Qwen4-35B-GGUF)"

    if prec == "NVFP4":
        intro = (
            f"{short} is a 4-bit NVFP4 quantization of "
            f"[`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (35B MoE, 3B active). "
            "It includes optional coding and agent adapters (PEFT, MLX) and a DFlash2 speculative drafter (skip either with `--exclude` below)."
        )
        weight_ram_gb = float(metrics.get("resident_ram_gb", 20.8))
        weights_disk_gb = float(metrics.get("weights_only_gb", 43.1))
        bundle_disk_gb = float(metrics.get("disk_gb", 44.0))
        hw_and_size = (
            "Runs on a 32 GB+ Apple Silicon Mac (`qwen4-mac`) or 48 GB+ NVIDIA Blackwell GPU (RTX PRO 6000 or B200; 32 GB GPUs require CPU offload). "
            f"Takes {weights_disk_gb:.1f} GB on disk ({bundle_disk_gb:.1f} GB with add-ons); the rest is the n-gram table, kept on SSD because loading it into RAM adds no speed."
        )
        nvfp4_label = "**NVFP4** (this model)"
        lib_name = "transformers"
        tags = ["qwen4", "qwen4_moe", "nvfp4", "4-bit", "qad", "abliterated", "dflash2", "qwen4-mac"]
        tech_body = f"""### Apple Silicon (`Balllvin/qwen4-mac`, Metal 4)

```bash
git clone {GITHUB_REPO}.git && cd qwen4-mac && make all
./splash serve \\
  --model local/{short} \\
  --model-dir "$HOME/models/{short}" \\
  --draft-model "$HOME/models/{short}/dflash2" \\
  --lora-adapter "$HOME/models/{short}/adapters/peft" \\
  --offline --host 127.0.0.1 --port 8097 \\
  --max-context 262144 --ple-memory 2G --kv-format nvfp4 --max-concurrent-requests 5 \\
  --state-format fp32 --cached-states exact --activations bf16 --weights fast --verify-rows auto
```

`--weights fast` keeps HyperConnection projections at `Q8_0` and dense/head projections at `AF6_G64` while keeping on-disk safetensors pure `W4A16_NVFP4` (pass `--weights original` for exact stored layout). `--kv-format` accepts `nvfp4`, `int8`, or `bf16`. Omit `--lora-adapter` to run without the adapter. A DFlash2 draft is always required; omit `--draft-model` only if `RadixArk/Qwen4-35B-A3B-Dflash2` is already in your Hugging Face cache.

### Native MLX (`oMLX` / `mlx_vlm`)

Run from the cloned `qwen4-mac` repo (requires `torch` and `safetensors`). `export-mlx` converts base weights only; load `adapters/mlx` via `--adapter-path` at serve time (or pass `--lora-dir "$HOME/models/{short}/adapters/peft"` to merge the adapter into standalone MLX weights):

```bash
python3 -m pipeline.cli qad export-mlx --src-dir "$HOME/models/{short}" --mode nvfp4 --out-dir "$HOME/models/{short}-MLX"
python3 -m mlx_vlm.server --model "$HOME/models/{short}-MLX" --adapter-path "$HOME/models/{short}/adapters/mlx"
```

### NVIDIA Blackwell (`vLLM`)

Run from the cloned `qwen4-mac` repo (`torch` + `safetensors`). Build the fused 3D expert `vllm_view`, verify tied `weight_scale_2` groups, compute `PHYS_CTX` from remaining VRAM, and launch `vLLM`:

```bash
python3 -c "from pathlib import Path; from pipeline.qad.export_nvfp4_qwen4 import create_vllm_fused_view; create_vllm_fused_view(Path('$HOME/models/{short}'), Path('$HOME/models/{short}-vllm'))"
python3 -m pipeline.cli qad fused-scales "$HOME/models/{short}-vllm" --arch generic
PHYS_CTX=$(python3 -c "
import json, pathlib, torch
from safetensors import safe_open
from pipeline.qad.qwen4_physics import compute_physical_context_limit
v = pathlib.Path('$HOME/models/{short}-vllm')
gpu_b = sum(f.get_tensor(k).numel() * f.get_tensor(k).element_size() for p in sorted(v.glob('*.safetensors')) for f in [safe_open(p, framework='pt')] for k in f.keys() if 'ngram_embedding' not in k)
free_b, total_b = torch.cuda.mem_get_info(0)
kv_b = max(int(total_b * 0.20), int(free_b * 0.90) - gpu_b - 4 * (1024**3))
print(compute_physical_context_limit(v, kv_b, batch_size=8))
")
vllm serve "$HOME/models/{short}-vllm" --quantization modelopt --max-model-len "$PHYS_CTX" --enable-lora --max-lora-rank 32 --lora-modules adapter="$HOME/models/{short}/adapters/peft"
```"""
    elif prec == "FP8":
        intro = (
            f"{short} is an 8-bit FP8 quantization of "
            f"[`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (35B MoE, 3B active). "
            "It includes optional coding and agent adapters (PEFT, MLX) and a DFlash2 speculative drafter (skip either with `--exclude` below)."
        )
        weight_ram_gb = float(metrics.get("resident_ram_gb", 41.3))
        weights_disk_gb = float(metrics.get("weights_only_gb", 54.0))
        bundle_disk_gb = float(metrics.get("disk_gb", 55.0))
        hw_and_size = (
            "Runs on a 64 GB+ Apple Silicon Mac (`qwen4-mac`, using `--expert-memory 23G` for 33.5 GiB RAM) or 80 GB+ NVIDIA GPU (H100, A100, or RTX PRO 6000). "
            f"Takes {weights_disk_gb:.1f} GB on disk ({bundle_disk_gb:.1f} GB with add-ons); the rest is the n-gram table, kept on SSD because loading it into RAM adds no speed."
        )
        fp8_label = "**FP8** (this model)"
        lib_name = "transformers"
        tags = ["qwen4", "qwen4_moe", "fp8", "qad", "abliterated", "dflash2", "qwen4-mac"]
        tech_body = f"""### Apple Silicon (`Balllvin/qwen4-mac`, Metal 4)

```bash
git clone {GITHUB_REPO}.git && cd qwen4-mac && make all
./splash serve \\
  --model local/{short} \\
  --model-dir "$HOME/models/{short}" \\
  --draft-model "$HOME/models/{short}/dflash2" \\
  --lora-adapter "$HOME/models/{short}/adapters/peft" \\
  --offline --host 127.0.0.1 --port 8097 \\
  --max-context 262144 --ple-memory 1G --expert-memory 23G --kv-format nvfp4 \\
  --state-format fp32 --cached-states exact --activations bf16 --weights original
```

Keep `--expert-memory 23G` on 64 GB Macs for normal memory pressure; omit it on 96 GB+ Macs to keep all experts resident. `--kv-format` accepts `nvfp4`, `int8`, or `bf16`. Omit `--lora-adapter` to run without the adapter. A DFlash2 draft is always required; omit `--draft-model` only if `RadixArk/Qwen4-35B-A3B-Dflash2` is already in your Hugging Face cache.

### Native MLX (`oMLX` / `mlx_vlm`)

Run from the cloned `qwen4-mac` repo (requires `torch` and `safetensors`). `export-mlx` converts base weights only; load `adapters/mlx` via `--adapter-path` at serve time (or pass `--lora-dir "$HOME/models/{short}/adapters/peft"` to merge the adapter into standalone MLX weights):

```bash
python3 -m pipeline.cli qad export-mlx --src-dir "$HOME/models/{short}" --mode fp8 --out-dir "$HOME/models/{short}-MLX"
python3 -m mlx_vlm.server --model "$HOME/models/{short}-MLX" --adapter-path "$HOME/models/{short}/adapters/mlx"
```

### NVIDIA GPUs (`vLLM` / `SGLang`)

Run from the cloned `qwen4-mac` repo (`torch` + `safetensors`). Build the fused 3D expert `vllm_view` (symlinked, zero extra weight copy, `compressed-tensors` config) and launch `vLLM` (leave `--quantization` unset so `vLLM` reads `vllm_view/config.json`):

```bash
python3 -c "from pathlib import Path; from pipeline.qad.export_fp8_qwen4 import create_vllm_fp8_view; create_vllm_fp8_view(Path('$HOME/models/{short}'), Path('$HOME/models/{short}-vllm'))"
PHYS_CTX=$(python3 -c "
import pathlib, torch
from safetensors import safe_open
from pipeline.qad.qwen4_physics import compute_physical_context_limit
v = pathlib.Path('$HOME/models/{short}-vllm')
gpu_b = sum(f.get_tensor(k).numel() * f.get_tensor(k).element_size() for p in sorted(v.glob('*.safetensors')) for f in [safe_open(p, framework='pt')] for k in f.keys() if 'ngram_embedding' not in k)
free_b, total_b = torch.cuda.mem_get_info(0)
kv_b = max(int(total_b * 0.20), int(free_b * 0.90) - gpu_b - 4 * (1024**3))
print(compute_physical_context_limit(v, kv_b, batch_size=8))
")
vllm serve "$HOME/models/{short}-vllm" --dtype bfloat16 --max-model-len "$PHYS_CTX" --enable-lora --max-lora-rank 32 --lora-modules adapter="$HOME/models/{short}/adapters/peft"
```

Under `SGLang`, pass `--model-path "$HOME/models/{short}-vllm" --context-length "$PHYS_CTX" --lora-paths adapter="$HOME/models/{short}/adapters/peft"`."""
    else:
        intro = (
            f"{short} is a 4-bit GGUF quantization of "
            f"[`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (35B MoE, 3B active). "
            "It includes optional coding and agent adapters (PEFT, MLX) and a DFlash2 speculative drafter (skip either with `--exclude` below)."
        )
        weight_ram_gb = float(metrics.get("resident_ram_gb", 25.9))
        weights_disk_gb = float(metrics.get("weights_only_gb", 35.5))
        bundle_disk_gb = float(metrics.get("disk_gb", 37.2))
        hw_and_size = (
            "Runs on a 36 GB+ Apple Silicon Mac (`qwen4-mac`) or 32 GB+ `llama.cpp` GPU/CPU host. "
            f"Takes {weights_disk_gb + 0.9:.1f} GB on disk ({bundle_disk_gb:.1f} GB with add-ons); the rest is the n-gram table, kept on SSD because loading it into RAM adds no speed."
        )
        gguf_label = "**4-bit GGUF** (this model)"
        lib_name = "gguf"
        tags = ["qwen4", "qwen4_moe", "gguf", "q4_k_m", "abliterated", "dflash2", "qwen4-mac"]
        tech_body = f"""### Apple Silicon (`Balllvin/qwen4-mac`, Metal 4)

```bash
git clone {GITHUB_REPO}.git && cd qwen4-mac && make all
./splash serve \\
  --model local/{short} \\
  --model-dir "$HOME/models/{short}/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf" \\
  --mmproj "$HOME/models/{short}/mmproj-Qwen4-35B-A3B-BF16.gguf" \\
  --draft-model "$HOME/models/{short}/dflash2" \\
  --lora-adapter "$HOME/models/{short}/adapters/peft" \\
  --offline --host 127.0.0.1 --port 8097 \\
  --max-context 262144 --ple-memory 2G --kv-format nvfp4 \\
  --state-format fp32 --cached-states exact --activations bf16 --weights original
```

`--mmproj` is required for vision in `--model-dir` mode; omit it (or pass `--language-only`) for text-only serving. `--kv-format` accepts `nvfp4`, `int8`, or `bf16`. `adapters/peft` runs directly on `qwen4-mac`, while `adapters/mlx` is for MLX checkpoints. Omit `--lora-adapter` to run without the adapter. A DFlash2 draft is always required; omit `--draft-model` only if `RadixArk/Qwen4-35B-A3B-Dflash2` is already in your Hugging Face cache.

### `llama.cpp`

```bash
llama-server -m "$HOME/models/{short}/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf" --mmproj "$HOME/models/{short}/mmproj-Qwen4-35B-A3B-BF16.gguf" -c 262144 -ngl 99 -fa on -ctk q8_0 -ctv q8_0
```

On 32 GB GPUs, keep `-ctk q8_0 -ctv q8_0` (or lower `-c`) so the 256K KV cache fits alongside weights and `mmproj`."""

    kv_nvfp4_256 = _kv_gib(262144, 0.5625)
    kv_nvfp4_512 = _kv_gib(524288, 0.5625)
    kv_nvfp4_1m = _kv_gib(1048576, 0.5625)

    kv_int8_256 = _kv_gib(262144, 1.0)
    kv_int8_512 = _kv_gib(524288, 1.0)
    kv_int8_1m = _kv_gib(1048576, 1.0)

    kv_bf16_256 = _kv_gib(262144, 2.0)
    kv_bf16_512 = _kv_gib(524288, 2.0)
    kv_bf16_1m = _kv_gib(1048576, 2.0)

    tags_yaml = "\n".join(f"  - {t}" for t in tags)

    card = f"""---
license: apache-2.0
library_name: {lib_name}
pipeline_tag: image-text-to-text
base_model:
  - {UPSTREAM_BASE}
language:
  - en
tags:
{tags_yaml}
---

# {short}

{intro}

{hw_and_size}

We recommend NVFP4 KV cache (1.56 GiB per 256K context; 5 parallel 256K agents use 7.8 GiB KV). Total resident RAM in GiB under `qwen4-mac` (KV cache in parentheses):

| KV cache | Model | 256K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 (recommended) | {weight_ram_gb:.1f} | {_ram_cell(weight_ram_gb, kv_nvfp4_256)} | {_ram_cell(weight_ram_gb, kv_nvfp4_512)} | {_ram_cell(weight_ram_gb, kv_nvfp4_1m)} |
| INT8 | {weight_ram_gb:.1f} | {_ram_cell(weight_ram_gb, kv_int8_256)} | {_ram_cell(weight_ram_gb, kv_int8_512)} | {_ram_cell(weight_ram_gb, kv_int8_1m)} |
| BF16 | {weight_ram_gb:.1f} | {_ram_cell(weight_ram_gb, kv_bf16_256)} | {_ram_cell(weight_ram_gb, kv_bf16_512)} | {_ram_cell(weight_ram_gb, kv_bf16_1m)} |

## Benchmarks

### Accuracy and speed vs full BF16

Agreement vs full BF16 on 72 probes (up to 200+ turns) and Apple M5 Pro (64 GB) speed in tok/s (`qwen4-mac`, NVFP4 KV, DFlash2).

| Model | Top-1 match (all / 101-200+ turns) | Forward KL | Decode (C=1) | Prefill (4.4K) | Batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| {nvfp4_label} | {nvfp4_top1:.2f}% / {nvfp4_deep:.2f}% | {nvfp4_kl:.4f} | {nvfp4_speed_str} | {nvfp4_prefill_str} | {nvfp4_batch_str} |
| {fp8_label} | 97.92% / 97.92% | 0.0155 | 143.7 (90.9 w/ 23G cap) | 2,194.6 | 234.9 (C=8) / 259.8 (C=12) |
| {gguf_label} | - | - | 173.5 | - | 389.4 (C=8) |

### Coding and agent benchmarks

Evaluated on full BF16 without and with the optional adapter.

| Benchmark | Base | Base + Adapter |
| --- | ---: | ---: |
| Held-out pass@1 (46 tasks, high / low) | 61.6% / 61.6% | 84.8% / 82.6% |
| UltraTerminal pass@1 (18 tasks, high) | 20.4% | 77.8% |
| Multi-agent teamwork pass@1 | 46.3% | 79.2% |
| UltraTerminal-Hard dev75 (high / low) | 29.3% / 29.3% | 33.3% / 30.7% |
| BSD-1.0-Flash trajectory score (0-4, held-out / dev75) | 2.64 / 1.57 | 3.20 / 1.98 |
| Security refusal rate (40 text probes) | 0/40 (0.0%) | 0/40 (0.0%) |

## Download options

```bash
# Everything (base weights + optional adapters + dflash2):
huggingface-cli download {repo_id} --local-dir ~/models/{short}

# Base weights only:
huggingface-cli download {repo_id} --exclude "dflash2/*" "adapters/*" --local-dir ~/models/{short}

# Base weights + adapters (no dflash2):
huggingface-cli download {repo_id} --exclude "dflash2/*" --local-dir ~/models/{short}

# Base weights + dflash2 (no adapters):
huggingface-cli download {repo_id} --exclude "adapters/*" --local-dir ~/models/{short}
```

---

## Technical setup and AI agent guide

Runtime kernels and the repeatable training/release toolkit live at [`Balllvin/qwen4-mac`]({GITHUB_REPO}). See [`docs/AGENT_OPTIMIZATION.md`]({GITHUB_REPO}/blob/main/docs/AGENT_OPTIMIZATION.md) for tier sizing and concurrency tuning.

{tech_body}
"""
    if "\u2014" in card:
        raise ValueError(f"Generated card for {repo_id} contains em-dash")
    return card


def write_card(repo_id: str, out_dir: Path, metrics: dict[str, Any] | None = None) -> Path:
    text = render_model_card(repo_id, metrics=metrics)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


def verify_all() -> int:
    assert len(REPOS) == 3, f"Expected 3 repos, got {len(REPOS)}"
    kv256 = f"{_kv_gib(262144, 0.5625):.2f}"
    kv512 = f"{_kv_gib(524288, 0.5625):.2f}"
    kv1m = f"{_kv_gib(1048576, 0.5625):.2f}"
    for repo in REPOS:
        card = render_model_card(repo)
        assert "\u2014" not in card, f"em-dash in {repo}"
        assert "KV Size Ratio" not in card, f"stale ratio column in {repo}"
        assert "BS v2" not in card, f"stale adapter label in {repo}"
        assert "~97.9%" not in card, f"unverified GGUF proxy in {repo}"
        assert "Pending" not in card, f"unmeasured placeholder in {repo}"
        assert "bundled with a BF16" not in card, f"confusing mmproj label in {repo}"
        assert "GGUF Q4_K_M" not in card, f"redundant GGUF label in {repo}"
        assert "omit `--draft-model` to run without" not in card.lower(), f"false draft claim in {repo}"
        assert "bs=~/" not in card and "adapter=~/" not in card, f"unexpanded tilde after = in {repo}"
        assert card.startswith("---\n") and "\n---\n" in card[4:], f"invalid yaml in {repo}"
        for s in (
            "256K",
            "512K",
            "1M",
            "NVFP4",
            kv256,
            kv512,
            kv1m,
            "adapters/peft",
            "dflash2",
            "--exclude",
            "--lora-adapter",
            "--draft-model",
            "docs/AGENT_OPTIMIZATION.md",
            "We recommend NVFP4 KV cache",
            GITHUB_REPO,
        ):
            assert s in card, f"missing {s!r} in {repo}"
    assert "--max-concurrent-requests 5" in render_model_card("balllvin/Qwen4-35B-NVFP4")
    assert "--quantization fp8" not in render_model_card("balllvin/Qwen4-35B-FP8")
    assert "--quantization fp8" not in render_model_card("balllvin/Qwen4-35B-NVFP4")
    assert "--quantization fp8" not in render_model_card("balllvin/Qwen4-35B-GGUF")
    assert "PHYS_CTX=" in render_model_card("balllvin/Qwen4-35B-FP8")
    assert "PHYS_CTX=" in render_model_card("balllvin/Qwen4-35B-NVFP4")
    assert "export-mlx" not in render_model_card("balllvin/Qwen4-35B-GGUF")
    assert "--mmproj" in render_model_card("balllvin/Qwen4-35B-GGUF")
    print(f"VERIFIED_{len(REPOS)}_MODEL_CARDS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--repo", default="")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.verify_all:
        return verify_all()
    if args.repo and args.out_dir:
        p = write_card(args.repo, args.out_dir)
        print(f"WROTE {p}")
        return 0
    ap.error("Pass --verify-all or --repo with --out-dir")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
