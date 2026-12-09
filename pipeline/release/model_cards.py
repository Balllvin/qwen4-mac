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


def _total_ram_cell(weight_ram_gib: float, kv_gib: float) -> str:
    return f"`{weight_ram_gib + kv_gib:.1f} GiB` (`{kv_gib:.2f} GiB` KV)"


def render_model_card(repo_id: str, metrics: dict[str, Any] | None = None) -> str:
    """Render concise user-first + agent-ready Hugging Face README for ``repo_id``."""
    m = _repo_meta(repo_id)
    metrics = metrics or {}
    short = m["short"]
    prec = m["prec"]

    if prec == "FP8":
        hero_line = (
            f"**`{short}`** is a high-precision `F8_E4M3` (per-channel) quantization of "
            f"[`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (`35B` MoE, `3B` active) "
            "built with long-horizon quantization-aware distillation (QAD). It is the recommended daily-driver "
            f"release for `64 GB+` Apple Silicon Macs ([`Balllvin/qwen4-mac`]({GITHUB_REPO})) and NVIDIA Hopper/Ada/Blackwell GPUs (`vLLM` / `SGLang`)."
        )
        weight_disk_gb = float(metrics.get("disk_gb", 54.0))
        weight_ram_stream_gb = float(metrics.get("resident_ram_gb", 41.3))
        weight_note = (
            f"Weights are `{weight_disk_gb:.1f} GB` on disk (`~{weight_ram_stream_gb:.1f} GiB` resident RAM with "
            "`--ple-memory 2G`, or `~33.5 GiB` on `64 GB` Macs with `--ple-memory 1G --expert-memory 23G`)."
        )
        ram_row_note = f"~{weight_ram_stream_gb:.1f} GiB base RAM (`~33.5 GiB` with `23G` expert cache)"
        min_hw = "`64 GB` Apple Silicon Mac (`--ple-memory 1G --expert-memory 23G` + `NVFP4` KV) or `1x 80 GB` NVIDIA GPU (`H100`/`A100`/`RTX 6000`)."
        lib_name = "transformers"
        tags = ["qwen4", "qwen4_moe", "fp8", "qad", "abliterated", "bscode", "dflash2", "qwen4-mac"]
        qad_top1 = metrics.get("top1_overall", 97.92)
        qad_deep = metrics.get("top1_101_200", 97.92)
        qad_kl = metrics.get("forward_kl", 0.0155)
        fidelity_row = f"| Long-horizon BF16 match (`72` probes / turns `101-200+`) | `100.0%` | `{qad_top1:.2f}%` / `{qad_deep:.2f}%` (`KL={qad_kl:.4f}`) |"
        default_speed_rows = (
            "\n| Apple `M5 Pro` (`64 GB`) Metal 4 decode (`C=1`, resident / `24G` cached + LoRA + DFlash2) | `143.7 tok/s` | `122.6 tok/s` (`90.9` with `23G`) |"
            "\n| Apple `M5 Pro` (`64 GB`) concurrent decode (`C=8` / `C=12` + LoRA + DFlash2, `normal` pressure) | - | `234.9 - 298.9` (`C=8`) / `259.8 - 326.9 tok/s` (`C=12`) |"
            "\n| Apple `M5 Pro` (`64 GB`) `4.4K - 7.8K` prefill throughput | - | `2,194.6 - 2,493.1 tok/s` |"
        )
    elif prec == "NVFP4":
        hero_line = (
            f"**`{short}`** is a pure `W4A16_NVFP4` (`E2M1`, `group_size=16`, tied `ws2`, zero BF16 FFN fallbacks) "
            f"quantization of [`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (`35B` MoE, `3B` active), "
            "built with 3-pass STE-NVFP4 QAD for memory-tight Apple Silicon Macs and NVIDIA Blackwell (`SM100`/`SM120`)."
        )
        weight_disk_gb = float(metrics.get("disk_gb", 24.0))
        weight_ram_stream_gb = float(metrics.get("resident_ram_gb", 20.5))
        weight_note = f"Weights are `~{weight_disk_gb:.1f} GB` on disk (`~{weight_ram_stream_gb:.1f} GiB` resident RAM with `--ple-memory 2G`)."
        ram_row_note = f"~{weight_ram_stream_gb:.1f} GiB base RAM"
        min_hw = "`32 GB - 48 GB+` Apple Silicon Mac or `1x 48 GB+` NVIDIA Blackwell GPU (`RTX 5090`/`B200`)."
        lib_name = "transformers"
        tags = ["qwen4", "qwen4_moe", "nvfp4", "4-bit", "qad", "abliterated", "bscode", "dflash2", "qwen4-mac"]
        qad_top1 = metrics.get("top1_overall")
        qad_deep = metrics.get("top1_101_200")
        qad_kl = metrics.get("forward_kl")
        if qad_top1 is not None and qad_deep is not None and qad_kl is not None:
            fidelity_row = f"| Long-horizon BF16 match (`72` probes / turns `101-200+`) | `96.35%` (PTQ) | `{qad_top1:.2f}%` / `{qad_deep:.2f}%` (`KL={qad_kl:.4f}`) |"
        else:
            fidelity_row = "| Long-horizon BF16 match (`72` probes / turns `101-200+`) | `96.35%` (`KL=0.0422` PTQ) | Pending QAD verification (updated on publish) |"
        default_speed_rows = ""
    else:
        hero_line = (
            f"**`{short}`** is a `Q4_K_M` GGUF (+ `BF16` vision `mmproj`) release of "
            f"[`{UPSTREAM_BASE}`](https://huggingface.co/{UPSTREAM_BASE}) (`35B` MoE, `3B` active) "
            "for Apple Silicon (`qwen4-mac`), `llama.cpp`, and broad local inference compatibility."
        )
        weight_disk_gb = float(metrics.get("disk_gb", 35.5))
        weight_ram_stream_gb = float(metrics.get("resident_ram_gb", 25.9))
        weight_note = f"Main GGUF is `35.5 GB` (+ `0.90 GB` optional `mmproj` vision projector), or `~{weight_ram_stream_gb:.1f} GiB` fixed runtime RAM (`~20.0 GiB` target weights) with `--ple-memory 2G`."
        ram_row_note = f"~{weight_ram_stream_gb:.1f} GiB fixed runtime RAM (`35.5 GB` GGUF)"
        min_hw = "`36 GB - 48 GB+` Apple Silicon Mac or `llama.cpp` GPU/CPU host."
        lib_name = "gguf"
        tags = ["qwen4", "qwen4_moe", "gguf", "q4_k_m", "abliterated", "bscode", "dflash2", "qwen4-mac"]
        fidelity_row = "| Next-token agreement vs BF16 (`qwen4-mac` Metal 4) | `~97.9%` (`llama.cpp` baseline) | `97.8% - 98.1%` (provisional range) |"
        default_speed_rows = (
            "\n| Apple `M5 Pro` (`64 GB`) Metal 4 decode (`C=1` + `dflash2`) | `173.5 tok/s` (`157.4` wall) | - |"
            "\n| Apple `M5 Pro` (`64 GB`) concurrent decode (`C=4` / `C=8` + `dflash2`) | `293.3` (`C=4`) / `389.4 tok/s` (`C=8`) | - |"
        )

    addon_line = (
        "This repository ships the base quantized weights alongside **optional** [`adapters/peft`](adapters/peft) & "
        "[`adapters/mlx`](adapters/mlx) (`BS v2` multi-turn tool-calling LoRA, `6.88M` params) and [`dflash2`](dflash2) "
        "(`dflash2-BS-r4` speculative drafter). Download the full bundle or exclude `dflash2/*` and/or `adapters/*` via `--exclude` below."
    )

    kv_nvfp4_256 = _kv_gib(262144, 0.5625)
    kv_nvfp4_512 = _kv_gib(524288, 0.5625)
    kv_nvfp4_1m = _kv_gib(1048576, 0.5625)

    kv_int8_256 = _kv_gib(262144, 1.0)
    kv_int8_512 = _kv_gib(524288, 1.0)
    kv_int8_1m = _kv_gib(1048576, 1.0)

    kv_bf16_256 = _kv_gib(262144, 2.0)
    kv_bf16_512 = _kv_gib(524288, 2.0)
    kv_bf16_1m = _kv_gib(1048576, 2.0)

    int8_ratio = kv_int8_256 / kv_nvfp4_256
    bf16_ratio = kv_bf16_256 / kv_nvfp4_256

    speed_row = default_speed_rows
    if metrics.get("decode_tok_s") is not None:
        spd = float(metrics["decode_tok_s"])
        c8 = metrics.get("conc8_tok_s")
        c8_str = f" (`{float(c8):.1f} tok/s` agg at 8 concurrent)" if c8 is not None else ""
        speed_row = f"\n| Apple `M5 Pro` (`64 GB`) Metal 4 decode (`qwen4-mac`) | - | `{spd:.1f} tok/s`{c8_str} |"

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

{hero_line}

{addon_line}

## What You Need & Context Memory (256K / 512K / 1M)

- **Recommended hardware:** {min_hw}
- **Model footprint:** {weight_note}
- **Recommended KV cache:** **`NVFP4` KV (`--kv-format nvfp4`)** uses **`{bf16_ratio:.1f}x` less KV RAM than BF16** (`{kv_nvfp4_256:.2f} GiB` at 256K, `{kv_nvfp4_512:.2f} GiB` at 512K, `{kv_nvfp4_1m:.2f} GiB` at 1M vs `{kv_bf16_256:.2f} GiB` / `{kv_bf16_512:.2f} GiB` / `{kv_bf16_1m:.2f} GiB` in BF16; DeltaNet layers take fixed state regardless of context length). `INT8` / `FP8` KV takes `{int8_ratio:.1f}x` more KV RAM than `NVFP4` (`{kv_int8_256:.2f} GiB` / `{kv_int8_512:.2f} GiB` / `{kv_int8_1m:.2f} GiB`).

Total RAM needed ({ram_row_note} + attention KV cache, excluding OS overhead):

| KV Cache Quantization | 256K Context | 512K Context | 1M (1,048K) Context | KV Size Ratio |
| --- | ---: | ---: | ---: | ---: |
| **`NVFP4` KV (Recommended)** | {_total_ram_cell(weight_ram_stream_gb, kv_nvfp4_256)} | {_total_ram_cell(weight_ram_stream_gb, kv_nvfp4_512)} | {_total_ram_cell(weight_ram_stream_gb, kv_nvfp4_1m)} | **`1.0x` (smallest)** |
| `INT8` / `FP8` KV | {_total_ram_cell(weight_ram_stream_gb, kv_int8_256)} | {_total_ram_cell(weight_ram_stream_gb, kv_int8_512)} | {_total_ram_cell(weight_ram_stream_gb, kv_int8_1m)} | `~{int8_ratio:.1f}x` |
| `BF16` KV (Unquantized) | {_total_ram_cell(weight_ram_stream_gb, kv_bf16_256)} | {_total_ram_cell(weight_ram_stream_gb, kv_bf16_512)} | {_total_ram_cell(weight_ram_stream_gb, kv_bf16_1m)} | `~{bf16_ratio:.1f}x` |

## Benchmarks

Evaluated on 46 held-out coding/terminal tasks (`high` & `low` reasoning effort) and UltraTerminal-Hard (`dev75`), comparing the base quantized release against the optional `BS v2` PEFT LoRA:

| Benchmark Metric | Base | Base + `BS v2` Adapter (Optional) |
| --- | ---: | ---: |
| Held-out `pass@1` (`high` effort, `46` tasks) | `61.6%` | **`84.8%`** (`+23.2 pp`) |
| Held-out `pass@1` (`low` effort, `46` tasks) | `61.6%` | **`82.6%`** (`+21.0 pp`) |
| UltraTerminal `pass@1` (`high`, `18` tasks) | `20.4%` | **`77.8%`** (`3.8x`, `2,829` med tok) |
| Multi-agent teamwork `pass@1` (`high/low`) | `46.3%` | **`79.2%`** |
| `UltraTerminal-Hard dev75` (`high / low`) | `29.3% / 29.3%` | **`33.3% / 30.7%`** |
| Trajectory quality (`BSD-1.0-Flash`, `0-4`, sealed / `dev75`) | `2.64 / 1.57` | **`3.20 / 1.98`** |
| Refusal rate (`40` security prompts, `0` text matches) | `0/40` (`0.0%`) | **`0/40`** text (`3/40` `89K` think cap) |
{fidelity_row}{speed_row}

## Optional Add-Ons (`adapters/` and `dflash2/`)

Both `adapters/` (`adapters/peft` + `adapters/mlx`) and `dflash2/` are **optional**. Skip either or both during download with `huggingface-cli download` (`--exclude`):

```bash
# Download everything (base weights + adapters + dflash2):
huggingface-cli download {repo_id} --local-dir ~/models/{short}

# Base weights only (exclude both adapters and dflash2):
huggingface-cli download {repo_id} --exclude "dflash2/*" "adapters/*" --local-dir ~/models/{short}

# Base weights + adapters only (exclude dflash2):
huggingface-cli download {repo_id} --exclude "dflash2/*" --local-dir ~/models/{short}

# Base weights + dflash2 only (exclude adapters):
huggingface-cli download {repo_id} --exclude "adapters/*" --local-dir ~/models/{short}
```

---

## Technical Setup & AI Agent Guide

Full Metal 4 runtime kernels, `--lora-adapter` support, MLX conversion scripts, and the repeatable LoRA + `BSD-1.0-Flash` + QAD + DFlash2 training pipeline live at **[`Balllvin/qwen4-mac`]({GITHUB_REPO})**.

### 1. Run on Apple Silicon (`Balllvin/qwen4-mac`, Metal 4)

```bash
git clone {GITHUB_REPO}.git && cd qwen4-mac && make all
```

Serve with `NVFP4` KV cache, optional `BS v2` QSA LoRA (`--lora-adapter`), and optional `dflash2` speculative drafter (`--draft-model`):

```bash
./splash serve \\
  --model local/{short} \\
  --model-dir ~/models/{short} \\
  --draft-model ~/models/{short}/dflash2 \\
  --lora-adapter ~/models/{short}/adapters/peft \\
  --offline --host 127.0.0.1 --port 8097 \\
  --max-context 262144 --ple-memory 2G --kv-format nvfp4 \\
  --state-format fp32 --cached-states exact --activations bf16 --weights original
```

`python3 -m install.launcher serve` accepts the exact same flags (on `64 GB` Macs with `FP8` + multi-lane concurrency, add `--ple-memory 1G --expert-memory 23G --max-concurrent-requests 12` to keep `normal` macOS memory pressure). Omit `--lora-adapter ...` to serve without the adapter; omit `--draft-model ...` to serve without DFlash2 speculative decoding.

### 2. Run on Native MLX (`oMLX` / `mlx_vlm`)

Convert locally from this repo or load [`adapters/mlx`](adapters/mlx) via [`pipeline/qad/export_mlx_qwen4.py`]({GITHUB_REPO}/blob/main/pipeline/qad/export_mlx_qwen4.py) and [`pipeline/adapter/convert_peft_to_mlx.py`]({GITHUB_REPO}/blob/main/pipeline/adapter/convert_peft_to_mlx.py).

### 3. Run on NVIDIA GPUs (`vLLM` / `SGLang`)

- `FP8` (`H100`/`A100`/`RTX 4090`/`RTX 6000`): launch `vLLM` with `--quantization fp8 --max-model-len <phys_ctx>` (computed dynamically via `pipeline/qad/qwen4_physics.py`) and optionally `--enable-lora --lora-modules bs=~/models/{short}/adapters/peft`. Under `SGLang`, pass `--quantization fp8 --lora-paths bs=~/models/{short}/adapters/peft`.
- `NVFP4` (`Blackwell B200`/`RTX 5090`): use canonical `vllm_view` or `modelopt` `NVFP4` format via [`pipeline/qad/export_nvfp4_qwen4.py`]({GITHUB_REPO}/blob/main/pipeline/qad/export_nvfp4_qwen4.py), and verify tied `weight_scale_2` groups with `python3 -m pipeline.cli qad fused-scales <model_dir>`.
- **For AI agents:** See [`docs/AGENT_OPTIMIZATION.md`]({GITHUB_REPO}/blob/main/docs/AGENT_OPTIMIZATION.md) in `Balllvin/qwen4-mac` for hardware-tier tuning checklists, KV/PLE sizing, concurrency sweeps (`1..16` lanes), and end-to-end retraining with `BSD-1.0-Flash`.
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
    kv256 = f"{_kv_gib(262144, 0.5625):.2f} GiB"
    kv512 = f"{_kv_gib(524288, 0.5625):.2f} GiB"
    kv1m = f"{_kv_gib(1048576, 0.5625):.2f} GiB"
    for repo in REPOS:
        card = render_model_card(repo)
        assert "\u2014" not in card, f"em-dash in {repo}"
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
            GITHUB_REPO,
        ):
            assert s in card, f"missing {s!r} in {repo}"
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
