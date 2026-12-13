# qwen4-mac

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**Apple Silicon Metal 4 inference engine and repeatable optimization toolkit tuned for Qwen4-35B-A3B (`FP8` / `NVFP4` / `GGUF` weights, native `NVFP4` KV cache, per-request Multi-LoRA routing, native `BF16` PLE streaming, `DFlash2` speculative decoding, and `16`-lane batching).**

> **Credits:** Built on Inco AI's [`incoai/splash`](https://github.com/incoai/splash) repository (Apache-2.0). Huge thanks to Inco AI for the original Splash Metal 4 engine, DFlash 2 architecture, and Apple Silicon kernel design.

## What `qwen4-mac` Adds Over Upstream `incoai/splash`

- **Native `NVFP4` QSA KV cache (`--kv-format nvfp4`):** `E2M1` + per-16 `FP8 E4M3` KV storage with vectorized path commits, cutting attention KV RAM by `3.3x` vs `bf16` (`1.56 GiB` at 256K, `3.12 GiB` at 512K, `6.25 GiB` at 1M) and `1.7x` vs `int8`.
- **Per-request Multi-LoRA routing (`--lora-adapters` / `--lora-adapter`):** Load multiple exact `BF16` / `FP16` / `F32` PEFT QSA LoRAs (`q_proj, k_proj, v_proj, o_proj`) alongside quantized `FP8`, `NVFP4`, or `GGUF` base weights and route per request via model suffix (`:base`, `:bscode`, `:hermes`, `:sun`). Each adapter slot gets a SHA-256 cache salt that isolates RAM and persistent SSD KV/state caches, and the scheduler buckets prefill and decode lanes by adapter round-robin.
- **Native unquantized `BF16` PLE streaming:** `SafetensorsImage.cpp` streams unquantized `BF16` PLE table shards directly as `GGUF_FMT_BF1664` with `0` CPU FP8 dequantization, adding `+4.69 MiB` resident RAM under `--weights fast` with the `--ple-memory 512M` cap intact.
- **Apple M5 Pro `FP8 E4M3`, `W4A16_NVFP4`, & wide-head kernels:** Register-lean native `W4A16_NVFP4` MoE kernels (`nvfp4_moe.metal`), `--weights fast` (`Q8_0` HyperConnection + `AF6_G64` dense/head), tuned `wideMatrixFallback` (`6 * cores`) + 48-row `gguf_float` tiling, `DFlashDraft` alternate-head warmup (zero mid-serve compiles), lower SRAM GDN decode kernels (`3`/`2` TGs/core), Stream-row HyperConnection norms, and specialized on-policy/QAT `DFlash2` (`v9`).
- **`16`-lane concurrent batching (`--max-concurrent-requests 16`):** `AddressTable`-based per-lane bindings supporting up to `16` concurrent requests.
- **Standalone optimization & release toolkit ([`pipeline/`](pipeline/README.md)):** Repeatable `BSD-1.0-Flash` curation/shaping, GRPO LoRA + MLX conversion, 3-pass `FP8` / `NVFP4` QAD, `DFlash2` distillation, and 3-repo Hugging Face publishing.

## Consolidated Qwen4-35B Releases

| Release | Format | Resident RAM (SSD n-gram offload) | Target Hardware | Hugging Face |
| --- | --- | --- | --- | --- |
| **FP8** | `F8_E4M3` per-channel | 41.3 GiB (`33.5 GiB` w/ `23G` expert cache; `54.0 GB` disk) | 64 GB+ Mac / 80 GB+ NVIDIA GPU | [`balllvin/Qwen4-35B-FP8`](https://huggingface.co/balllvin/Qwen4-35B-FP8) |
| **NVFP4** | Pure `W4A16_NVFP4` (`E2M1`, `g=16`) | 20.8 GiB (`43.1 GB` weights / `44.0 GB` bundle; `97.57%` / `98.70%` deep BF16 match) | 32 GB+ Mac / 48 GB+ Blackwell GPU | [`balllvin/Qwen4-35B-NVFP4`](https://huggingface.co/balllvin/Qwen4-35B-NVFP4) |
| **GGUF** | 4-bit GGUF (`Q4_K_M`) | 25.9 GiB fixed (`36.4 GB` disk / `37.2 GB` bundle) | 36 GB+ Mac / 32 GB+ `llama.cpp` | [`balllvin/Qwen4-35B-GGUF`](https://huggingface.co/balllvin/Qwen4-35B-GGUF) |

Each repository includes optional adapters (`adapters/peft` and `adapters/mlx`) and a DFlash2 speculative drafter (`dflash2`). Download everything or exclude optional directories cleanly:

```bash
# Base weights only (exclude optional adapters and dflash2):
huggingface-cli download balllvin/Qwen4-35B-NVFP4 --exclude "dflash2/*" "adapters/*" --local-dir ~/models/Qwen4-35B-NVFP4
```

## Measured Apple M5 Pro (`64 GB`) Benchmarks

Measured end-to-end on a 20-core Apple M5 Pro (64 GB unified memory, `NVFP4` KV cache, `DFlash2` speculative decoding):

| Configuration | `C=1` Decode | `4.4K` Prefill | `C=4` Agg Wall | `C=8` Agg Wall | `C=12` Agg Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-NVFP4` + adapter (`--weights fast`, `v9` `dflash2`, `C=5`, `normal` pressure) | 190.1 greedy (`198.0` eng) / 158.7 code (`T=0.7`) / 108.8-119.5 open | 2,320.8 tok/s (`7.3K`: 2,398.9) | 273.7 code / 233.0 open | - | `C=5`: 333.9 greedy (`343.1` code `T=0.7`) / 260.4-268.2 open |
| `Qwen4-35B-NVFP4` base (no adapter, `C=5`, `normal` pressure) | 175.2 code (`185.7` eng) / 106.7 open | - | - | - | `C=5`: 318.5 code / 277.5 open |
| `Qwen4-35B-NVFP4` + adapter baseline (`--weights auto`, `orig dflash2`, `C=5`) | 137.8 code / 89.5 open | - | 241.8 code / 209.0 open | - | `C=5`: 284.5 code / 220.5 open |
| `Qwen4-35B-NVFP4` + adapter (`--ple-memory 1G --max-concurrent-requests 16`, `normal` pressure) | 123.0 tok/s warm (`169.4` peak) | 1,765.4 tok/s | 242.3 tok/s | 329.2 tok/s | 357.0 tok/s (`C=16`: 436.9) |
| `Qwen4-35B-GGUF` (`Q4_K_M` + `dflash2`, base) | 173.5 tok/s (`157.4` wall) | - | 293.3 tok/s | 389.4 tok/s | - |
| `Qwen4-35B-FP8` (resident experts, `--ple-memory 2G`, base) | 143.7 tok/s (`132.3` wall) | - | - | - | - |
| `Qwen4-35B-FP8` + adapter (`--expert-memory 23G --ple-memory 1G`, `normal` pressure) | 75.6 code (`85.0` eng) / 56.6 open (`61.9` eng) | 2,194.6 tok/s | 152.8 tok/s | 234.9 tok/s | `C=5`: 147.7 code / 137.1 open (`C=12`: 259.8) |

### Concurrent coding agents on a shared Mac

For a 64 GiB M5 Pro with other applications running, start with [the agent launch script](scripts/serve-agents.sh). It keeps 262K context, NVFP4 KV, exact FP32 cached states and the adapter. It leaves more room for macOS by limiting the engine to 32 GiB and the PLE row cache to 512 MiB. See [the concurrent serving measurements](docs/agent-serving.md) for batch widths, cold and warm behavior, and how to reproduce the test.

### Native BF16 PLE vs FP8 PLE (64-Task Hard v2 A/B)

`SafetensorsImage.cpp` streams unquantized `BF16` PLE shards directly as `GGUF_FMT_BF1664` with `0` CPU FP8 dequantization. Under `--weights fast` and `--ple-memory 512M`, switching from `FP8` PLE to native `BF16` PLE adds `+4.69 MiB` resident RAM (`25 GiB` total footprint) while keeping decode at `128.6-132.3 tok/s` with `DFlash2`.

We ran an A/B evaluation on a 64-task Hard v2 institutional suite to test whether removing PLE quantization improves hard-task accuracy:

| Metric | `FP8` PLE | Native `BF16` PLE | Delta |
| --- | ---: | ---: | ---: |
| Avg Rubric (64 tasks) | `0.6296` | `0.6319` | `+0.0023` (statistically flat) |
| Strict Pass (64 tasks) | `21/64` (`32.8%`) | `19/64` (`29.7%`) | `-2` (`+5` wins / `-7` regressions) |
| `genui_hard` rubric | - | - | `+0.090` |
| `agent_routing_hard` rubric | - | - | `+0.054` |
| `legal_coding_hard` rubric | - | - | `+0.034` |
| 64-task wall clock | `449.5s` | `541.4s` | `+20.4%` |
| Resident RAM (`--weights fast`, `--ple-memory 512M`) | baseline | `+4.69 MiB` | `25 GiB` total |
| Decode speed (`DFlash2`) | `128.6-132.3 tok/s` | `128.6-132.3 tok/s` | flat |

Native `BF16` PLE costs almost nothing in RAM and nudges rubric scores up on detail-heavy GenUI, agent routing, and legal/coding tasks. That upside does not turn into a broad strict-pass gain. Strict passes dropped by 2 (`+5` wins vs `-7` regressions), suite wall time grew by `+20.4%`, and repetition loops on hard finance and accounting prompts stayed intact. For accuracy gains on this model, harness RL LoRA adapters matter far more than PLE precision.

## Quick Start

Build `qwen4-mac` on macOS 26.4+ (Apple M3 or newer):

```bash
git clone https://github.com/Balllvin/qwen4-mac.git
cd qwen4-mac
make all
```

Serve `Qwen4-35B-NVFP4` locally with `NVFP4` KV cache, optional `--lora-adapter`, and `DFlash2` speculative decoding:

```bash
./splash serve \
  --model local/Qwen4-35B-NVFP4 \
  --model-dir ~/models/Qwen4-35B-NVFP4 \
  --draft-model ~/models/Qwen4-35B-NVFP4/dflash2 \
  --lora-adapter ~/models/Qwen4-35B-NVFP4/adapters/peft \
  --offline --host 127.0.0.1 --port 8097 \
  --max-context 262144 --ple-memory 2G --kv-format nvfp4 --max-concurrent-requests 5 \
  --state-format fp32 --cached-states exact --activations bf16 --weights fast --verify-rows auto
```

`python3 -m install.launcher serve` accepts the same flags (pass `--weights fast` for `NVFP4` speed using `Q8_0` HyperConnection + `AF6_G64` dense/head while keeping on-disk safetensors pure `W4A16_NVFP4`, or `--weights original` for exact stored layout; for `Qwen4-35B-FP8` on `64 GB` Macs with concurrency, pass `--expert-memory 23G --max-concurrent-requests 12` to maintain `normal` memory pressure). Omit `--lora-adapter` to serve base weights alone; `qwen4-mac` always requires a DFlash2 draft (omit `--draft-model` only if `RadixArk/Qwen4-35B-A3B-Dflash2` is already cached).

### Per-Request Multi-LoRA Routing

Pass `--lora-adapters` with comma-separated `name=DIR` pairs to serve multiple adapters from one base weight image:

```bash
./splash serve \
  --model local/Qwen4-35B-NVFP4 \
  --model-dir ~/models/Qwen4-35B-NVFP4 \
  --draft-model ~/models/Qwen4-35B-NVFP4/dflash2 \
  --lora-adapter ~/models/Qwen4-35B-NVFP4/adapters/peft \
  --lora-adapters bscode=~/models/Qwen4-35B-NVFP4/adapters/peft,hermes=~/models/adapters/hermes \
  --offline --host 127.0.0.1 --port 8097 \
  --max-context 262144 --ple-memory 512M --kv-format nvfp4 --max-concurrent-requests 5 \
  --state-format fp32 --cached-states exact --activations bf16 --weights fast \
  --persistent-cache --cache-dir ~/.bs/kv-cache-splash --max-cache-disk 32G
```

Select an adapter per request by appending a suffix to `"model"` in OpenAI Chat, Responses, Completions, or Anthropic Messages:

- `local/Qwen4-35B-NVFP4` uses the default adapter from `--lora-adapter` (or base weights if omitted).
- `local/Qwen4-35B-NVFP4:base` disables LoRA and runs base weights.
- `local/Qwen4-35B-NVFP4:bscode` routes to the `bscode` adapter.
- `local/Qwen4-35B-NVFP4:hermes` (or `:sun`, automatically aliased when `hermes` is configured) routes to the `hermes` adapter.

Each loaded adapter gets a 128-bit cache salt derived from its SHA-256 manifest and weights digest, so RAM prefix blocks and persistent SSD KV caches stay isolated across adapters while keeping per-user `cache_salt` isolation intact. When mixed-adapter requests arrive together, the scheduler buckets prefill and decode lanes by adapter ID and alternates across adapter buckets round-robin.

For upstream `incoai/splash` desktop builds (`Splash.dmg` / Homebrew) and non-Qwen4 models:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

Once it prints `Ready`, open <http://127.0.0.1:8097> (or `:8000` on default port) in your browser, or connect a coding agent:

```bash
./splash opencode    # or: ./splash claude / ./splash codex / ./splash hermes / ./splash pi
```

## Optimization Guides & Pipeline

- **[`docs/AGENT_OPTIMIZATION.md`](docs/AGENT_OPTIMIZATION.md):** Hardware-tier checklists, `NVFP4` KV vs `INT8`/`BF16` memory math, `--lora-adapter` / `--draft-model` / `--ple-memory` / `--weights` tuning, `1..16`-lane concurrency sweeps, MLX, and NVIDIA `vLLM`/`SGLang` setup.
- **[`pipeline/README.md`](pipeline/README.md):** End-to-end repeatable training & release toolkit (`python3 -m pipeline.cli --help`) covering `BSD-1.0-Flash`, LoRA GRPO, 3-pass FP8/NVFP4 QAD, DFlash2 distillation, and Hugging Face publishing.

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages, with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local/Qwen4-35B-FP8",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model's default. In Chat, use `"reasoning_effort": "none"` to disable it on models with a thinking switch. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Supported Model Families

`qwen4-mac` inherits full Splash support for MLX, Model Optimizer / compressed-tensors NVFP4, FP8, and GGUF checkpoints:

| Model | GGUF example | MLX / Quant example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`balllvin/Qwen4-35B-GGUF`](https://huggingface.co/balllvin/Qwen4-35B-GGUF) | [`balllvin/Qwen4-35B-FP8`](https://huggingface.co/balllvin/Qwen4-35B-FP8) / [`NVFP4`](https://huggingface.co/balllvin/Qwen4-35B-NVFP4) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

[Model formats and compatibility](docs/models.md#upstream-model-loading) ·
[Models tested on 24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

## Key Settings

`qwen4-mac` sizes memory and context automatically (Qwen4 supports up to `1,048,576` tokens when memory permits). Key `serve` flags:

| Option | Purpose |
| --- | --- |
| `--lora-adapter DIR` | Apply an exact `BF16`/`FP16`/`F32` PEFT QSA LoRA alongside `FP8`/`NVFP4`/`GGUF` weights. |
| `--lora-adapters bscode=DIR1,hermes=DIR2` | Load multiple named PEFT QSA LoRAs for per-request `:base` / `:<name>` routing (`:sun` aliases `:hermes`) with SHA-256 RAM and persistent SSD KV-cache isolation. |
| `--draft-model DIR` | Use a local `DFlash2` speculative drafter directory (e.g. `~/models/Qwen4-35B-FP8/dflash2`). |
| `--kv-format nvfp4` | Use native `NVFP4` KV cache (`3.3x` smaller than `bf16`; choices: `nvfp4`, `int8`, `bf16`). |
| `--ple-memory 2G` | Stream the PLE n-gram table from SSD via a bounded host row cache (`off` loads full table). |
| `--weights fast` | Fast runtime layout for 16-bit matrices (`Q8_0` HyperConnection + `AF6_G64` head/dense); `original` keeps exact stored layout; `auto` converts 16-bit projections to `Q8_0`. |
| `--state-format fp32` | Recurrent state precision (`fp32` default; `bf16` halves per-lane state). |
| `--cached-states exact` | Keep cached recurrent states unquantized (`int8` default). |
| `--activations bf16` | Keep activations in BF16 (default for Qwen4-35B-A3B and Inkling-2). |
| `--max-concurrent-requests 16` | Run `1` to `16` concurrent decode lanes (default: `4`). |
| `--max-memory 48G` | Cap Metal memory use. |
| `--max-context 262144` | Set maximum context length (`100K`, `256K`, `1M`). |
| `--idle-release off` | Keep model and prefix cache resident while idle (default: `10m`). |
| `--persistent-cache` | Persist SSD prefix cache across restarts (`--max-cache-disk 16G`, `0` disables). |

See [server configuration](docs/server.md#server-configuration) or run `./splash serve --help` for the full option list.

## Upstream Splash Performance Baseline

Selected SPEED-Bench coding prompts over HTTP on M5 Pro (from `incoai/splash` 1.0 / 1.4.0):

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7x) | 74 tok/s (2.0x) | 95 tok/s (1.3x) |
| Prefill · 32K prompt | 2,011 tok/s (1.3x) | 363 tok/s (1.2x) | 1,312 tok/s (1.3x) |
| Cached TTFT · 32K replay | 123 ms (6.6x) | 282 ms (7.3x) | 171 ms (212x) |
| Aggregate decode · 4 concurrent | 357 tok/s (2.0x) | 170 tok/s (3.9x) | 171 tok/s (2.4x) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## More

- [Agent Optimization Guide](docs/AGENT_OPTIMIZATION.md): Apple Silicon & NVIDIA hardware tuning.
- [Pipeline Toolkit](pipeline/README.md): repeatable RL, BSD-1.0-Flash, QAD, and DFlash2 workflows.
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Upstream Splash](https://github.com/incoai/splash): original Inco AI repository and issue tracker.
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
