# Hugging Face Model Card Template

This template defines the structure and tone for all model cards in `Balllvin/qwen4-mac` and future releases. Keep the top half short for human readers who scan only the opening and tables. Put backend commands and flags below the divider for AI agents and implementers.

## Writing rules

1. Apply `how-to-write` and `how-to-write-paragraphs` to every section.
2. Never use em-dashes (`\u2014`). Use commas, periods, or parentheses.
3. Never repeat a fact in prose that already appears in a table (keep resident model RAM in the memory table `Model` column and keep size prose focused on disk footprint and SSD offload).
4. Never use inline-header bullets (`- **Label:** ...`). Use plain prose sentences.
5. Keep technique/format acronyms (`NVFP4`, `INT8`, `BF16`, `PEFT`, `MLX`, `DFlash2`) plain text in prose and tables. Reserve backticks for CLI flags, file paths, commands, and exact quant/config IDs (`W4A16_NVFP4`, `F8_E4M3`, `Q4_K_M`, `qwen4-mac`).
6. Use sentence case for every heading (`## Download options`, `## Technical setup and AI agent guide`).
7. Use single concrete hardware minimums (`32 GB+`), never ranges (`32-48 GB+`).
8. Never version-label adapters (`v2`, `BS v2`, `r4`) in user-facing copy. Call them coding/agent adapters (`optional adapter`, `Base + Adapter`) and `DFlash2 speculative drafter`.
9. Never include a `KV Size Ratio` column in memory tables. Put `GiB` and `KV` once in the table subhead.
10. Connect disk vs RAM with one plain sentence: `the rest is the n-gram table, kept on SSD because loading it into RAM adds no speed.`
11. Keep disk math clean in the opener (`<WEIGHTS> GB on disk (<BUNDLE> GB with add-ons)`); put exact quant IDs (`Q4_K_M`, `W4A16_NVFP4`, `F8_E4M3`) and separate `mmproj` file details below `---`.
12. Never repeat reference precision (`BF16`) in both a table lead-in and column headers (`Top-1 match (all / 101-200+ turns)` in Table 1; `Base` and `Base + Adapter` in Table 2). Never put unverified cross-engine estimates in a probe column; use `-` or `Pending`.

## Structure order

1. **Title + 2-sentence intro**
   - Sentence 1: `<MODEL_ID>` is a `<BITS> <FORMAT>` quantization of `<UPSTREAM_BASE>` (`<PARAMS>`, `<ACTIVE>` active), using one plain format name (`4-bit NVFP4`, `8-bit FP8`, `4-bit GGUF`) without sub-preset IDs or `mmproj` precision clutter.
   - Sentence 2: It includes optional coding and agent adapters (PEFT, MLX) and a DFlash2 speculative drafter (skip either with `--exclude` below).
2. **Hardware and disk footprint (2 plain prose sentences, no bullets)**
   - Sentence 1: Single concrete minimum per platform with no vague qualifiers (for FP8 on 64 GB Mac, note `--expert-memory 23G` for 33.5 GiB RAM).
   - Sentence 2: Explicit disk size breakdown plus `the rest is the n-gram table, kept on SSD because loading it into RAM adds no speed.`
3. **Memory table (`| KV cache | Model | 256K | 512K | 1M |`)**
   - Subhead recommends `NVFP4` KV cache explicitly, states the multi-agent `256K` KV budget, and states units (`We recommend NVFP4 KV cache (1.56 GiB per 256K context; 5 parallel 256K agents use 7.8 GiB KV). Total resident RAM in GiB under qwen4-mac (KV cache in parentheses):`).
   - Rows: `NVFP4 (recommended)`, `INT8`, `BF16`. Note `--kv-format` in `qwen4-mac` accepts `nvfp4`, `int8`, or `bf16`.
4. **Benchmarks (2 unambiguous tables, no tautological BF16 self-row)**
   - **Table 1 (`Accuracy and speed vs full BF16`):** Lead-in states probe count and hardware/unit once (`Agreement vs full BF16 on 72 probes (up to 200+ turns) and Apple M5 Pro (64 GB) speed in tok/s (qwen4-mac, NVFP4 KV, DFlash2).`). Header: `| Model | Top-1 match (all / 101-200+ turns) | Forward KL | Decode (C=1) | Prefill (4.4K) | Batch |` with concurrency annotated per number (`(C=5)`, `(C=8)`, `(C=12)`).
   - **Table 2 (`Coding and agent benchmarks`):** Lead-in states only `Evaluated on full BF16 without and with the optional adapter.` Headers: `| Benchmark | Base | Base + Adapter |`. Keep task counts and score scales in row labels without repeating `effort` or `(BF16)`.
5. **Download options**
   - Four copy-paste `huggingface-cli download` commands (all, base only, base + adapters, base + dflash2).
6. **`---` Technical setup and AI agent guide**
   Include **only** self-contained commands for backends that work for the card's format, plus [`docs/AGENT_OPTIMIZATION.md`](../../docs/AGENT_OPTIMIZATION.md):
   - Always state `Run from the cloned qwen4-mac repo (requires torch and safetensors)` before any `python3 -m pipeline.cli ...` or `pipeline.qad...` command.
   - **Apple Silicon (`Balllvin/qwen4-mac`, Metal 4):** `--model local/<SHORT> --model-dir <PATH> ...` with `--kv-format nvfp4`, `--lora-adapter .../adapters/peft`, and `--draft-model .../dflash2`.
     - State accurately: `Omit --lora-adapter to run without the adapter. A DFlash2 draft is always required; omit --draft-model only if RadixArk/Qwen4-35B-A3B-Dflash2 is already in your Hugging Face cache.`
     - `FP8`: include `--expert-memory 23G` and note it keeps normal memory pressure on 64 GB Macs (omit on 96 GB+ Macs).
     - `GGUF`: pass `--mmproj "$HOME/models/<SHORT>/<MMPROJ>.gguf"` for vision in `--model-dir` mode (omit for text-only), and clarify `adapters/peft` runs on `qwen4-mac` while `adapters/mlx` is for MLX checkpoints.
   - **`FP8` and `NVFP4` (`MLX` + `vLLM` / `SGLang`):**
     - MLX: state `export-mlx` writes base weights only; serve `--out-dir` with runtime `--adapter-path .../adapters/mlx` (`mlx_vlm` / `oMLX`), or pass `--lora-dir .../adapters/peft` during export to merge the adapter into standalone MLX weights.
     - NVIDIA `vLLM`: define `PHYS_CTX=$(...)` directly above `vllm serve` by subtracting GPU-resident weight bytes (all `.safetensors` tensors except `ngram_embedding`, plus 4 GiB headroom) from free GPU VRAM before `compute_physical_context_limit(...)`. For `FP8` (`compressed-tensors` in `vllm_view/config.json`), omit `--quantization fp8` so vLLM reads `config.json`. For `NVFP4`, pass `--quantization modelopt` after `qad fused-scales --arch generic`.
   - **`GGUF` only:** `llama.cpp` (`llama-server -m ... --mmproj ... -c 262144 -ngl 99 -fa on -ctk q8_0 -ctv q8_0` so 256K fits 32 GB+ hosts). Never include `Native MLX` or `vLLM` / `SGLang`.
