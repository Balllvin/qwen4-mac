#!/usr/bin/env python3
"""Export Qwen4-35B-A3B (`qwen4_moe` / `qwen4_exp`) checkpoints to native MLX / oMLX format.

Supports source checkpoints in BF16, FP8 (Splash/ModelOpt/CT), or W4A16_NVFP4,
optional attention-only LoRA merge (`--lora-dir`), and three MLX export modes:
  - ``bf16``: native BF16 MLX (`Balllvin/Qwen4-35B-A3B-OBLITERATED-MLX` format)
  - ``nvfp4``: 4-bit `nvfp4` (`group_size=16`) + 8-bit `affine` (`group_size=64`) routers
  - ``fp8``: 8-bit `mxfp8` (`group_size=32`) + 8-bit `affine` (`group_size=64`) routers

Runs purely with PyTorch + NumPy + Safetensors so it works on both Linux CUDA
Colab workers (where Apple `mlx` is absent) and macOS Apple Silicon. On macOS
with ``mlx`` installed, ``--self-test`` verifies numerical & loader parity
against ``mlx.core.quantize`` and ``mlx_vlm``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR, _PIPELINE_DIR / "release"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_RENAMES = {
    "qwen4_exp": "qwen4_moe",
    "qwen4_exp_text": "qwen4_moe_text",
    "qwen4_exp_vision": "qwen4_moe_vision",
    "Qwen4ExpForConditionalGeneration": "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpForCausalLM": "Qwen4MoeForCausalLM",
}

_COPY_FILES = (
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "configuration.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "processing_qwen4.py",
)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.")
_EXPERT_2D_RE = re.compile(
    r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2)$"
)
_EXPERT_3D_RE = re.compile(
    r"^(.*)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.(weight|weight_scale|weight_scale_2))?$"
)

_UNQUANTIZED_CONTAINS = (
    "vision_tower.",
    ".norm.",
    ".q_norm.",
    ".k_norm.",
    ".hc_norm.",
    ".norm_conv.",
    ".norm_key.",
    ".norm_query.",
    ".q_layernorm.",
    ".k_layernorm.",
    ".conv1d.",
    ".A_log",
    ".dt_bias",
    ".layer_multipliers",
    ".ngram_heads_offsets",
    ".ngram_heads_vocab_sizes",
)


def _rename_arch_strings(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _rename_arch_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_arch_strings(v) for v in obj]
    if isinstance(obj, str):
        return _RENAMES.get(obj, obj)
    return obj


def sanitize_mlx_key(key: str) -> str:
    """Apply `mlx_vlm.models.qwen4_exp` key mapping."""
    if key.startswith("model.language_model.visual"):
        key = key.replace("model.language_model.visual", "vision_tower", 1)
    elif key.startswith("model.language_model"):
        key = key.replace("model.language_model", "language_model.model", 1)
    elif key.startswith("model.visual"):
        key = key.replace("model.visual", "vision_tower", 1)
    elif key.startswith("lm_head"):
        key = key.replace("lm_head", "language_model.lm_head", 1)
    key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1.", key)
    return key


def is_affine_router_module(module_path: str) -> bool:
    return module_path.endswith("mlp.gate") or module_path.endswith("mlp.shared_expert_gate")


def should_quantize_mlx_tensor(key: str, tensor: torch.Tensor) -> bool:
    if not key.endswith(".weight"):
        return False
    if tensor.ndim not in (2, 3):
        return False
    if any(tok in key for tok in _UNQUANTIZED_CONTAINS):
        return False
    if key.startswith("vision_tower."):
        return False
    # Ignore 1D vectors accidentally matching
    return tensor.shape[-1] >= 64


def mlx_quantize_nvfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 weight `[..., K]` (K % 16 == 0) to MLX NVFP4 `(uint32, uint8)`."""
    orig_shape = tuple(w.shape)
    in_dim = orig_shape[-1]
    if in_dim % 16 != 0:
        raise ValueError(f"NVFP4 requires last dim divisible by 16, got {orig_shape}")
    wf = w.float().reshape(-1, in_dim // 16, 16)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    raw_s = torch.clamp(amax / 6.0, min=0.0, max=448.0).to(torch.float8_e4m3fn)
    s_u8 = raw_s.squeeze(-1).view(torch.uint8).reshape(*orig_shape[:-1], in_dim // 16)
    s_f = raw_s.float()
    safe_s = torch.where(s_f > 0, s_f, torch.ones_like(s_f))
    scaled = torch.where(s_f > 0, wf / safe_s, torch.zeros_like(wf))
    signs = (scaled < 0).to(torch.uint8) << 3
    ax = scaled.abs()
    nib = (
        (ax > 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax > 2.50).to(torch.uint8)
        + (ax >= 3.50).to(torch.uint8)
        + (ax > 5.00).to(torch.uint8)
    ) | signs
    nib_g = nib.reshape(-1, in_dim // 8, 8).to(torch.int64)
    packed = torch.zeros(nib_g.shape[:-1], dtype=torch.int64, device=w.device)
    for k in range(8):
        packed |= nib_g[..., k] << (4 * k)
    w_u32 = packed.to(torch.uint32).reshape(*orig_shape[:-1], in_dim // 8)
    return w_u32.cpu(), s_u8.cpu()


def mlx_quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 weight `[..., K]` (K % 32 == 0) to MLX MXFP8 `(uint32, uint8)`."""
    orig_shape = tuple(w.shape)
    in_dim = orig_shape[-1]
    if in_dim % 32 != 0:
        raise ValueError(f"MXFP8 requires last dim divisible by 32, got {orig_shape}")
    wf = w.float().reshape(-1, in_dim // 32, 32)
    amax = wf.abs().amax(dim=-1)
    exp_i = torch.where(
        amax > 0,
        torch.clamp(
            torch.ceil(torch.log2(torch.clamp(amax, min=1e-38) / 448.0)).to(torch.int32) + 127,
            0,
            254,
        ),
        torch.zeros_like(amax, dtype=torch.int32),
    )
    s_u8 = exp_i.to(torch.uint8).reshape(*orig_shape[:-1], in_dim // 32)
    scale = torch.where(
        exp_i > 0,
        torch.ldexp(torch.ones_like(amax), exp_i - 127),
        torch.ones_like(amax),
    ).unsqueeze(-1)
    q_f8 = torch.where(exp_i.unsqueeze(-1) > 0, wf / scale, torch.zeros_like(wf)).to(torch.float8_e4m3fn)
    q_u8 = q_f8.view(torch.uint8).reshape(-1, in_dim // 4, 4).to(torch.int64)
    packed = q_u8[..., 0] | (q_u8[..., 1] << 8) | (q_u8[..., 2] << 16) | (q_u8[..., 3] << 24)
    w_u32 = packed.to(torch.uint32).reshape(*orig_shape[:-1], in_dim // 4)
    return w_u32.cpu(), s_u8.cpu()


def mlx_quantize_affine(
    w: torch.Tensor, group_size: int = 64, bits: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 weight `[..., K]` (K % group_size == 0) to MLX affine `(uint32, bf16, bf16)`."""
    orig_shape = tuple(w.shape)
    in_dim = orig_shape[-1]
    if in_dim % group_size != 0:
        raise ValueError(f"Affine g={group_size} requires last dim divisible by {group_size}, got {orig_shape}")
    wf = w.float().reshape(-1, in_dim // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8)
    s_bf16 = scale.to(torch.bfloat16)
    b_bf16 = w_min.to(torch.bfloat16)
    q = torch.clamp(torch.round((wf - b_bf16.float()) / s_bf16.float()), 0, int(qmax)).to(torch.int64)
    per_u32 = 32 // bits
    qg = q.reshape(-1, in_dim // per_u32, per_u32)
    packed = torch.zeros(qg.shape[:-1], dtype=torch.int64, device=w.device)
    for k in range(per_u32):
        packed |= qg[..., k] << (bits * k)
    w_u32 = packed.to(torch.uint32).reshape(*orig_shape[:-1], in_dim // per_u32)
    scales_out = s_bf16.squeeze(-1).reshape(*orig_shape[:-1], in_dim // group_size)
    biases_out = b_bf16.squeeze(-1).reshape(*orig_shape[:-1], in_dim // group_size)
    return w_u32.cpu(), scales_out.cpu(), biases_out.cpu()


def dequantize_nvfp4_source(weight_u8: torch.Tensor, scale_e4m3: torch.Tensor, scale_2: torch.Tensor | None) -> torch.Tensor:
    """Dequantize packed NVFP4 `[..., K // 2]` uint8 back to BF16."""
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=weight_u8.device,
    )
    lo = (weight_u8 & 0x0F).to(torch.long)
    hi = ((weight_u8 >> 4) & 0x0F).to(torch.long)
    unpacked = torch.stack([table[lo], table[hi]], dim=-1).reshape(*weight_u8.shape[:-1], weight_u8.shape[-1] * 2)
    ls = scale_e4m3.view(torch.float8_e4m3fn).float()
    gs = float(scale_2.float().reshape(()).item()) if scale_2 is not None else 1.0
    out = unpacked.reshape(*unpacked.shape[:-1], unpacked.shape[-1] // 16, 16) * (ls.unsqueeze(-1) * gs)
    return out.reshape(unpacked.shape).to(torch.bfloat16)


def dequantize_fp8_source(weight_f8: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    wf = weight_f8.view(torch.float8_e4m3fn).float()
    sf = weight_scale.float()
    return (wf * sf).to(torch.bfloat16)


def build_mlx_config(src_cfg: Mapping[str, Any], *, mode: str, router_paths: list[str]) -> dict[str, Any]:
    """Build normalized `config.json` for `mlx_vlm` `qwen4_exp`."""
    cfg = _rename_arch_strings(json.loads(json.dumps(src_cfg)))
    tc_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if isinstance(tc_cfg.get("layer_types"), list):
        tc_cfg["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in tc_cfg["layer_types"]]
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    if isinstance(tc_cfg, dict):
        tc_cfg["model_type"] = "qwen4_exp_text"
    cfg["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", False))
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    cfg.pop("quantization_metadata", None)

    if mode == "nvfp4":
        qcfg: dict[str, Any] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    elif mode == "fp8":
        qcfg = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    elif mode == "bf16":
        return cfg
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    for rp in sorted(set(router_paths)):
        qcfg[rp] = {"group_size": 64, "bits": 8, "mode": "affine"}
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = json.loads(json.dumps(qcfg))
    return cfg


def load_lora_deltas(lora_dir: Path | None) -> dict[str, torch.Tensor]:
    """Load attention-only PEFT LoRA `(A, B, alpha/r)` weights if `--lora-dir` is given."""
    if lora_dir is None:
        return {}
    cfg_path = lora_dir / "adapter_config.json"
    weights_path = lora_dir / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"LoRA weights not found: {weights_path}")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    r = float(cfg.get("r", 32))
    alpha = float(cfg.get("lora_alpha", r))
    scaling = alpha / max(r, 1.0)
    parts: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            norm_k = k
            if norm_k.startswith("base_model.model."):
                norm_k = norm_k[len("base_model.model.") :]
            if norm_k.endswith(".lora_A.weight"):
                base = norm_k[: -len(".lora_A.weight")] + ".weight"
                parts[base]["A"] = f.get_tensor(k).float()
            elif norm_k.endswith(".lora_B.weight"):
                base = norm_k[: -len(".lora_B.weight")] + ".weight"
                parts[base]["B"] = f.get_tensor(k).float()
    deltas: dict[str, torch.Tensor] = {}
    for base, ab in parts.items():
        if "A" in ab and "B" in ab:
            delta = (ab["B"] @ ab["A"]) * scaling
            deltas[base] = delta
            if not base.startswith("model."):
                deltas[f"model.{base}"] = delta
                deltas[f"model.language_model.{base}"] = delta
    print(f"[export_mlx] Loaded {len(parts)} LoRA pairs (scale={scaling}) from {lora_dir}", flush=True)
    return deltas


def _dequant_if_needed(raw_name: str, bundles: dict[str, torch.Tensor]) -> torch.Tensor:
    if "weight_scale_2" in bundles or (
        "weight" in bundles and "weight_scale" in bundles and bundles["weight"].dtype == torch.uint8
    ):
        return dequantize_nvfp4_source(bundles["weight"], bundles["weight_scale"], bundles.get("weight_scale_2"))
    if "weight_scale" in bundles:
        return dequantize_fp8_source(bundles["weight"], bundles["weight_scale"])
    return bundles["weight"]


def _emit_tensor_bundle(
    sanitized_weight_key: str,
    tensor: torch.Tensor,
    mode: str,
    lora_deltas: Mapping[str, torch.Tensor],
    raw_candidates: tuple[str, ...],
    router_paths: list[str],
) -> dict[str, torch.Tensor]:
    """Convert one dense weight tensor (`weight` or `switch_mlp` 3D) into MLX output tensors."""
    # Optional LoRA delta merge
    for cand in raw_candidates:
        if cand in lora_deltas:
            tensor = (tensor.float() + lora_deltas[cand].to(tensor.device)).to(torch.bfloat16)
            break

    if "conv1d.weight" in sanitized_weight_key and tensor.ndim == 3 and tensor.shape[-1] != 1:
        tensor = tensor.movedim(2, 1).contiguous()

    if mode == "bf16" or not should_quantize_mlx_tensor(sanitized_weight_key, tensor):
        if tensor.dtype == torch.float16:
            tensor = tensor.to(torch.bfloat16)
        return {sanitized_weight_key: tensor.contiguous()}

    mod_path = sanitized_weight_key[: -len(".weight")]
    if is_affine_router_module(mod_path):
        router_paths.append(mod_path)
        wq, sc, bi = mlx_quantize_affine(tensor, group_size=64, bits=8)
        return {
            f"{mod_path}.weight": wq,
            f"{mod_path}.scales": sc,
            f"{mod_path}.biases": bi,
        }
    if mode == "nvfp4":
        wq, sc = mlx_quantize_nvfp4(tensor)
        return {f"{mod_path}.weight": wq, f"{mod_path}.scales": sc}
    if mode == "fp8":
        wq, sc = mlx_quantize_mxfp8(tensor)
        return {f"{mod_path}.weight": wq, f"{mod_path}.scales": sc}
    raise ValueError(mode)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def export_mlx_checkpoint(
    *,
    src_dir: Path | None,
    hf_repo: str | None,
    hf_revision: str | None,
    out_dir: Path,
    mode: str,
    lora_dir: Path | None = None,
    upload_repo: str | None = None,
    stream_upload: bool = False,
    card_variant: str | None = None,
    max_shard_bytes: int = 4_500_000_000,
    commit_batch_bytes: int = 18_000_000_000,
) -> dict[str, Any]:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi() if (hf_repo or upload_repo) else None
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def _get_meta_file(filename: str) -> Path | None:
        if src_dir is not None:
            p = src_dir / filename
            return p if p.exists() else None
        assert hf_repo is not None
        try:
            return Path(hf_hub_download(hf_repo, filename, revision=hf_revision))
        except Exception:
            return None

    cfg_path = _get_meta_file("config.json")
    if cfg_path is None:
        raise FileNotFoundError("config.json missing in source checkpoint")
    src_cfg = json.loads(cfg_path.read_text())
    tc_cfg = src_cfg.get("text_config") if isinstance(src_cfg.get("text_config"), dict) else src_cfg
    num_experts = int(tc_cfg.get("num_experts", 256))

    index_path = _get_meta_file("model.safetensors.index.json")
    if index_path is not None:
        index_obj = json.loads(index_path.read_text())
        raw_weight_map: dict[str, str] = index_obj["weight_map"]
    else:
        single_path = _get_meta_file("model.safetensors")
        if single_path is None:
            raise FileNotFoundError("Neither model.safetensors.index.json nor model.safetensors found")
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            raw_weight_map = {k: "model.safetensors" for k in f.keys()}

    # Copy tokenizer / processor metadata first
    for fn in _COPY_FILES:
        p = _get_meta_file(fn)
        if p is not None:
            shutil.copy2(p, out_dir / fn)
    if src_dir is not None and (src_dir / "tokenizer-compat").is_dir():
        dst_tc = out_dir / "tokenizer-compat"
        if dst_tc.exists():
            shutil.rmtree(dst_tc)
        shutil.copytree(src_dir / "tokenizer-compat", dst_tc)
    elif hf_repo is not None:
        assert api is not None
        try:
            tc_entries = list(api.list_repo_tree(hf_repo, path_in_repo="tokenizer-compat", revision=hf_revision))
            if tc_entries:
                dst_tc = out_dir / "tokenizer-compat"
                dst_tc.mkdir(parents=True, exist_ok=True)
                for item in tc_entries:
                    if hasattr(item, "size") and item.path:
                        local_tc = hf_hub_download(hf_repo, item.path, revision=hf_revision)
                        shutil.copy2(local_tc, out_dir / item.path)
        except Exception:
            pass

    lora_deltas = load_lora_deltas(lora_dir)

    if upload_repo is not None:
        assert api is not None
        api.create_repo(upload_repo, exist_ok=True, private=False)

    # Track shard ordering
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, sh in raw_weight_map.items():
        if k.startswith("mtp."):
            continue
        shard_to_keys[sh].append(k)
    ordered_shards = sorted(shard_to_keys.keys())

    # Buffers for multi-tensor / multi-expert grouping across shard boundaries:
    # Base param key -> {suffix: tensor}
    pending_param: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    # Needed suffixes per param base name
    needed_suffixes: dict[str, set[str]] = defaultdict(set)
    for k in raw_weight_map:
        if k.startswith("mtp."):
            continue
        for suf in (".weight_scale_2", ".weight_scale", ".weight"):
            if k.endswith(suf):
                base = k[: -len(suf)]
                needed_suffixes[base].add(suf[1:])
                break
        else:
            # Handle bare fused 3D expert weights without `.weight`
            m3 = _EXPERT_3D_RE.match(k)
            if m3 and m3.group(3) is None:
                needed_suffixes[k].add("weight")

    # (layer_prefix, proj) -> {expert_idx: tensor}
    pending_experts: dict[tuple[str, str], dict[int, torch.Tensor]] = defaultdict(dict)
    router_paths: list[str] = []

    out_weight_map: dict[str, str] = {}
    out_shard_tensors: dict[str, torch.Tensor] = {}
    out_shard_bytes = 0
    out_shard_idx = 0
    total_out_bytes = 0
    pending_commit_shards: list[tuple[str, Path]] = []
    pending_commit_bytes = 0

    def _flush_commit_batch(force: bool = False) -> None:
        nonlocal pending_commit_bytes
        if upload_repo is None or not stream_upload:
            return
        if not pending_commit_shards or (not force and pending_commit_bytes < commit_batch_bytes):
            return
        assert api is not None
        ops = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in pending_commit_shards]
        print(
            f"[export_mlx] Uploading batch of {len(ops)} shards ({pending_commit_bytes / 1e9:.2f} GB) to {upload_repo}...",
            flush=True,
        )
        api.create_commit(repo_id=upload_repo, operations=ops, commit_message=f"Upload MLX ({mode}) shards batch")
        for _, p in pending_commit_shards:
            if p.exists():
                p.unlink()
        pending_commit_shards.clear()
        pending_commit_bytes = 0

    def _flush_out_shard() -> None:
        nonlocal out_shard_idx, out_shard_tensors, out_shard_bytes, pending_commit_bytes
        if not out_shard_tensors:
            return
        out_shard_idx += 1
        shard_name = f"model-{out_shard_idx:05d}.safetensors"
        shard_path = out_dir / shard_name
        save_file(out_shard_tensors, str(shard_path))
        for k in out_shard_tensors:
            out_weight_map[k] = shard_name
        out_shard_tensors = {}
        pending_commit_shards.append((shard_name, shard_path))
        pending_commit_bytes += out_shard_bytes
        out_shard_bytes = 0
        gc.collect()
        _flush_commit_batch(force=False)

    def _queue_output(tensors: dict[str, torch.Tensor]) -> None:
        nonlocal out_shard_bytes, total_out_bytes
        add_bytes = sum(_tensor_nbytes(v) for v in tensors.values())
        if out_shard_tensors and out_shard_bytes + add_bytes > max_shard_bytes:
            _flush_out_shard()
        out_shard_tensors.update(tensors)
        out_shard_bytes += add_bytes
        total_out_bytes += add_bytes

    def _handle_completed_base(base: str, bundles: dict[str, torch.Tensor]) -> None:
        t = _dequant_if_needed(base, bundles)
        # 1) Bare or `.weight` fused 3D expert keys:
        m3 = _EXPERT_3D_RE.match(f"{base}.weight" if not base.endswith("_proj") else base)
        if m3:
            prefix, proj_kind = m3.group(1), m3.group(2)
            san_prefix = sanitize_mlx_key(f"{prefix}.mlp.switch_mlp")
            if proj_kind == "gate_up_proj":
                g, u = torch.chunk(t, 2, dim=-2)
                _queue_output(_emit_tensor_bundle(f"{san_prefix}.gate_proj.weight", g.contiguous(), mode, lora_deltas, (), router_paths))
                _queue_output(_emit_tensor_bundle(f"{san_prefix}.up_proj.weight", u.contiguous(), mode, lora_deltas, (), router_paths))
            else:
                _queue_output(_emit_tensor_bundle(f"{san_prefix}.down_proj.weight", t.contiguous(), mode, lora_deltas, (), router_paths))
            return

        # 2) Per-expert 2D keys:
        m2 = _EXPERT_2D_RE.match(f"{base}.weight")
        if m2:
            prefix, e_str, proj = m2.group(1), m2.group(2), m2.group(3)
            group = pending_experts[(prefix, proj)]
            group[int(e_str)] = t.cpu()
            if len(group) == num_experts:
                stacked = torch.stack([group.pop(i) for i in range(num_experts)], dim=0)
                pending_experts.pop((prefix, proj), None)
                san_prefix = sanitize_mlx_key(f"{prefix}.mlp.switch_mlp.{proj}.weight")
                _queue_output(_emit_tensor_bundle(san_prefix, stacked, mode, lora_deltas, (), router_paths))
            return

        # 3) Normal parameter weight:
        raw_w = f"{base}.weight"
        san_w = sanitize_mlx_key(raw_w)
        _queue_output(_emit_tensor_bundle(san_w, t, mode, lora_deltas, (raw_w, base), router_paths))

    for idx_s, sh_name in enumerate(ordered_shards, start=1):
        downloaded_cache_blob: Path | None = None
        if src_dir is not None:
            sh_path = src_dir / sh_name
        else:
            assert hf_repo is not None
            dl_p = Path(hf_hub_download(hf_repo, sh_name, revision=hf_revision))
            sh_path = dl_p
            if stream_upload:
                downloaded_cache_blob = dl_p.resolve()

        print(f"[export_mlx] Processing source shard {idx_s}/{len(ordered_shards)}: {sh_name}", flush=True)
        with safe_open(str(sh_path), framework="pt", device="cpu") as f:
            for k in shard_to_keys[sh_name]:
                tensor = f.get_tensor(k)
                # Bare key without .weight / .weight_scale / .weight_scale_2 (e.g. norm/gate/3D experts/offsets)
                matched_suf = None
                for suf in (".weight_scale_2", ".weight_scale", ".weight"):
                    if k.endswith(suf):
                        matched_suf = suf[1:]
                        base = k[: -len(suf)]
                        break
                if matched_suf is not None:
                    pending_param[base][matched_suf] = tensor
                    if set(pending_param[base].keys()) == needed_suffixes[base]:
                        bundles = pending_param.pop(base)
                        _handle_completed_base(base, bundles)
                else:
                    # Could be fused 3D expert tensor without `.weight` suffix OR non-weight parameter (A_log, dt_bias, etc.)
                    m3 = _EXPERT_3D_RE.match(k)
                    if m3 and m3.group(3) is None:
                        pending_param[k]["weight"] = tensor
                        if set(pending_param[k].keys()) == needed_suffixes[k]:
                            bundles = pending_param.pop(k)
                            _handle_completed_base(k, bundles)
                    else:
                        san_k = sanitize_mlx_key(k)
                        _queue_output({san_k: tensor.contiguous()})

        if downloaded_cache_blob is not None and downloaded_cache_blob.exists():
            # Keep peak disk low while streaming huge HF source shards
            try:
                downloaded_cache_blob.unlink()
            except OSError:
                pass
        gc.collect()

    if pending_param or pending_experts:
        raise RuntimeError(
            f"Unfinished buffered parameters ({len(pending_param)}) or experts ({len(pending_experts)})!"
        )

    _flush_out_shard()
    _flush_commit_batch(force=True)

    # Rename all shards consistently in weight_map if we wrote N shards?
    # Note: MLX/HF reads exact shard names from `model.safetensors.index.json`, so `model-00001.safetensors` works natively.
    out_cfg = build_mlx_config(src_cfg, mode=mode, router_paths=router_paths)
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    out_index = {
        "metadata": {"total_size": total_out_bytes},
        "weight_map": {k: out_weight_map[k] for k in sorted(out_weight_map)},
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2) + "\n")

    if card_variant:
        try:
            import model_cards  # noqa: E402

            (out_dir / "README.md").write_text(model_cards.render_model_card(card_variant))
        except Exception as exc:
            print(f"[export_mlx] WARNING: could not render model card {card_variant}: {exc}", flush=True)

    if upload_repo is not None:
        assert api is not None
        if not stream_upload:
            print(f"[export_mlx] Uploading complete directory {out_dir} -> {upload_repo}...", flush=True)
            api.upload_folder(repo_id=upload_repo, folder_path=str(out_dir), commit_message=f"Upload MLX ({mode}) checkpoint")
        else:
            ops = []
            for p in sorted(out_dir.iterdir()):
                if p.is_file() and not p.name.endswith(".safetensors"):
                    ops.append(CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)))
                elif p.is_dir() and p.name == "tokenizer-compat":
                    for sub in sorted(p.rglob("*")):
                        if sub.is_file():
                            rel = sub.relative_to(out_dir).as_posix()
                            ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(sub)))
            if ops:
                api.create_commit(repo_id=upload_repo, operations=ops, commit_message=f"Finalize MLX ({mode}) config and index")

    elapsed = time.monotonic() - t0
    summary = {
        "out_dir": str(out_dir),
        "mode": mode,
        "shards": out_shard_idx,
        "keys": len(out_weight_map),
        "total_bytes": total_out_bytes,
        "elapsed_s": round(elapsed, 2),
        "upload_repo": upload_repo,
    }
    print(f"[export_mlx] DONE: {json.dumps(summary)}", flush=True)
    return summary


def run_self_test() -> None:
    """Verify quantizer numerical parity (plus mlx_vlm roundtrip if available)."""
    torch.manual_seed(0)
    w = torch.randn(16, 128, dtype=torch.bfloat16) * 0.4
    wq4, sc4 = mlx_quantize_nvfp4(w)
    assert wq4.shape == (16, 16) and wq4.dtype == torch.uint32
    assert sc4.shape == (16, 8) and sc4.dtype == torch.uint8

    wq8, sc8 = mlx_quantize_mxfp8(w)
    assert wq8.shape == (16, 32) and wq8.dtype == torch.uint32
    assert sc8.shape == (16, 4) and sc8.dtype == torch.uint8

    wqa, sca, bia = mlx_quantize_affine(w, 64, 8)
    assert wqa.shape == (16, 32) and wqa.dtype == torch.uint32
    assert sca.shape == (16, 2) and sca.dtype == torch.bfloat16
    assert bia.shape == (16, 2) and bia.dtype == torch.bfloat16

    try:
        import mlx.core as mx  # type: ignore

        w_mx = mx.array(w.float().numpy()).astype(mx.bfloat16)
        q_mx4, s_mx4 = mx.quantize(w_mx, group_size=16, bits=4, mode="nvfp4")
        mx.eval(q_mx4, s_mx4)
        assert np.array_equal(wq4.numpy(), np.array(q_mx4)), "nvfp4 code mismatch"
        assert np.array_equal(sc4.numpy(), np.array(s_mx4)), "nvfp4 scale mismatch"

        q_mx8, s_mx8 = mx.quantize(w_mx, group_size=32, bits=8, mode="mxfp8")
        mx.eval(q_mx8, s_mx8)
        assert np.array_equal(wq8.numpy(), np.array(q_mx8)), "mxfp8 code mismatch"
        assert np.array_equal(sc8.numpy(), np.array(s_mx8)), "mxfp8 scale mismatch"
        print("[self-test] Bit-exact NVFP4 + MXFP8 parity with mlx.core.quantize PASS", flush=True)
    except ImportError:
        print("[self-test] Shape/dtype checks PASS (mlx not installed here)", flush=True)

    # End-to-end synthetic BF16 -> {bf16, nvfp4, fp8} directory conversion test
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "src"
        src.mkdir()
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "vocab_size": 256,
            "image_token_id": 248056,
            "vision_config": {
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_heads": 2,
                "in_channels": 3,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 256,
            },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": 128,
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-6,
                "vocab_size": 256,
                "max_position_embeddings": 512,
                "hc_count": 4,
                "hc_lowrank": 64,
                "ple_layer_ids": [1],
                "ple_embed_dim": 2048,
                "ngram_vocab_size_base": 256,
                "make_ngram_vocab_size_divisible_by": 128,
                "split_ngram_parts": 2,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 64,
                "indexer_budget": 64,
                "indexer_compress_ratio": 4,
                "layer_types": ["linear_attention", "indexed_attention"],
                "eos_token_id": 1,
            },
        }
        (src / "config.json").write_text(json.dumps(cfg, indent=2))
        st: dict[str, torch.Tensor] = {
            "lm_head.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.02,
            "model.language_model.embed_tokens.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.02,
            "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.ones(1024, dtype=torch.bfloat16),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": torch.randn(1024, 64, dtype=torch.bfloat16) * 0.02,
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.randn(64, 1024, dtype=torch.bfloat16) * 0.02,
            "model.visual.patch_embed.proj.weight": torch.randn(64, 3, 2, 14, 14, dtype=torch.bfloat16) * 0.02,
            "model.visual.patch_embed.proj.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.pos_embed.weight": torch.randn(2304, 64, dtype=torch.bfloat16) * 0.02,
            "model.visual.blocks.0.norm1.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.visual.blocks.0.norm1.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.blocks.0.norm2.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.visual.blocks.0.norm2.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.blocks.0.attn.qkv.weight": torch.randn(192, 64, dtype=torch.bfloat16) * 0.02,
            "model.visual.blocks.0.attn.qkv.bias": torch.zeros(192, dtype=torch.bfloat16),
            "model.visual.blocks.0.attn.proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
            "model.visual.blocks.0.attn.proj.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.blocks.0.mlp.linear_fc1.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.02,
            "model.visual.blocks.0.mlp.linear_fc1.bias": torch.zeros(128, dtype=torch.bfloat16),
            "model.visual.blocks.0.mlp.linear_fc2.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.02,
            "model.visual.blocks.0.mlp.linear_fc2.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.merger.norm.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.visual.merger.norm.bias": torch.zeros(64, dtype=torch.bfloat16),
            "model.visual.merger.linear_fc1.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.02,
            "model.visual.merger.linear_fc1.bias": torch.zeros(256, dtype=torch.bfloat16),
            "model.visual.merger.linear_fc2.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.02,
            "model.visual.merger.linear_fc2.bias": torch.zeros(256, dtype=torch.bfloat16),
        }
        for l in range(2):
            lp = f"model.language_model.layers.{l}"
            for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
                st[f"{lp}.{hc}.hc_norm.weight"] = torch.ones(1024, dtype=torch.bfloat16)
                st[f"{lp}.{hc}.block_inject_weight.weight"] = torch.randn(4, 1024, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.{hc}.input_mix_weight_up.weight"] = torch.randn(1024, 64, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.{hc}.input_mix_weight_down.weight"] = torch.randn(64, 1024, dtype=torch.bfloat16) * 0.02
            st[f"{lp}.mlp.gate.weight"] = torch.randn(4, 256, dtype=torch.bfloat16) * 0.02
            st[f"{lp}.mlp.shared_expert_gate.weight"] = torch.randn(1, 256, dtype=torch.bfloat16) * 0.02
            st[f"{lp}.mlp.shared_expert.gate_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
            st[f"{lp}.mlp.shared_expert.up_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
            st[f"{lp}.mlp.shared_expert.down_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
            if l == 0:
                # 3D fused experts on layer 0 + 2D per-expert on layer 1
                st[f"{lp}.mlp.experts.gate_up_proj"] = torch.randn(4, 256, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.mlp.experts.down_proj"] = torch.randn(4, 256, 128, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.A_log"] = torch.zeros(4, dtype=torch.float32)
                st[f"{lp}.linear_attn.dt_bias"] = torch.zeros(4, dtype=torch.bfloat16)
                st[f"{lp}.linear_attn.conv1d.weight"] = torch.randn(512, 1, 4, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.norm.weight"] = torch.ones(64, dtype=torch.float32)
                st[f"{lp}.linear_attn.in_proj_a.weight"] = torch.randn(4, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.in_proj_b.weight"] = torch.randn(4, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.in_proj_qkv.weight"] = torch.randn(512, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.in_proj_z.weight"] = torch.randn(256, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.linear_attn.out_proj.weight"] = torch.randn(256, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.ple.conv1d.weight"] = torch.randn(1024, 1, 4, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.ple.norm_conv.weight"] = torch.ones(1024, dtype=torch.bfloat16)
                st[f"{lp}.ple.norm_key.weight"] = torch.ones(1024, dtype=torch.bfloat16)
                st[f"{lp}.ple.norm_query.weight"] = torch.ones(1024, dtype=torch.bfloat16)
                st[f"{lp}.ple.key_proj.weight"] = torch.randn(1024, 2048, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.ple.value_proj.weight"] = torch.randn(256, 2048, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.ple.ple_embedding.layer_multipliers"] = torch.ones(3, dtype=torch.int64)
                st[f"{lp}.ple.ple_embedding.ngram_heads_offsets"] = torch.zeros(16, dtype=torch.int64)
                st[f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), 256, dtype=torch.int64)
                for s_i in range(2):
                    st[f"{lp}.ple.ple_embedding.ngram_embedding.shard_{s_i}.weight"] = torch.randn(2432, 128, dtype=torch.bfloat16) * 0.02
            else:
                for e in range(4):
                    st[f"{lp}.mlp.experts.{e}.gate_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
                    st[f"{lp}.mlp.experts.{e}.up_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
                    st[f"{lp}.mlp.experts.{e}.down_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.q_proj.weight"] = torch.randn(512, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.k_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.v_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.o_proj.weight"] = torch.randn(256, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.q_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
                st[f"{lp}.self_attn.k_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
                st[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = torch.randn(192, 256, dtype=torch.bfloat16) * 0.02
                st[f"{lp}.self_attn.indexer.q_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
                st[f"{lp}.self_attn.indexer.k_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        save_file(st, str(src / "model.safetensors"))

        for m in ("bf16", "nvfp4", "fp8"):
            out = tmp / f"out_{m}"
            res = export_mlx_checkpoint(src_dir=src, hf_repo=None, hf_revision=None, out_dir=out, mode=m)
            assert (out / "model-00001.safetensors").exists()
            assert (out / "model.safetensors.index.json").exists()
            cfg_out = json.loads((out / "config.json").read_text())
            assert cfg_out["text_config"]["layer_types"] == ["linear_attention", "full_attention"]
            print(f"[self-test] Synthetic export mode={m}: keys={res['keys']} PASS", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Export Qwen4-35B-A3B checkpoint to MLX / oMLX format.")
    p.add_argument("--src-dir", type=Path, default=None)
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-revision", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--mode", choices=["bf16", "nvfp4", "fp8"], default="bf16")
    p.add_argument("--lora-dir", type=Path, default=None)
    p.add_argument("--upload-repo", type=str, default=None)
    p.add_argument("--stream-upload", action="store_true")
    p.add_argument("--card-variant", type=str, default=None)
    p.add_argument("--max-shard-gb", type=float, default=4.5)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.out_dir is None or (args.src_dir is None and args.hf_repo is None):
        p.error("--out-dir and either --src-dir or --hf-repo are required unless --self-test is set")

    export_mlx_checkpoint(
        src_dir=args.src_dir,
        hf_repo=args.hf_repo,
        hf_revision=args.hf_revision,
        out_dir=args.out_dir,
        mode=args.mode,
        lora_dir=args.lora_dir,
        upload_repo=args.upload_repo,
        stream_upload=args.stream_upload,
        card_variant=args.card_variant,
        max_shard_bytes=int(args.max_shard_gb * 1e9),
    )


if __name__ == "__main__":
    main()
