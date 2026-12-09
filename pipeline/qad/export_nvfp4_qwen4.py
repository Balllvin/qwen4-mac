#!/usr/bin/env python3
"""Export Qwen4-35B-A3B (qwen4_exp / qwen4_moe) to Splash 1.7.7 + HF W4A16_NVFP4.

Reads a BF16 source checkpoint (plus optional AWQ-MSE / QAD state from
``init_awq_mse_nvfp4.py``) and produces a complete Splash 1.7.7 & HF compatible
directory:
  - ``config.json`` with ``quantization_config`` (``modelopt``, ``W4A16_NVFP4``,
    ``group_size=16``) and ``"full_attention"`` in ``text_config.layer_types``
  - ``hf_quant_config.json``
  - ``preprocessor_config.json`` (Qwen3VL vision processor metadata)
  - ``tokenizer-compat/`` as a real directory + root ``chat_template.jinja``
  - Dedicated ``model-vision.safetensors`` (unquantized BF16 ``model.visual.*``)
  - Sharded quantized text weights with per-expert 2D
    ``mlp.experts.{e}.{gate_proj,up_proj,down_proj}``
  - ``ngram_embedding.shard_{0..127}`` quantized as FP8 (``F8_E4M3``) or NVFP4
  - ``model.safetensors.index.json``
  - Automatic ``fused_scales.assert_fused_scales_tied(out_dir, arch="generic")``
  - Optional ``--create-vllm-view`` symlinked view with fused 3D MoE experts
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Mapping

from safetensors import safe_open
from safetensors.torch import save_file
import torch

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR, _PIPELINE_DIR / "release"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from init_awq_mse_nvfp4 import (  # noqa: E402
    AWQ_MSE_MULTIPLIERS,
    encode_awq_mse,
    encode_moe_experts_awq_mse,
    is_quantized_linear_name,
    load_qad_state,
)
import nvfp4_codec as tc  # noqa: E402
from fused_scales import assert_fused_scales_tied  # noqa: E402

_RENAMES = {
    "qwen4_exp": "qwen4_moe",
    "qwen4_exp_text": "qwen4_moe_text",
    "qwen4_exp_vision": "qwen4_moe_vision",
    "Qwen4ExpForConditionalGeneration": "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpForCausalLM": "Qwen4MoeForCausalLM",
}

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)

_EXPERT_2D_RE = re.compile(
    r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2)$"
)
_EXPERT_2D_WEIGHT_RE = re.compile(r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_NGRAM_WEIGHT_RE = re.compile(r"^(.*)\.ngram_embedding\.(shard_\d+|shards\.\d+)\.weight$")
_NGRAM_UNSHARDED_RE = re.compile(r"^(.*)\.ngram_embedding\.weight$")
_SHARED_GROUP_RE = re.compile(r"^(.*)\.mlp\.shared_expert\.(gate_proj|up_proj)\.weight$")
_QKV_GROUP_RE = re.compile(r"^(.*)\.self_attn\.(q_proj|k_proj|v_proj)\.weight$")
_I64_SUFFIXES = (".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes")


def _rename_arch_strings(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _rename_arch_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_arch_strings(v) for v in obj]
    if isinstance(obj, str):
        return _RENAMES.get(obj, obj)
    return obj


def build_export_config(src_cfg: Mapping[str, Any], *, ngram_mode: str = "fp8") -> dict[str, Any]:
    """Normalize ``config.json`` for Splash 1.7.7 + HF + vLLM compatibility."""
    cfg = _rename_arch_strings(json.loads(json.dumps(src_cfg)))
    tc_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layer_types = tc_cfg.get("layer_types")
    if isinstance(layer_types, list):
        tc_cfg["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in layer_types]

    if "architectures" not in cfg:
        cfg["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    cfg["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", False))

    exclude = [
        "lm_head",
        "model.language_model.embed_tokens",
        "*norm*",
        "*hyper_connection*",
        "*.mlp.gate",
        "*.mlp.shared_expert_gate",
        "*.linear_attn.conv1d",
        "*.linear_attn.in_proj_a",
        "*.linear_attn.in_proj_b",
        "*.self_attn.indexer*",
        "*.ple.conv1d",
        "model.visual*",
    ]
    if ngram_mode == "fp8":
        exclude.append("*.ngram_embedding*")

    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "group_size": 16,
        "kv_cache_quant_algo": None,
        "exclude_modules": exclude,
    }
    return cfg


def write_hf_quant_config(out_dir: Path, cfg: Mapping[str, Any]) -> None:
    qc = cfg["quantization_config"]
    payload = {
        "producer": {"name": "modelopt", "version": "0.0.0"},
        "quantization": {
            "quant_algo": qc["quant_algo"],
            "kv_cache_quant_algo": qc.get("kv_cache_quant_algo"),
            "group_size": qc["group_size"],
            "exclude_modules": qc.get("exclude_modules", []),
        },
    }
    (out_dir / "hf_quant_config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_processor_and_tokenizer(
    src_dir: Path,
    out_dir: Path,
    *,
    has_vision: bool,
    chat_template_path: Path | None = None,
) -> None:
    """Copy ``tokenizer-compat/`` as a real directory, ``chat_template.jinja``, and processor configs."""
    compat_out = out_dir / "tokenizer-compat"
    compat_out.mkdir(parents=True, exist_ok=True)
    src_compat = src_dir / "tokenizer-compat"

    if src_compat.is_dir():
        for item in sorted(src_compat.iterdir()):
            if item.is_file():
                shutil.copy2(item, compat_out / item.name)
    else:
        for fname in _TOKENIZER_FILES:
            fp = src_dir / fname
            if fp.is_file():
                shutil.copy2(fp, compat_out / fname)

    # Chat template resolution: explicit arg -> src root -> tokenizer-compat
    ct_text: str | None = None
    for cand in (chat_template_path, src_dir / "chat_template.jinja", compat_out / "chat_template.jinja"):
        if cand is not None and cand.is_file():
            ct_text = cand.read_text(encoding="utf-8")
            break
    if ct_text is not None:
        (out_dir / "chat_template.jinja").write_text(ct_text, encoding="utf-8")
        (compat_out / "chat_template.jinja").write_text(ct_text, encoding="utf-8")

    # Root tokenizer files: copy tiktoken.model / generation_config.json / tokenizer_config.json
    for fname in ("tiktoken.model", "generation_config.json", "added_tokens.json", "special_tokens_map.json"):
        fp = src_dir / fname
        if fp.is_file():
            shutil.copy2(fp, out_dir / fname)

    tcfg_src = compat_out / "tokenizer_config.json"
    if not tcfg_src.is_file():
        tcfg_src = src_dir / "tokenizer_config.json"
    if tcfg_src.is_file():
        tcfg = json.loads(tcfg_src.read_text(encoding="utf-8"))
        tcfg.pop("auto_map", None)
        tcfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        if ct_text is not None:
            tcfg["chat_template"] = ct_text
        serialized = json.dumps(tcfg, indent=2) + "\n"
        (out_dir / "tokenizer_config.json").write_text(serialized, encoding="utf-8")
        (compat_out / "tokenizer_config.json").write_text(serialized, encoding="utf-8")

    # If tiktoken.model is absent (non-tiktoken toy/HF repo), mirror tokenizer.json at root too
    if not (out_dir / "tiktoken.model").is_file() and (compat_out / "tokenizer.json").is_file():
        for fname in ("tokenizer.json", "vocab.json", "merges.txt"):
            if (compat_out / fname).is_file():
                shutil.copy2(compat_out / fname, out_dir / fname)

    # Processor configs
    for pname in ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"):
        p_src = src_dir / pname
        if p_src.is_file():
            pcfg = json.loads(p_src.read_text(encoding="utf-8"))
            pcfg.pop("auto_map", None)
            if "processor_class" in pcfg:
                pcfg["processor_class"] = "Qwen3VLProcessor"
            (out_dir / pname).write_text(json.dumps(pcfg, indent=2) + "\n", encoding="utf-8")
    if has_vision and not (out_dir / "preprocessor_config.json").is_file():
        default_pre = {
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
        (out_dir / "preprocessor_config.json").write_text(json.dumps(default_pre, indent=2) + "\n", encoding="utf-8")


class _SourceReader:
    """Lazy tensor reader across either ``model.safetensors.index.json`` or single ``model.safetensors``."""

    def __init__(self, src_dir: Path) -> None:
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            self.weight_map: dict[str, str] = dict(wm)
        else:
            single = src_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors in {src_dir}")
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, Any] = {}

    def keys(self) -> list[str]:
        return sorted(self.weight_map)

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.src_dir / shard), framework="pt", device="cpu")
        return self._handles[shard].get_tensor(name)

    def close(self) -> None:
        self._handles.clear()


def _lookup_qad(mapping: Mapping[str, Any], mod_name: str) -> Any | None:
    if mod_name in mapping:
        return mapping[mod_name]
    alt = mod_name.replace("model.language_model.", "model.", 1)
    if alt in mapping:
        return mapping[alt]
    if not mod_name.startswith("model.language_model.") and mod_name.startswith("model."):
        alt2 = mod_name.replace("model.", "model.language_model.", 1)
        if alt2 in mapping:
            return mapping[alt2]
    return None


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _quantize_linear_with_state(
    mod_name: str,
    w_src: torch.Tensor | None,
    qad_linears: Mapping[str, Any],
    *,
    ws2: float | None = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    entry = _lookup_qad(qad_linears, mod_name)
    if entry is not None:
        return {
            f"{mod_name}.weight": entry["weight"].contiguous().cpu().to(torch.uint8),
            f"{mod_name}.weight_scale": entry["weight_scale"].contiguous().cpu().to(torch.float8_e4m3fn),
            f"{mod_name}.weight_scale_2": entry["weight_scale_2"].reshape(1).contiguous().cpu().to(torch.float32),
        }
    if w_src is None:
        raise KeyError(f"Missing tensor for quantized linear {mod_name}")
    packed, scale, ws2_out = encode_awq_mse(w_src.to(device), ws2=ws2)
    return {
        f"{mod_name}.weight": packed.cpu().to(torch.uint8),
        f"{mod_name}.weight_scale": scale.cpu().to(torch.float8_e4m3fn),
        f"{mod_name}.weight_scale_2": torch.tensor([ws2_out], dtype=torch.float32),
    }


def _quantize_ngram_shard(
    prefix: str,
    w: torch.Tensor,
    *,
    mode: str,
    omit_fp8_scale: bool,
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    wf = w.float()
    if mode == "fp8":
        clamped = wf.clamp(-tc.E4M3_MAX, tc.E4M3_MAX)
        clipped = int((wf.abs() > tc.E4M3_MAX).sum().item())
        q = clamped.to(torch.float8_e4m3fn)
        diff = q.float() - wf
        rel_rmse = float(diff.pow(2).mean().sqrt() / wf.pow(2).mean().sqrt().clamp(min=1e-30))
        out = {f"{prefix}.weight": q.cpu()}
        if not omit_fp8_scale:
            out[f"{prefix}.weight_scale"] = torch.tensor([1.0], dtype=torch.float32)
        return out, {"rel_rmse": rel_rmse, "max_abs": float(diff.abs().max()), "clipped": float(clipped)}
    if mode == "nvfp4":
        packed, scale, ws2 = tc.encode(wf.to(device), method="max")
        err = tc.requant_error(wf.to(device), packed, scale, ws2)
        return {
            f"{prefix}.weight": packed.cpu().to(torch.uint8),
            f"{prefix}.weight_scale": scale.cpu().to(torch.float8_e4m3fn),
            f"{prefix}.weight_scale_2": torch.tensor([ws2], dtype=torch.float32),
        }, {"rel_rmse": err["rel_rmse"], "max_abs": err["max_abs"], "clipped": 0.0}
    raise ValueError(f"Unsupported ngram_mode {mode!r}; expected 'fp8' or 'nvfp4'")


def _assert_per_expert_scales_tied(out_dir: Path, weight_map: Mapping[str, str]) -> None:
    expert_scales: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    by_shard: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for k, shard in weight_map.items():
        m = _EXPERT_2D_RE.match(k)
        if m and m.group(4) == "weight_scale_2" and m.group(3) in ("gate_proj", "up_proj"):
            by_shard[shard].append((k, m.group(1), m.group(2), m.group(3)))
    for shard, items in by_shard.items():
        with safe_open(str(out_dir / shard), framework="pt", device="cpu") as f:
            for k, prefix, eid, proj in items:
                expert_scales[(prefix, eid)][proj] = float(f.get_tensor(k).reshape(-1)[0].item())
    for (prefix, eid), d in expert_scales.items():
        if "gate_proj" in d and "up_proj" in d and d["gate_proj"] != d["up_proj"]:
            raise ValueError(
                f"{prefix}.mlp.experts.{eid}: gate_proj ws2 ({d['gate_proj']}) != up_proj ws2 ({d['up_proj']})"
            )


def _finalize_sharded_files(out_dir: Path, pending: list[tuple[str, dict[str, torch.Tensor]]]) -> dict[str, str]:
    """Rename temporary shard files to canonical ``model-XXXXX-of-YYYYY.safetensors`` names."""
    total = len(pending)
    weight_map: dict[str, str] = {}
    for idx, (tmp_name, keys) in enumerate(pending, start=1):
        final_name = f"model-{idx:05d}-of-{total:05d}.safetensors"
        tmp_path = out_dir / tmp_name
        final_path = out_dir / final_name
        tmp_path.replace(final_path)
        for k in keys:
            weight_map[k] = final_name
    return weight_map


class _ShardWriter:
    """Streaming safetensors shard writer that never splits logical tensor groups."""

    def __init__(self, out_dir: Path, max_shard_bytes: int, tag: str) -> None:
        self.out_dir = out_dir
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.tag = tag
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._pending: list[tuple[str, list[str]]] = []

    def add_group(self, tensors: dict[str, torch.Tensor]) -> None:
        gbytes = sum(_tensor_nbytes(t) for t in tensors.values())
        if self._buf and self._buf_bytes + gbytes > self.max_shard_bytes:
            self._flush()
        self._buf.update(tensors)
        self._buf_bytes += gbytes

    def _flush(self) -> None:
        if not self._buf:
            return
        tmp_name = f".tmp-{self.tag}-{len(self._pending):05d}.safetensors"
        save_file(self._buf, str(self.out_dir / tmp_name), metadata={"format": "pt"})
        self._pending.append((tmp_name, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0

    def close(self) -> list[tuple[str, list[str]]]:
        self._flush()
        return self._pending


def create_vllm_fused_view(canonical_dir: Path, vllm_dir: Path) -> Path:
    """Create a symlinked vLLM view converting per-expert 2D shards to fused 3D ``gate_up_proj``/``down_proj``."""
    canonical_dir = Path(canonical_dir).resolve()
    vllm_dir = Path(vllm_dir)
    if vllm_dir.exists():
        shutil.rmtree(vllm_dir)
    vllm_dir.mkdir(parents=True, exist_ok=True)

    for item in sorted(canonical_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        dst = vllm_dir / item.name
        os.symlink(item, dst)

    idx_data = json.loads((canonical_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_wmap: dict[str, str] = idx_data["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, s in src_wmap.items():
        shard_to_keys[s].append(k)

    new_wmap: dict[str, str] = {}
    for shard_name, keys in sorted(shard_to_keys.items()):
        has_experts = any(_EXPERT_2D_RE.match(k) for k in keys)
        if not has_experts:
            os.symlink(canonical_dir / shard_name, vllm_dir / shard_name)
            for k in keys:
                new_wmap[k] = shard_name
            continue

        # Repackage per-expert 2D tensors in this shard into fused 3D gate_up_proj / down_proj
        with safe_open(str(canonical_dir / shard_name), framework="pt", device="cpu") as f:
            grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(dict))
            )
            passthrough: dict[str, torch.Tensor] = {}
            for k in keys:
                m = _EXPERT_2D_RE.match(k)
                if not m:
                    passthrough[k] = f.get_tensor(k)
                    continue
                prefix, eid, proj, field = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                grouped[prefix][eid][proj][field] = f.get_tensor(k)

            out_tensors: dict[str, torch.Tensor] = dict(passthrough)
            for prefix, by_eid in sorted(grouped.items()):
                eids = sorted(by_eid)
                gw = torch.stack([by_eid[e]["gate_proj"]["weight"] for e in eids], dim=0)
                uw = torch.stack([by_eid[e]["up_proj"]["weight"] for e in eids], dim=0)
                gs = torch.stack([by_eid[e]["gate_proj"]["weight_scale"] for e in eids], dim=0)
                us = torch.stack([by_eid[e]["up_proj"]["weight_scale"] for e in eids], dim=0)
                g_ws2 = torch.cat([by_eid[e]["gate_proj"]["weight_scale_2"].reshape(1) for e in eids], dim=0)
                u_ws2 = torch.cat([by_eid[e]["up_proj"]["weight_scale_2"].reshape(1) for e in eids], dim=0)
                if not torch.equal(g_ws2, u_ws2):
                    raise ValueError(f"{prefix}.mlp.experts: untied gate/up weight_scale_2 during vLLM repackaging")

                dw = torch.stack([by_eid[e]["down_proj"]["weight"] for e in eids], dim=0)
                ds = torch.stack([by_eid[e]["down_proj"]["weight_scale"] for e in eids], dim=0)
                d_ws2 = torch.cat([by_eid[e]["down_proj"]["weight_scale_2"].reshape(1) for e in eids], dim=0)

                base = f"{prefix}.mlp.experts"
                out_tensors[f"{base}.gate_up_proj"] = torch.cat([gw, uw], dim=1).contiguous()
                out_tensors[f"{base}.gate_up_proj.weight_scale"] = torch.cat([gs, us], dim=1).contiguous()
                out_tensors[f"{base}.gate_up_proj.weight_scale_2"] = g_ws2.contiguous()
                out_tensors[f"{base}.down_proj"] = dw.contiguous()
                out_tensors[f"{base}.down_proj.weight_scale"] = ds.contiguous()
                out_tensors[f"{base}.down_proj.weight_scale_2"] = d_ws2.contiguous()

            save_file(out_tensors, str(vllm_dir / shard_name), metadata={"format": "pt"})
            for k in out_tensors:
                new_wmap[k] = shard_name

    total_size = sum((vllm_dir / s).stat().st_size for s in set(new_wmap.values()))
    (vllm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wmap}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert_fused_scales_tied(vllm_dir, arch="generic")
    return vllm_dir


def export_nvfp4_checkpoint(
    src_dir: Path,
    out_dir: Path,
    *,
    qad_state_path: Path | None = None,
    ngram_mode: str = "fp8",
    omit_ngram_scale: bool = False,
    keep_mtp: bool = False,
    max_shard_bytes: int = 4 * (1024**3),
    chat_template_path: Path | None = None,
    create_vllm_view_dir: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Export a complete Splash 1.7.7 + HF compatible W4A16_NVFP4 checkpoint."""
    t0 = time.perf_counter()
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from src_dir")

    compute_dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qad_state = load_qad_state(qad_state_path) if qad_state_path is not None else None
    qad_linears = qad_state.get("quantized_linears", {}) if qad_state else {}
    qad_experts = qad_state.get("quantized_experts_3d", {}) if qad_state else {}

    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    export_cfg = build_export_config(src_cfg, ngram_mode=ngram_mode)
    (out_dir / "config.json").write_text(json.dumps(export_cfg, indent=2) + "\n", encoding="utf-8")
    write_hf_quant_config(out_dir, export_cfg)

    reader = _SourceReader(src_dir)
    all_keys = reader.keys()

    vision_keys = [k for k in all_keys if k.startswith("model.visual.")]
    has_vision = bool(vision_keys)
    write_processor_and_tokenizer(src_dir, out_dir, has_vision=has_vision, chat_template_path=chat_template_path)

    weight_map: dict[str, str] = {}
    if vision_keys:
        vis_tensors = {k: reader.get(k).contiguous().to(torch.bfloat16) for k in vision_keys}
        save_file(vis_tensors, str(out_dir / "model-vision.safetensors"), metadata={"format": "pt"})
        for k in vis_tensors:
            weight_map[k] = "model-vision.safetensors"
        del vis_tensors

    text_writer = _ShardWriter(out_dir, max_shard_bytes, tag="text")
    expert_writer = _ShardWriter(out_dir, max_shard_bytes, tag="exp")

    # Group fused 2D linears so tied ws2 = max(...) is always guaranteed
    qkv_groups: dict[str, dict[str, str]] = defaultdict(dict)
    shared_groups: dict[str, dict[str, str]] = defaultdict(dict)
    expert_2d_groups: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    handled: set[str] = set(vision_keys)

    for k in all_keys:
        if k in handled:
            continue
        if not keep_mtp and (k.startswith("mtp.") or ".mtp." in k):
            handled.add(k)
            continue
        m_qkv = _QKV_GROUP_RE.match(k)
        if m_qkv:
            qkv_groups[m_qkv.group(1)][m_qkv.group(2)] = k
            handled.add(k)
            continue
        m_sh = _SHARED_GROUP_RE.match(k)
        if m_sh:
            shared_groups[m_sh.group(1)][m_sh.group(2)] = k
            handled.add(k)
            continue
        m_ex = _EXPERT_2D_WEIGHT_RE.match(k)
        if m_ex:
            expert_2d_groups[(m_ex.group(1), m_ex.group(2))][m_ex.group(3)] = k
            handled.add(k)

    # 1. Fused Q/K/V attention groups
    for base, members in sorted(qkv_groups.items()):
        mod_names = {m: members[m][: -len(".weight")] for m in sorted(members)}
        if all(_lookup_qad(qad_linears, mn) is not None for mn in mod_names.values()):
            ws2_vals = [float(_lookup_qad(qad_linears, mn)["weight_scale_2"].reshape(-1)[0]) for mn in mod_names.values()]
            if max(ws2_vals) == min(ws2_vals):
                for mn in mod_names.values():
                    text_writer.add_group(_quantize_linear_with_state(mn, None, qad_linears))
                continue
        weights = {m: reader.get(members[m]).to(compute_dev) for m in sorted(members)}
        shared_ws2 = max(tc.tensor_scale(w) for w in weights.values())
        for m, w in weights.items():
            text_writer.add_group(
                _quantize_linear_with_state(mod_names[m], w, {}, ws2=shared_ws2, device=compute_dev)
            )

    # 2. Fused shared_expert gate/up groups
    for base, members in sorted(shared_groups.items()):
        mod_names = {m: members[m][: -len(".weight")] for m in sorted(members)}
        if all(_lookup_qad(qad_linears, mn) is not None for mn in mod_names.values()):
            ws2_vals = [float(_lookup_qad(qad_linears, mn)["weight_scale_2"].reshape(-1)[0]) for mn in mod_names.values()]
            if max(ws2_vals) == min(ws2_vals):
                for mn in mod_names.values():
                    text_writer.add_group(_quantize_linear_with_state(mn, None, qad_linears))
                continue
        weights = {m: reader.get(members[m]).to(compute_dev) for m in sorted(members)}
        shared_ws2 = max(tc.tensor_scale(w) for w in weights.values())
        for m, w in weights.items():
            text_writer.add_group(
                _quantize_linear_with_state(mod_names[m], w, {}, ws2=shared_ws2, device=compute_dev)
            )

    # 3. Pre-unfused 2D MoE experts (if source already had per-expert 2D weights)
    for (base, eid), members in sorted(expert_2d_groups.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        gu_members = [m for m in ("gate_proj", "up_proj") if m in members]
        if gu_members:
            mod_names = {m: members[m][: -len(".weight")] for m in gu_members}
            if all(_lookup_qad(qad_linears, mn) is not None for mn in mod_names.values()):
                ws2_vals = [float(_lookup_qad(qad_linears, mn)["weight_scale_2"].reshape(-1)[0]) for mn in mod_names.values()]
                if max(ws2_vals) == min(ws2_vals):
                    for mn in mod_names.values():
                        expert_writer.add_group(_quantize_linear_with_state(mn, None, qad_linears))
                    gu_members = []
            if gu_members:
                weights = {m: reader.get(members[m]).to(compute_dev) for m in gu_members}
                shared_ws2 = max(tc.tensor_scale(w) for w in weights.values())
                for m, w in weights.items():
                    expert_writer.add_group(
                        _quantize_linear_with_state(mod_names[m], w, {}, ws2=shared_ws2, device=compute_dev)
                    )
        if "down_proj" in members:
            mn = members["down_proj"][: -len(".weight")]
            w = None if _lookup_qad(qad_linears, mn) is not None else reader.get(members["down_proj"]).to(compute_dev)
            expert_writer.add_group(_quantize_linear_with_state(mn, w, qad_linears, device=compute_dev))

    # 4. Remaining text tensors (3D experts, remaining quantized linears, ngram shards, norms/embeddings)
    ngram_stats: list[dict[str, float]] = []
    for k in all_keys:
        if k in handled:
            continue

        # 3D fused experts -> slice into per-expert 2D in dedicated expert shards
        if k.endswith(".mlp.experts.gate_up_proj"):
            exp_mod = k[: -len(".gate_up_proj")]
            down_key = f"{exp_mod}.down_proj"
            handled.add(down_key)
            q_exp = _lookup_qad(qad_experts, exp_mod)
            if q_exp is None:
                gu_w = reader.get(k).to(compute_dev)
                dn_w = reader.get(down_key).to(compute_dev)
                q_exp = encode_moe_experts_awq_mse(gu_w, dn_w)
            num_experts = int(q_exp["gate_weight"].shape[0])
            for e in range(num_experts):
                ep = f"{exp_mod}.{e}"
                expert_writer.add_group({
                    f"{ep}.gate_proj.weight": q_exp["gate_weight"][e].contiguous().cpu(),
                    f"{ep}.gate_proj.weight_scale": q_exp["gate_weight_scale"][e].contiguous().cpu(),
                    f"{ep}.gate_proj.weight_scale_2": q_exp["gate_weight_scale_2"][e : e + 1].contiguous().cpu(),
                    f"{ep}.up_proj.weight": q_exp["up_weight"][e].contiguous().cpu(),
                    f"{ep}.up_proj.weight_scale": q_exp["up_weight_scale"][e].contiguous().cpu(),
                    f"{ep}.up_proj.weight_scale_2": q_exp["up_weight_scale_2"][e : e + 1].contiguous().cpu(),
                    f"{ep}.down_proj.weight": q_exp["down_weight"][e].contiguous().cpu(),
                    f"{ep}.down_proj.weight_scale": q_exp["down_weight_scale"][e].contiguous().cpu(),
                    f"{ep}.down_proj.weight_scale_2": q_exp["down_weight_scale_2"][e : e + 1].contiguous().cpu(),
                })
            continue

        if k.endswith(".mlp.experts.down_proj"):
            # Handled alongside gate_up_proj above
            continue

        # N-gram embedding shards (sharded or unsharded)
        m_ng = _NGRAM_WEIGHT_RE.match(k)
        if m_ng:
            prefix = k[: -len(".weight")]
            ng_tensors, ng_st = _quantize_ngram_shard(
                prefix, reader.get(k), mode=ngram_mode, omit_fp8_scale=omit_ngram_scale, device=compute_dev
            )
            ngram_stats.append(ng_st)
            text_writer.add_group(ng_tensors)
            continue

        m_ng_full = _NGRAM_UNSHARDED_RE.match(k)
        if m_ng_full:
            base = m_ng_full.group(1)
            full_w = reader.get(k)
            tc_cfg = export_cfg.get("text_config") if isinstance(export_cfg.get("text_config"), dict) else export_cfg
            n_parts = int(tc_cfg.get("split_ngram_parts") or 128)
            if full_w.shape[0] % n_parts == 0:
                rows_per = full_w.shape[0] // n_parts
                for s_idx in range(n_parts):
                    part_w = full_w[s_idx * rows_per : (s_idx + 1) * rows_per]
                    ng_tensors, ng_st = _quantize_ngram_shard(
                        f"{base}.ngram_embedding.shard_{s_idx}",
                        part_w,
                        mode=ngram_mode,
                        omit_fp8_scale=omit_ngram_scale,
                        device=compute_dev,
                    )
                    ngram_stats.append(ng_st)
                    text_writer.add_group(ng_tensors)
                continue

        # Remaining quantized 2D linears
        if k.endswith(".weight"):
            mod_name = k[: -len(".weight")]
            if is_quantized_linear_name(mod_name):
                w = None if _lookup_qad(qad_linears, mod_name) is not None else reader.get(k).to(compute_dev)
                text_writer.add_group(_quantize_linear_with_state(mod_name, w, qad_linears, device=compute_dev))
                continue

        # Precision-critical non-quantized tensors
        t = reader.get(k)
        if any(k.endswith(sfx) for sfx in _I64_SUFFIXES):
            t = t.to(torch.int64)
        elif k.endswith(".linear_attn.A_log"):
            t = t.to(torch.float32) if t.dtype == torch.float32 else t.to(torch.bfloat16)
        else:
            t = t.to(torch.bfloat16)
        text_writer.add_group({k: t.contiguous()})

    reader.close()

    pending_shards = text_writer.close() + expert_writer.close()
    text_wmap = _finalize_sharded_files(out_dir, pending_shards)
    weight_map.update(text_wmap)

    total_size = sum((out_dir / s).stat().st_size for s in set(weight_map.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    assert_fused_scales_tied(out_dir, arch="generic")
    _assert_per_expert_scales_tied(out_dir, weight_map)

    if create_vllm_view_dir is not None:
        create_vllm_fused_view(out_dir, create_vllm_view_dir)

    summary = {
        "out_dir": str(out_dir),
        "num_tensors": len(weight_map),
        "num_shards": len(set(weight_map.values())),
        "total_size_gb": round(total_size / (1024**3), 3),
        "ngram_mode": ngram_mode,
        "ngram_rel_rmse_mean": (
            round(sum(s["rel_rmse"] for s in ngram_stats) / len(ngram_stats), 6) if ngram_stats else 0.0
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[export-nvfp4] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--qad-state", type=Path, default=None)
    ap.add_argument("--ngram-mode", choices=("fp8", "nvfp4"), default="fp8")
    ap.add_argument("--omit-ngram-scale", action="store_true")
    ap.add_argument("--keep-mtp", action="store_true")
    ap.add_argument("--max-shard-bytes", type=int, default=4 * (1024**3))
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--create-vllm-view", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    export_nvfp4_checkpoint(
        args.src_dir,
        args.out_dir,
        qad_state_path=args.qad_state,
        ngram_mode=args.ngram_mode,
        omit_ngram_scale=args.omit_ngram_scale,
        keep_mtp=args.keep_mtp,
        max_shard_bytes=args.max_shard_bytes,
        chat_template_path=args.chat_template,
        create_vllm_view_dir=args.create_vllm_view,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
