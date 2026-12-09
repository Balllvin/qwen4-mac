#!/usr/bin/env python3
"""Export Qwen4-35B-A3B (`qwen4_exp` / `qwen4_moe`) to Splash 1.7.7 + HF FP8 (E4M3).

Reads a BF16 source checkpoint (plus optional FP8 PTQ / QAD state from
``train_qad_fp8.py``) and produces a complete Splash 1.7.7 & HF compatible
directory:
  - ``config.json`` with ``quantization_config`` (``modelopt``, ``FP8``)
    and ``"full_attention"`` in ``text_config.layer_types``
  - ``hf_quant_config.json``
  - ``preprocessor_config.json``
  - ``tokenizer-compat/`` as a real directory + root ``chat_template.jinja``
  - Dedicated ``model-vision.safetensors`` (unquantized BF16 ``model.visual.*``)
  - Sharded FP8 text weights (`F8_E4M3` `.weight`, `F32` `.weight_scale` `[out, 1]`
    or `[1]`) with per-expert 2D ``mlp.experts.{e}.{gate_proj,up_proj,down_proj}``
  - ``ngram_embedding.shard_{0..127}`` quantized as FP8 (``F8_E4M3``)
  - ``BF16`` ``lm_head.weight`` and ``linear_attn.norm.weight``
  - ``model.safetensors.index.json``
  - Optional ``--create-vllm-view`` symlinked view with fused 3D MoE experts and
    vLLM-compatible ``compressed-tensors`` ``float-quantized`` (``strategy="channel"``)
    or ``modelopt`` config.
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

import export_nvfp4_qwen4 as exp4  # noqa: E402
import init_awq_mse_nvfp4 as awq  # noqa: E402
import train_qad_fp8 as qfp8  # noqa: E402

_EXPERT_2D_FP8_RE = re.compile(
    r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale)$"
)
_EXPERT_2D_WEIGHT_RE = re.compile(r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

_DEFAULT_EXCLUDE = [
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
    "*.ngram_embedding*",
]


def build_fp8_export_config(
    src_cfg: Mapping[str, Any],
    *,
    quant_method: str = "modelopt",
    scale_granularity: str = "per-channel",
) -> dict[str, Any]:
    """Normalize ``config.json`` for Splash 1.7.7 + HF + vLLM FP8 compatibility."""
    cfg = exp4._rename_arch_strings(json.loads(json.dumps(src_cfg)))
    tc_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layer_types = tc_cfg.get("layer_types")
    if isinstance(layer_types, list):
        tc_cfg["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in layer_types]

    if "architectures" not in cfg:
        cfg["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    cfg["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", False))

    if quant_method == "modelopt":
        cfg["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "kv_cache_quant_algo": None,
            "exclude_modules": list(_DEFAULT_EXCLUDE),
        }
    elif quant_method == "compressed-tensors":
        strategy = "channel" if scale_granularity == "per-channel" else "tensor"
        cfg["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "quant_algo": None,
            "ignore": list(_DEFAULT_EXCLUDE),
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "targets": ["Linear"],
                    "weights": {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": strategy,
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        }
    else:
        raise ValueError(f"Unsupported quant_method {quant_method!r}; expected 'modelopt' or 'compressed-tensors'")
    return cfg


def write_fp8_hf_quant_config(out_dir: Path, cfg: Mapping[str, Any]) -> None:
    qc = cfg["quantization_config"]
    if qc.get("quant_method") != "modelopt":
        p = out_dir / "hf_quant_config.json"
        if p.exists() or p.is_symlink():
            p.unlink()
        return
    payload = {
        "producer": {"name": "modelopt", "version": "0.0.0"},
        "quantization": {
            "quant_algo": qc["quant_algo"],
            "kv_cache_quant_algo": qc.get("kv_cache_quant_algo"),
            "exclude_modules": qc.get("exclude_modules", []),
        },
    }
    (out_dir / "hf_quant_config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _normalize_scale_for_granularity(scale: torch.Tensor, out_dim: int, granularity: str) -> torch.Tensor:
    sf = scale.float().contiguous()
    if granularity == "per-channel":
        if sf.numel() == 1:
            return sf.reshape(1, 1).expand(out_dim, 1).contiguous()
        return sf.reshape(out_dim, 1).contiguous()
    if granularity == "per-tensor":
        return sf.reshape(1).contiguous()
    raise ValueError(f"Unsupported granularity {granularity!r}")


def _quantize_linear_with_fp8_state(
    mod_name: str,
    w_src: torch.Tensor | None,
    qad_linears: Mapping[str, Any],
    *,
    granularity: str = "per-channel",
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    entry = exp4._lookup_qad(qad_linears, mod_name)
    if entry is not None:
        w_f8 = entry["weight"].contiguous().cpu().to(torch.float8_e4m3fn)
        s_f32 = _normalize_scale_for_granularity(entry["weight_scale"].cpu(), int(w_f8.shape[0]), granularity)
        return {
            f"{mod_name}.weight": w_f8,
            f"{mod_name}.weight_scale": s_f32,
        }
    if w_src is None:
        raise KeyError(f"Missing tensor for FP8 quantized linear {mod_name}")
    w_f8, s_f32 = qfp8.encode_fp8_awq_mse(w_src.to(device), granularity=granularity)
    return {
        f"{mod_name}.weight": w_f8.cpu().to(torch.float8_e4m3fn),
        f"{mod_name}.weight_scale": s_f32.cpu().float(),
    }


def _load_fp8_qad_state(qad_state_path: Path | None) -> dict[str, Any]:
    if qad_state_path is None:
        return {}
    p = Path(qad_state_path)
    if p.is_file():
        raw = torch.load(p, map_location="cpu", weights_only=False)
        if "quantized_linears" in raw or "quantized_experts_3d" in raw:
            return raw
        # Canonical `fp8_state.pt` -> adapt into `qwen4_fp8_qad_state_v1`
        return qfp8.to_export_fp8_qad_state(raw)
    if (p / "qad_state.pt").is_file():
        return torch.load(p / "qad_state.pt", map_location="cpu", weights_only=False)
    if (p / "fp8_state.pt").is_file():
        raw = torch.load(p / "fp8_state.pt", map_location="cpu", weights_only=False)
        return qfp8.to_export_fp8_qad_state(raw)
    if (p / "manifest.json").is_file():
        manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        linears: dict[str, Any] = {}
        experts_3d: dict[str, Any] = {}
        non_layer = torch.load(p / manifest["non_layer_file"], map_location="cpu", weights_only=False)
        linears.update(non_layer.get("quantized_linears", {}))
        experts_3d.update(non_layer.get("quantized_experts_3d", {}))
        for rel in manifest["layer_files"].values():
            ldata = torch.load(p / rel, map_location="cpu", weights_only=False)
            linears.update(ldata.get("quantized_linears", {}))
            experts_3d.update(ldata.get("quantized_experts_3d", {}))
        return {
            "granularity": manifest.get("granularity", "per-channel"),
            "quantized_linears": linears,
            "quantized_experts_3d": experts_3d,
        }
    raise FileNotFoundError(f"Could not find FP8 QAD state at {qad_state_path}")


def create_vllm_fp8_view(
    canonical_dir: Path,
    vllm_dir: Path,
    *,
    scale_granularity: str = "per-channel",
    vllm_quant_format: str = "auto",
) -> Path:
    """Create a symlinked vLLM FP8 view converting per-expert 2D shards to fused 3D MoE experts.

    For ``per-channel`` (``[out, 1]`` scales), ``vllm_quant_format="auto"`` emits
    ``compressed-tensors`` ``float-quantized`` (``strategy="channel"``) so vLLM
    consumes the exact ``[out, 1]`` & ``[E, out, 1]`` FP8 scales without re-quantizing.
    For ``per-tensor`` (``[1]`` scales), ``vllm_quant_format="auto"`` preserves
    ``modelopt`` ``quant_algo="FP8"``.
    """
    canonical_dir = Path(canonical_dir).resolve()
    vllm_dir = Path(vllm_dir)
    if vllm_dir.exists():
        shutil.rmtree(vllm_dir)
    vllm_dir.mkdir(parents=True, exist_ok=True)

    skip_names = {"model.safetensors.index.json", "config.json", "hf_quant_config.json"}
    for item in sorted(canonical_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name in skip_names:
            continue
        os.symlink(item, vllm_dir / item.name)

    canon_cfg = json.loads((canonical_dir / "config.json").read_text(encoding="utf-8"))
    fmt = vllm_quant_format
    if fmt == "auto":
        fmt = "compressed-tensors" if scale_granularity == "per-channel" else "modelopt"

    if fmt == "compressed-tensors":
        vllm_cfg = build_fp8_export_config(canon_cfg, quant_method="compressed-tensors", scale_granularity=scale_granularity)
    elif fmt == "modelopt":
        vllm_cfg = json.loads(json.dumps(canon_cfg))
    elif fmt == "modelopt-per-channel":
        vllm_cfg = json.loads(json.dumps(canon_cfg))
        vllm_cfg["quantization_config"]["quant_method"] = "modelopt"
        vllm_cfg["quantization_config"]["quant_algo"] = "FP8_PER_CHANNEL_PER_TOKEN"
    else:
        raise ValueError(f"Unsupported vllm_quant_format {vllm_quant_format!r}")

    (vllm_dir / "config.json").write_text(json.dumps(vllm_cfg, indent=2) + "\n", encoding="utf-8")
    write_fp8_hf_quant_config(vllm_dir, vllm_cfg)

    idx_data = json.loads((canonical_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_wmap: dict[str, str] = idx_data["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, s in src_wmap.items():
        shard_to_keys[s].append(k)

    new_wmap: dict[str, str] = {}
    for shard_name, keys in sorted(shard_to_keys.items()):
        has_experts = any(_EXPERT_2D_FP8_RE.match(k) for k in keys)
        if not has_experts:
            os.symlink(canonical_dir / shard_name, vllm_dir / shard_name)
            for k in keys:
                new_wmap[k] = shard_name
            continue

        with safe_open(str(canonical_dir / shard_name), framework="pt", device="cpu") as f:
            grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(dict))
            )
            passthrough: dict[str, torch.Tensor] = {}
            for k in keys:
                m = _EXPERT_2D_FP8_RE.match(k)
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
                dw = torch.stack([by_eid[e]["down_proj"]["weight"] for e in eids], dim=0)
                ds = torch.stack([by_eid[e]["down_proj"]["weight_scale"] for e in eids], dim=0)

                base = f"{prefix}.mlp.experts"
                out_tensors[f"{base}.gate_up_proj"] = torch.cat([gw, uw], dim=1).contiguous()
                if gs.ndim == 3 and gs.shape[-1] == 1 and gs.shape[1] > 1:
                    out_tensors[f"{base}.gate_up_proj.weight_scale"] = torch.cat([gs, us], dim=1).contiguous()
                    out_tensors[f"{base}.down_proj.weight_scale"] = ds.contiguous()
                else:
                    # Per-tensor [E, 1] -> max across gate & up for fused gate_up_proj
                    gu_s = torch.maximum(gs.reshape(len(eids), 1), us.reshape(len(eids), 1))
                    out_tensors[f"{base}.gate_up_proj.weight_scale"] = gu_s.contiguous()
                    out_tensors[f"{base}.down_proj.weight_scale"] = ds.reshape(len(eids), 1).contiguous()
                out_tensors[f"{base}.down_proj"] = dw.contiguous()

            save_file(out_tensors, str(vllm_dir / shard_name), metadata={"format": "pt"})
            for k in out_tensors:
                new_wmap[k] = shard_name

    total_size = sum((vllm_dir / s).stat().st_size for s in set(new_wmap.values()))
    (vllm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wmap}, indent=2) + "\n",
        encoding="utf-8",
    )
    return vllm_dir


def export_fp8_checkpoint(
    src_dir: Path,
    out_dir: Path,
    *,
    qad_state_path: Path | None = None,
    quant_method: str = "modelopt",
    scale_granularity: str = "per-channel",
    omit_ngram_scale: bool = False,
    keep_mtp: bool = False,
    max_shard_bytes: int = 4 * (1024**3),
    chat_template_path: Path | None = None,
    create_vllm_view_dir: Path | None = None,
    vllm_quant_format: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    """Export a complete Splash 1.7.7 + HF compatible FP8 checkpoint."""
    t0 = time.perf_counter()
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from src_dir")

    compute_dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qad_state = _load_fp8_qad_state(qad_state_path)
    qad_linears = qad_state.get("quantized_linears", {})
    qad_experts = qad_state.get("quantized_experts_3d", {})

    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    export_cfg = build_fp8_export_config(
        src_cfg,
        quant_method=quant_method,
        scale_granularity=scale_granularity,
    )
    (out_dir / "config.json").write_text(json.dumps(export_cfg, indent=2) + "\n", encoding="utf-8")
    write_fp8_hf_quant_config(out_dir, export_cfg)

    reader = exp4._SourceReader(src_dir)
    all_keys = reader.keys()

    vision_keys = [k for k in all_keys if k.startswith("model.visual.")]
    has_vision = bool(vision_keys)
    exp4.write_processor_and_tokenizer(src_dir, out_dir, has_vision=has_vision, chat_template_path=chat_template_path)

    weight_map: dict[str, str] = {}
    if vision_keys:
        vis_tensors = {k: reader.get(k).contiguous().to(torch.bfloat16) for k in vision_keys}
        save_file(vis_tensors, str(out_dir / "model-vision.safetensors"), metadata={"format": "pt"})
        for k in vis_tensors:
            weight_map[k] = "model-vision.safetensors"
        del vis_tensors

    text_writer = exp4._ShardWriter(out_dir, max_shard_bytes, tag="text")
    expert_writer = exp4._ShardWriter(out_dir, max_shard_bytes, tag="exp")

    expert_2d_groups: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    handled: set[str] = set(vision_keys)
    for k in all_keys:
        if k in handled:
            continue
        if not keep_mtp and (k.startswith("mtp.") or ".mtp." in k):
            handled.add(k)
            continue
        m_ex = _EXPERT_2D_WEIGHT_RE.match(k)
        if m_ex:
            expert_2d_groups[(m_ex.group(1), m_ex.group(2))][m_ex.group(3)] = k
            handled.add(k)

    # 1. Pre-unfused 2D MoE experts (if source already had per-expert 2D weights)
    for (_base, _eid), members in sorted(expert_2d_groups.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if proj not in members:
                continue
            mn = members[proj][: -len(".weight")]
            w = None if exp4._lookup_qad(qad_linears, mn) is not None else reader.get(members[proj]).to(compute_dev)
            expert_writer.add_group(
                _quantize_linear_with_fp8_state(mn, w, qad_linears, granularity=scale_granularity, device=compute_dev)
            )

    # 2. Remaining text tensors
    ngram_stats: list[dict[str, float]] = []
    for k in all_keys:
        if k in handled:
            continue

        # 3D fused experts -> slice into per-expert 2D FP8 in dedicated expert shards
        if k.endswith(".mlp.experts.gate_up_proj"):
            exp_mod = k[: -len(".gate_up_proj")]
            down_key = f"{exp_mod}.down_proj"
            handled.add(down_key)
            q_exp = exp4._lookup_qad(qad_experts, exp_mod)
            if q_exp is None:
                gu_w = reader.get(k).to(compute_dev)
                dn_w = reader.get(down_key).to(compute_dev)
                q_exp = qfp8.encode_moe_experts_fp8_awq_mse(gu_w, dn_w, granularity=scale_granularity)
            num_experts = int(q_exp["gate_weight"].shape[0])
            for e in range(num_experts):
                ep = f"{exp_mod}.{e}"
                gw = q_exp["gate_weight"][e].contiguous().cpu().to(torch.float8_e4m3fn)
                uw = q_exp["up_weight"][e].contiguous().cpu().to(torch.float8_e4m3fn)
                dw = q_exp["down_weight"][e].contiguous().cpu().to(torch.float8_e4m3fn)
                gs = _normalize_scale_for_granularity(q_exp["gate_weight_scale"][e].cpu(), int(gw.shape[0]), scale_granularity)
                us = _normalize_scale_for_granularity(q_exp["up_weight_scale"][e].cpu(), int(uw.shape[0]), scale_granularity)
                ds = _normalize_scale_for_granularity(q_exp["down_weight_scale"][e].cpu(), int(dw.shape[0]), scale_granularity)
                expert_writer.add_group({
                    f"{ep}.gate_proj.weight": gw,
                    f"{ep}.gate_proj.weight_scale": gs,
                    f"{ep}.up_proj.weight": uw,
                    f"{ep}.up_proj.weight_scale": us,
                    f"{ep}.down_proj.weight": dw,
                    f"{ep}.down_proj.weight_scale": ds,
                })
            continue

        if k.endswith(".mlp.experts.down_proj"):
            continue

        # N-gram embedding shards (sharded or unsharded)
        if exp4._NGRAM_WEIGHT_RE.match(k):
            prefix = k[: -len(".weight")]
            ng_tensors, ng_st = exp4._quantize_ngram_shard(
                prefix, reader.get(k), mode="fp8", omit_fp8_scale=omit_ngram_scale, device=compute_dev
            )
            ngram_stats.append(ng_st)
            text_writer.add_group(ng_tensors)
            continue

        m_ng_full = exp4._NGRAM_UNSHARDED_RE.match(k)
        if m_ng_full:
            base = m_ng_full.group(1)
            full_w = reader.get(k)
            tc_cfg = export_cfg.get("text_config") if isinstance(export_cfg.get("text_config"), dict) else export_cfg
            n_parts = int(tc_cfg.get("split_ngram_parts") or 128)
            if full_w.shape[0] % n_parts == 0:
                rows_per = full_w.shape[0] // n_parts
                for s_idx in range(n_parts):
                    part_w = full_w[s_idx * rows_per : (s_idx + 1) * rows_per]
                    ng_tensors, ng_st = exp4._quantize_ngram_shard(
                        f"{base}.ngram_embedding.shard_{s_idx}",
                        part_w,
                        mode="fp8",
                        omit_fp8_scale=omit_ngram_scale,
                        device=compute_dev,
                    )
                    ngram_stats.append(ng_st)
                    text_writer.add_group(ng_tensors)
                continue

        # Quantized 2D linears
        if k.endswith(".weight"):
            mod_name = k[: -len(".weight")]
            if awq.is_quantized_linear_name(mod_name):
                w = None if exp4._lookup_qad(qad_linears, mod_name) is not None else reader.get(k).to(compute_dev)
                text_writer.add_group(
                    _quantize_linear_with_fp8_state(mod_name, w, qad_linears, granularity=scale_granularity, device=compute_dev)
                )
                continue

        # Precision-critical non-quantized tensors (lm_head BF16, linear_attn.norm BF16, I64 PLE buffers, etc.)
        t = reader.get(k)
        if any(k.endswith(sfx) for sfx in exp4._I64_SUFFIXES):
            t = t.to(torch.int64)
        elif k.endswith(".linear_attn.A_log"):
            t = t.to(torch.float32) if t.dtype == torch.float32 else t.to(torch.bfloat16)
        else:
            t = t.to(torch.bfloat16)
        text_writer.add_group({k: t.contiguous()})

    reader.close()

    pending_shards = text_writer.close() + expert_writer.close()
    text_wmap = exp4._finalize_sharded_files(out_dir, pending_shards)
    weight_map.update(text_wmap)

    total_size = sum((out_dir / s).stat().st_size for s in set(weight_map.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    if create_vllm_view_dir is not None:
        create_vllm_fp8_view(
            out_dir,
            create_vllm_view_dir,
            scale_granularity=scale_granularity,
            vllm_quant_format=vllm_quant_format,
        )

    summary = {
        "out_dir": str(out_dir),
        "quant_method": quant_method,
        "scale_granularity": scale_granularity,
        "num_tensors": len(weight_map),
        "num_shards": len(set(weight_map.values())),
        "total_size_gb": round(total_size / (1024**3), 3),
        "ngram_rel_rmse_mean": (
            round(sum(s["rel_rmse"] for s in ngram_stats) / len(ngram_stats), 6) if ngram_stats else 0.0
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[export-fp8] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--qad-state", type=Path, default=None)
    ap.add_argument("--quant-method", choices=("modelopt", "compressed-tensors"), default="modelopt")
    ap.add_argument("--scale-granularity", choices=("per-channel", "per-tensor"), default="per-channel")
    ap.add_argument("--omit-ngram-scale", action="store_true")
    ap.add_argument("--keep-mtp", action="store_true")
    ap.add_argument("--max-shard-bytes", type=int, default=4 * (1024**3))
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--create-vllm-view", type=Path, default=None)
    ap.add_argument("--vllm-quant-format", choices=("auto", "compressed-tensors", "modelopt", "modelopt-per-channel"), default="auto")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    export_fp8_checkpoint(
        args.src_dir,
        args.out_dir,
        qad_state_path=args.qad_state,
        quant_method=args.quant_method,
        scale_granularity=args.scale_granularity,
        omit_ngram_scale=args.omit_ngram_scale,
        keep_mtp=args.keep_mtp,
        max_shard_bytes=args.max_shard_bytes,
        chat_template_path=args.chat_template,
        create_vllm_view_dir=args.create_vllm_view,
        vllm_quant_format=args.vllm_quant_format,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
