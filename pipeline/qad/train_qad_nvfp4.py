#!/usr/bin/env python3
"""3-Pass STE-NVFP4 QAD Trainer for Qwen4-35B-A3B (`qwen4_exp`) on a single 96 GB G4.

Modes:
  - `pass3a`: All dense linears (`self_attn`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`,
    `mlp.shared_expert`, `ple.key_proj`) as FP32 `FixedScaleQuant` STE masters + all
    40x256 routed experts' E4M3 block scales as trainable FP32 STE parameters
    (`FixedCodeScaleSTE`) with frozen packed `uint8` E2M1 codes.
  - `pass3b --layers 35-39`: Promotes 5-layer blocks of 256 routed experts (`35-39`, `30-34`, ..., `0-4`)
    (`gate_up_proj`, `down_proj`) to FP32 `FixedScaleQuant` STE masters initialized from
    the BF16 teacher via `project_into_cells(..., margin=0.95)` while keeping inactive
    layers packed NVFP4. Uses 8-bit AdamW (`bitsandbytes.optim.AdamW8bit` with fallback
    to `torch.optim.AdamW`). Dense linears stay frozen (`train_dense_in_pass3b=False`).
  - `pass3c-rollout`: Generates on-policy deep multi-turn student continuations from deep
    turn probes (turns 40..200+, physics-only context, `enable_thinking=True`,
    `detect_repetition_loop`), then caches BF16 teacher top-K logits on them.
  - `pass3c-train`: Runs final DAgger polish STE-NVFP4 QAD on cached rollout + replay shards.
  - `bscode-splash`: Merges `bscode` QSA LoRA into BF16 attention masters, re-runs tied
    `ws2` scale initialization, and runs STE-NVFP4 QAD recalibration on QSA attention +
    `shared_expert` + routed expert scales against cached `BF16 + bscode LoRA` logits.

Invariants:
  - Strictly pure `W4A16_NVFP4` (`bf16_ffn_layers=[]`, `GROUP=16`, tied `ws2`).
  - Forward `KL(teacher || student)` at `T=1.0` from sparse top-K + lumped tail logprob.
  - Single `.backward()` per micro-batch over summed vocab-chunk losses (`CHUNK=512`),
    never `.backward(retain_graph=True)` inside a vocab chunk loop under grad checkpointing.
  - Masters never initialized from decoded NVFP4 (anti-grid-center trap).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nvfp4_codec as tc  # noqa: E402
from qwen4_physics import (  # noqa: E402
    compute_physical_context_limit,
    compute_physics_max_tokens,
    detect_repetition_loop,
)
import cache_teacher_logits as ctl  # noqa: E402


# ---------------------------------------------------------------------------
# Layer & module discovery helpers
# ---------------------------------------------------------------------------

_DENSE_LAYER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("self_attn", re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")),
    ("linear_attn", re.compile(r"(?:^|\.)layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$")),
    ("shared_expert", re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$")),
    ("ple", re.compile(r"(?:^|\.)layers\.(\d+)\.ple\.(key_proj)$")),
)
_EXPERTS_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")


@dataclass(frozen=True)
class DenseTarget:
    name: str
    canonical_key: str
    layer_idx: int
    role: str
    leaf: str
    module: nn.Linear


@dataclass(frozen=True)
class ExpertTarget:
    name: str
    canonical_key: str
    layer_idx: int
    module: nn.Module


def parse_layer_spec(spec: str, num_layers: int) -> set[int]:
    """Parse layer selection like `'30-39'`, `'0,1,30-39'`, or `'all'`."""
    s = (spec or "").strip().lower()
    if not s:
        return set()
    if s == "all":
        return set(range(num_layers))
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid descending range {part!r}")
            for i in range(lo, hi + 1):
                if 0 <= i < num_layers:
                    out.add(i)
        else:
            idx = int(part)
            if 0 <= idx < num_layers:
                out.add(idx)
    return out


def _canonical_layer_key(name: str) -> str:
    m = re.search(r"(layers\.\d+\..+)$", name)
    return m.group(1) if m else name


def discover_qwen4_targets(model: nn.Module) -> tuple[list[DenseTarget], list[ExpertTarget], int]:
    """Find all NVFP4 target dense linears, routed MoE expert blocks, and total layer count."""
    dense: list[DenseTarget] = []
    experts: list[ExpertTarget] = []
    max_layer = -1

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            for role, pat in _DENSE_LAYER_PATTERNS:
                m = pat.search(name)
                if m:
                    layer_idx = int(m.group(1))
                    leaf = m.group(2)
                    max_layer = max(max_layer, layer_idx)
                    dense.append(
                        DenseTarget(
                            name=name,
                            canonical_key=_canonical_layer_key(name),
                            layer_idx=layer_idx,
                            role=role,
                            leaf=leaf,
                            module=mod,
                        )
                    )
                    break
        else:
            em = _EXPERTS_PATTERN.search(name)
            if em and hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
                layer_idx = int(em.group(1))
                max_layer = max(max_layer, layer_idx)
                experts.append(
                    ExpertTarget(
                        name=name,
                        canonical_key=_canonical_layer_key(name),
                        layer_idx=layer_idx,
                        module=mod,
                    )
                )

    num_layers = max_layer + 1 if max_layer >= 0 else 0
    return dense, experts, num_layers


# ---------------------------------------------------------------------------
# Batched 3D NVFP4 codec (matches torch_codec bit-for-bit per expert)
# ---------------------------------------------------------------------------


def batched_codes_for_3d(w3d: torch.Tensor, scale_fp32: torch.Tensor, ws2_vec: torch.Tensor) -> torch.Tensor:
    """Compute E2M1 codes for `[E, out, in]` weights under `[E, out, in//16]` scales and `[E]` `ws2`."""
    s = scale_fp32.repeat_interleave(tc.GROUP, dim=2) * ws2_vec.view(-1, 1, 1)
    x = torch.where(s > 0, w3d.float() / s, torch.zeros_like(w3d, dtype=torch.float32))
    idx = tc.round_e2m1_index(x.abs().clamp(max=6.0))
    sign = torch.signbit(x).to(torch.uint8)
    return idx.to(torch.uint8) | (sign << 3)


def batched_pack_3d(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.uint8)
    return (c[:, :, 1::2] << 4) | c[:, :, 0::2]


def batched_unpack_3d(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.uint8)
    out = torch.empty((p.shape[0], p.shape[1], p.shape[2] * 2), dtype=torch.uint8, device=p.device)
    out[:, :, 0::2] = p & 0xF
    out[:, :, 1::2] = p >> 4
    return out


def batched_decode_3d(packed: torch.Tensor, scale_bytes: torch.Tensor, ws2_vec: torch.Tensor) -> torch.Tensor:
    vals = _fast_nvfp4_unpack_vals(packed, torch.float32)
    s = tc.block_scales(scale_bytes).repeat_interleave(tc.GROUP, dim=2)
    return vals * s * ws2_vec.float().to(vals.device).view(-1, 1, 1)


def batched_encode_3d(w3d: torch.Tensor, method: str = "max") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ModelOpt NVFP4 encode for `[E, out, in]` experts (each expert has its own `ws2`; `gate_up_proj` ties gate+up)."""
    w = w3d.float()
    e, out_dim, width = w.shape
    if width % tc.GROUP:
        raise ValueError(f"width {width} is not a multiple of {tc.GROUP}")
    amax = w.abs().amax(dim=(1, 2))
    ws2_vec = torch.where(amax > 0, amax / (6.0 * tc.E4M3_MAX), torch.ones_like(amax))

    g = w.reshape(e, out_dim, width // tc.GROUP, tc.GROUP)
    peak = g.abs().amax(dim=-1)
    base = peak / (6.0 * ws2_vec.view(e, 1, 1))
    best = tc._e4m3(base)

    if method == "mse":
        err_best = None
        for m in tc.MSE_MULTIPLIERS:
            cand = tc._e4m3(base * m)
            codes_c = batched_codes_for_3d(w, cand, ws2_vec)
            q = batched_decode_3d(batched_pack_3d(codes_c), cand.to(torch.float8_e4m3fn), ws2_vec).reshape(g.shape)
            err = (q - g).pow(2).sum(dim=-1)
            if err_best is None:
                best, err_best = cand, err
            else:
                take = err < err_best
                best = torch.where(take, cand, best)
                err_best = torch.where(take, err, err_best)
    elif method != "max":
        raise ValueError(f"unknown method {method!r}")

    best = torch.where(peak > 0, best, torch.ones_like(best))
    best = torch.where(best > 0, best, torch.full_like(best, 2.0**-9))
    codes = batched_codes_for_3d(w, best, ws2_vec)
    return batched_pack_3d(codes), best.to(torch.float8_e4m3fn), ws2_vec


def batched_project_into_cells_3d(
    target3d: torch.Tensor,
    codes3d: torch.Tensor,
    scale_fp32: torch.Tensor,
    ws2_vec: torch.Tensor,
    margin: float = 0.95,
) -> torch.Tensor:
    """Vectorized `torch_codec.project_into_cells` across `[E, out, in]` routed experts."""
    s = scale_fp32.repeat_interleave(tc.GROUP, dim=2) * ws2_vec.float().to(codes3d.device).view(-1, 1, 1)
    lut = tc._lut(codes3d.device)
    mids = torch.tensor(tc._MID, dtype=torch.float32, device=codes3d.device)
    idx = (codes3d & 7).long()
    neg = ((codes3d >> 3) & 1).bool()
    v = lut[idx]
    lo = torch.where(idx > 0, mids[(idx - 1).clamp(min=0)], torch.zeros_like(v))
    hi = torch.where(idx < 7, mids[idx.clamp(max=len(tc._MID) - 1)], v)
    xt = torch.where(s > 0, target3d.float() / s, torch.zeros_like(s))
    mag = torch.where(neg, -xt, xt)
    mag = torch.minimum(torch.maximum(mag, v - margin * (v - lo)), v + margin * (hi - v))
    mag = torch.where(idx == 0, mag.clamp(min=0.0), mag)
    return torch.where(neg, -mag, mag) * s


def compute_tied_dense_ws2(dense_targets: Sequence[DenseTarget], weight_map: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Compute tied `ws2` per canonical dense linear (`q/k/v` share max `ws2`; `shared_expert` `gate/up` share max `ws2`)."""
    by_layer_role: dict[tuple[int, str], dict[str, DenseTarget]] = {}
    for dt in dense_targets:
        by_layer_role.setdefault((dt.layer_idx, dt.role), {})[dt.leaf] = dt

    ws2_out: dict[str, float] = {}
    for (_, role), group in by_layer_role.items():
        if role == "self_attn":
            qkv = [group[k] for k in ("q_proj", "k_proj", "v_proj") if k in group]
            if qkv:
                tied = max(tc.tensor_scale(weight_map[dt.canonical_key]) for dt in qkv)
                for dt in qkv:
                    ws2_out[dt.canonical_key] = tied
            if "o_proj" in group:
                dt = group["o_proj"]
                ws2_out[dt.canonical_key] = tc.tensor_scale(weight_map[dt.canonical_key])
        elif role == "shared_expert":
            gu = [group[k] for k in ("gate_proj", "up_proj") if k in group]
            if gu:
                tied = max(tc.tensor_scale(weight_map[dt.canonical_key]) for dt in gu)
                for dt in gu:
                    ws2_out[dt.canonical_key] = tied
            if "down_proj" in group:
                dt = group["down_proj"]
                ws2_out[dt.canonical_key] = tc.tensor_scale(weight_map[dt.canonical_key])
        else:
            for dt in group.values():
                ws2_out[dt.canonical_key] = tc.tensor_scale(weight_map[dt.canonical_key])
    return ws2_out


# ---------------------------------------------------------------------------
# STE Fake-Quantization Modules
# ---------------------------------------------------------------------------


_NVFP4_BYTE_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_NVFP4_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_NVFP4_MID_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_nvfp4_byte_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (dev, dtype)
    lut = _NVFP4_BYTE_LUT_CACHE.get(key)
    if lut is None or lut.device != dev or lut.dtype != dtype:
        b = torch.arange(256, dtype=torch.uint8, device=dev)
        nibbles = torch.stack((b & 0xF, b >> 4), dim=-1)
        lut = tc.signed_values(nibbles).to(dtype)
        _NVFP4_BYTE_LUT_CACHE[key] = lut
    return lut


def _fast_nvfp4_unpack_vals(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Fast 1-kernel byte-pair LUT unpack for packed `uint8` E2M1 codes."""
    lut = _get_nvfp4_byte_lut(packed.device, dtype)
    return lut[packed.to(torch.int64)].reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _get_nvfp4_e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _NVFP4_E2M1_LUT_CACHE.get(device)
    if lut is None or lut.device != device:
        lut = torch.tensor(tc.E2M1_VALUES, dtype=torch.float32, device=device)
        _NVFP4_E2M1_LUT_CACHE[device] = lut
    return lut


def _get_nvfp4_mid_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    mids = _NVFP4_MID_LUT_CACHE.get(key)
    if mids is None or mids.device != device or mids.dtype != dtype:
        mids = torch.tensor(tc._MID, dtype=dtype, device=device)
        _NVFP4_MID_LUT_CACHE[key] = mids
    return mids


def _nvfp4_ste_master_weight(
    master_e: torch.Tensor,
    scale_e: torch.Tensor,
    ws2_e: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    s = scale_e.repeat_interleave(tc.GROUP, dim=1) * ws2_e
    x = torch.where(s > 0, master_e.float() / s, torch.zeros_like(master_e, dtype=torch.float32))
    mag = x.abs().clamp(max=6.0)
    mids = _get_nvfp4_mid_lut(mag.device, mag.dtype)
    idx = torch.bucketize(mag, mids)
    tie = (idx < len(tc._MID)) & (mag == mids[idx.clamp(max=len(tc._MID) - 1)]) & (idx % 2 == 1)
    idx = idx + tie.long()
    e2m1_lut = _get_nvfp4_e2m1_lut(master_e.device)
    vals = (1.0 - 2.0 * torch.signbit(x).float()) * e2m1_lut[idx]
    return (vals * s).to(dtype)


def _nvfp4_ste_scale_weight(
    scale_master_e: torch.Tensor,
    packed_e: torch.Tensor,
    ws2_e: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_q = scale_master_e.clamp(min=2.0**-9, max=tc.E4M3_MAX).to(torch.float8_e4m3fn).float()
    vals = _fast_nvfp4_unpack_vals(packed_e, torch.float32)
    w = (vals * s_q.repeat_interleave(tc.GROUP, dim=-1) * ws2_e).to(dtype)
    return w, vals


def _nvfp4_packed_weight(
    packed_e: torch.Tensor,
    scale_e: torch.Tensor,
    ws2_e: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    vals = _fast_nvfp4_unpack_vals(packed_e, torch.float32)
    s = tc.block_scales(scale_e).repeat_interleave(tc.GROUP, dim=1)
    return (vals * s * ws2_e).to(dtype)


def _route_tokens_by_expert(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[tuple[int, int, int], ...]] | None:
    """Single-shot token routing across experts using one argsort + bincount + `.tolist()` sync."""
    hs_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    n_tokens = hs_2d.shape[0]
    if n_tokens == 0 or top_k_index.numel() == 0:
        return None

    with torch.no_grad():
        flat_e = top_k_index.reshape(-1).long()
        valid = (flat_e >= 0) & (flat_e < num_experts)
        e_clamped = torch.where(valid, flat_e, num_experts)
        order = torch.argsort(e_clamped, stable=False)
        counts = torch.bincount(e_clamped, minlength=num_experts + 1)
        counts_list = counts[:num_experts].tolist()

    total_valid = sum(counts_list)
    if total_valid == 0:
        return None

    active_pairs_list: list[tuple[int, int, int]] = []
    offset = 0
    for e_idx, cnt in enumerate(counts_list):
        if cnt > 0:
            active_pairs_list.append((e_idx, offset, offset + cnt))
            offset += cnt
    active_pairs = tuple(active_pairs_list)

    k_top = flat_e.numel() // n_tokens
    with torch.no_grad():
        valid_order = order[:total_valid]
        flat_tok = (
            torch.arange(n_tokens, device=hs_2d.device, dtype=torch.long)
            .unsqueeze(1)
            .expand(n_tokens, k_top)
            .reshape(-1)
        )
        sorted_tok = flat_tok.index_select(0, valid_order)

    x_sorted = hs_2d.index_select(0, sorted_tok)
    sorted_w = top_k_weights.reshape(-1).index_select(0, valid_order)
    return x_sorted, sorted_w, sorted_tok, active_pairs


def _experts_mlp_forward_slice(
    x_e: torch.Tensor,
    w_e: torch.Tensor,
    w_gu_e: torch.Tensor,
    w_dn_e: torch.Tensor,
    act_fn: nn.Module,
) -> torch.Tensor:
    gate, up = F.linear(x_e, w_gu_e).chunk(2, dim=-1)
    cur = F.linear(act_fn(gate) * up, w_dn_e)
    return (cur * w_e.unsqueeze(-1)).to(x_e.dtype)


def _experts_mlp_backward_slice(
    x_e: torch.Tensor,
    w_e: torch.Tensor,
    w_gu_e: torch.Tensor,
    w_dn_e: torch.Tensor,
    grad_y_e: torch.Tensor,
    act_fn: nn.Module,
    *,
    need_x: bool,
    need_w: bool,
    need_gu_w: bool,
    need_dn_w: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    gate, up = F.linear(x_e, w_gu_e).chunk(2, dim=-1)
    if act_fn.__class__.__name__ in ("SiLU", "SiLUActivation"):
        g_f = gate.float()
        sig = torch.sigmoid(g_f)
        act_gate = (g_f * sig).to(gate.dtype)
        dsilu = sig * (1.0 + g_f * (1.0 - sig))
    else:
        act_gate = act_fn(gate)
        dsilu = None
    hidden = act_gate * up
    dn = F.linear(hidden, w_dn_e) if need_w else None

    calc_dtype = torch.promote_types(x_e.dtype, w_e.dtype)
    grad_y_c = grad_y_e.to(calc_dtype)
    grad_w_e = (grad_y_c * dn.to(calc_dtype)).sum(dim=-1).to(w_e.dtype) if need_w else None
    if not (need_x or need_gu_w or need_dn_w):
        return None, grad_w_e, None, None

    grad_dn = (grad_y_c * w_e.to(calc_dtype).unsqueeze(-1)).to(x_e.dtype)
    grad_w_dn_e = (grad_dn.t() @ hidden) if need_dn_w else None
    if not (need_x or need_gu_w):
        return None, grad_w_e, None, grad_w_dn_e

    grad_hidden = grad_dn @ w_dn_e
    grad_act_gate = grad_hidden * up
    grad_up = grad_hidden * act_gate

    if dsilu is not None:
        grad_gate = (grad_act_gate.float() * dsilu).to(gate.dtype)
    else:
        with torch.enable_grad():
            g_req = gate.detach().requires_grad_(True)
            act_out = act_fn(g_req)
            (grad_gate,) = torch.autograd.grad(act_out, g_req, grad_act_gate, allow_unused=True)
            if grad_gate is None:
                grad_gate = torch.zeros_like(gate)

    grad_gu = torch.cat((grad_gate, grad_up), dim=-1)
    grad_x_e = (grad_gu @ w_gu_e) if need_x else None
    grad_w_gu_e = (grad_gu.t() @ x_e) if need_gu_w else None
    return grad_x_e, grad_w_e, grad_w_gu_e, grad_w_dn_e


class FixedCodeScaleSTE(torch.autograd.Function):
    """STE over per-block E4M3 scales with frozen packed `uint8` E2M1 codes and `ws2`."""

    @staticmethod
    def forward(ctx, scale_master: torch.Tensor, packed_codes: torch.Tensor, ws2: float) -> torch.Tensor:
        s_q = scale_master.clamp(min=2.0**-9, max=tc.E4M3_MAX).to(torch.float8_e4m3fn).float()
        vals = _fast_nvfp4_unpack_vals(packed_codes, torch.float32)
        ctx.save_for_backward(packed_codes)
        ctx.ws2 = float(ws2)
        return vals * s_q.repeat_interleave(tc.GROUP, dim=-1) * float(ws2)

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        (packed_codes,) = ctx.saved_tensors
        vals = _fast_nvfp4_unpack_vals(packed_codes, torch.float32)
        g_blocks = (grad_w.float() * vals).reshape(*vals.shape[:-1], vals.shape[-1] // tc.GROUP, tc.GROUP)
        grad_scale = g_blocks.sum(dim=-1) * ctx.ws2
        return grad_scale, None, None


class _NVFP4ExpertsSteScalesFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for `NVFP4Experts` in `ste_scales` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_scale_master: torch.Tensor,
        dn_scale_master: torch.Tensor,
        gu_packed: torch.Tensor,
        dn_packed: torch.Tensor,
        gu_ws2: torch.Tensor,
        dn_ws2: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e, _ = _nvfp4_ste_scale_weight(gu_scale_master[e], gu_packed[e], gu_ws2[e], dtype)
            w_dn_e, _ = _nvfp4_ste_scale_weight(dn_scale_master[e], dn_packed[e], dn_ws2[e], dtype)
            y_sorted[s0:s1] = _experts_mlp_forward_slice(x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn)
        ctx.save_for_backward(
            x_sorted, sorted_w, gu_scale_master, dn_scale_master, gu_packed, dn_packed, gu_ws2, dn_ws2
        )
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_scale_master, dn_scale_master, gu_packed, dn_packed, gu_ws2, dn_ws2 = ctx.saved_tensors
        need_x, need_w, need_gu, need_dn = ctx.needs_input_grad[:4]
        if not (need_x or need_w or need_gu or need_dn):
            return (None,) * 10

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        grad_gu = torch.zeros_like(gu_scale_master) if need_gu else None
        grad_dn = torch.zeros_like(dn_scale_master) if need_dn else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e, vals_gu = _nvfp4_ste_scale_weight(gu_scale_master[e], gu_packed[e], gu_ws2[e], dtype)
            w_dn_e, vals_dn = _nvfp4_ste_scale_weight(dn_scale_master[e], dn_packed[e], dn_ws2[e], dtype)
            gx_e, gw_e, gw_gu_e, gw_dn_e = _experts_mlp_backward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, grad_y[s0:s1], ctx.act_fn,
                need_x=need_x, need_w=need_w, need_gu_w=need_gu, need_dn_w=need_dn,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
            if need_gu:
                g_blk = (gw_gu_e.float() * vals_gu).reshape(*vals_gu.shape[:-1], vals_gu.shape[-1] // tc.GROUP, tc.GROUP)
                grad_gu[e] = (g_blk.sum(dim=-1) * gu_ws2[e]).to(grad_gu.dtype)
            if need_dn:
                g_blk = (gw_dn_e.float() * vals_dn).reshape(*vals_dn.shape[:-1], vals_dn.shape[-1] // tc.GROUP, tc.GROUP)
                grad_dn[e] = (g_blk.sum(dim=-1) * dn_ws2[e]).to(grad_dn.dtype)
        return grad_x, grad_w, grad_gu, grad_dn, None, None, None, None, None, None


class _NVFP4ExpertsSteMastersFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for `NVFP4Experts` in `ste_masters` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_master: torch.Tensor,
        dn_master: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_scale: torch.Tensor,
        gu_ws2: torch.Tensor,
        dn_ws2: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e = _nvfp4_ste_master_weight(gu_master[e], gu_scale[e], gu_ws2[e], dtype)
            w_dn_e = _nvfp4_ste_master_weight(dn_master[e], dn_scale[e], dn_ws2[e], dtype)
            y_sorted[s0:s1] = _experts_mlp_forward_slice(x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn)
        ctx.save_for_backward(x_sorted, sorted_w, gu_master, dn_master, gu_scale, dn_scale, gu_ws2, dn_ws2)
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_master, dn_master, gu_scale, dn_scale, gu_ws2, dn_ws2 = ctx.saved_tensors
        need_x, need_w, need_gu, need_dn = ctx.needs_input_grad[:4]
        if not (need_x or need_w or need_gu or need_dn):
            return (None,) * 10

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        grad_gu = torch.zeros_like(gu_master) if need_gu else None
        grad_dn = torch.zeros_like(dn_master) if need_dn else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e = _nvfp4_ste_master_weight(gu_master[e], gu_scale[e], gu_ws2[e], dtype)
            w_dn_e = _nvfp4_ste_master_weight(dn_master[e], dn_scale[e], dn_ws2[e], dtype)
            gx_e, gw_e, gw_gu_e, gw_dn_e = _experts_mlp_backward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, grad_y[s0:s1], ctx.act_fn,
                need_x=need_x, need_w=need_w, need_gu_w=need_gu, need_dn_w=need_dn,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
            if need_gu:
                grad_gu[e] = gw_gu_e.to(grad_gu.dtype)
            if need_dn:
                grad_dn[e] = gw_dn_e.to(grad_dn.dtype)
        return grad_x, grad_w, grad_gu, grad_dn, None, None, None, None, None, None


class _NVFP4ExpertsPackedFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for frozen `NVFP4Experts` in `packed` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_packed: torch.Tensor,
        dn_packed: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_scale: torch.Tensor,
        gu_ws2: torch.Tensor,
        dn_ws2: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e = _nvfp4_packed_weight(gu_packed[e], gu_scale[e], gu_ws2[e], dtype)
            w_dn_e = _nvfp4_packed_weight(dn_packed[e], dn_scale[e], dn_ws2[e], dtype)
            y_sorted[s0:s1] = _experts_mlp_forward_slice(x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn)
        ctx.save_for_backward(x_sorted, sorted_w, gu_packed, dn_packed, gu_scale, dn_scale, gu_ws2, dn_ws2)
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_packed, dn_packed, gu_scale, dn_scale, gu_ws2, dn_ws2 = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        if not (need_x or need_w):
            return (None,) * 10

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e = _nvfp4_packed_weight(gu_packed[e], gu_scale[e], gu_ws2[e], dtype)
            w_dn_e = _nvfp4_packed_weight(dn_packed[e], dn_scale[e], dn_ws2[e], dtype)
            gx_e, gw_e, _, _ = _experts_mlp_backward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, grad_y[s0:s1], ctx.act_fn,
                need_x=need_x, need_w=need_w, need_gu_w=False, need_dn_w=False,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
        return grad_x, grad_w, None, None, None, None, None, None, None, None


class NVFP4MasterLinear(nn.Module):
    """Dense Linear with FP32 master + frozen E4M3 block scales via `FixedScaleQuant` STE."""

    def __init__(
        self,
        master: torch.Tensor,
        scale_fp32: torch.Tensor,
        ws2: float,
        start_codes: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.qad_master = nn.Parameter(master.float(), requires_grad=True)
        self.register_buffer("qad_scale", scale_fp32.float())
        self.ws2 = float(ws2)
        self.register_buffer("start_codes", start_codes.to(torch.uint8))
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = tc.FixedScaleQuant.apply(self.qad_master, self.qad_scale, self.ws2).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def code_flip_counts(self) -> tuple[int, int]:
        cur = tc.codes_for(self.qad_master.detach(), self.qad_scale, self.ws2)
        c0 = torch.where((self.start_codes & 7) == 0, torch.zeros_like(self.start_codes), self.start_codes)
        c1 = torch.where((cur & 7) == 0, torch.zeros_like(cur), cur)
        return int((c1 != c0).sum()), int(c0.numel())


class PackedNVFP4Linear(nn.Module):
    """Frozen packed W4A16_NVFP4 dense Linear (~0.5625 bytes/param)."""

    def __init__(
        self,
        packed: torch.Tensor,
        scale_e4m3: torch.Tensor,
        ws2: float,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("packed", packed.to(torch.uint8))
        self.register_buffer("scale", scale_e4m3.to(torch.float8_e4m3fn))
        self.ws2 = float(ws2)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            w = tc.decode(self.packed, self.scale, self.ws2).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class NVFP4Experts(nn.Module):
    """Drop-in replacement for `Qwen4ExpTextExperts` supporting `ste_masters`, `ste_scales`, and `packed`."""

    def __init__(
        self,
        mode: str,
        act_fn: nn.Module,
        *,
        gu_ws2: torch.Tensor,
        dn_ws2: torch.Tensor,
        gu_master: torch.Tensor | None = None,
        dn_master: torch.Tensor | None = None,
        gu_scale: torch.Tensor | None = None,
        dn_scale: torch.Tensor | None = None,
        gu_packed: torch.Tensor | None = None,
        dn_packed: torch.Tensor | None = None,
        gu_start_codes: torch.Tensor | None = None,
        dn_start_codes: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("ste_masters", "ste_scales", "packed"):
            raise ValueError(f"Unknown expert mode {mode!r}")
        self.mode = mode
        self.act_fn = act_fn
        self.num_experts = int(gu_ws2.shape[0])
        self.register_buffer("gu_ws2", gu_ws2.float())
        self.register_buffer("dn_ws2", dn_ws2.float())

        if mode == "ste_masters":
            assert gu_master is not None and dn_master is not None
            assert gu_scale is not None and dn_scale is not None
            self.gu_master = nn.Parameter(gu_master.float(), requires_grad=True)
            self.dn_master = nn.Parameter(dn_master.float(), requires_grad=True)
            self.register_buffer("gu_scale", gu_scale.float())
            self.register_buffer("dn_scale", dn_scale.float())
            if gu_start_codes is not None:
                self.register_buffer("gu_start_codes", gu_start_codes.to(torch.uint8))
                self.register_buffer("dn_start_codes", dn_start_codes.to(torch.uint8))
        elif mode == "ste_scales":
            assert gu_packed is not None and dn_packed is not None
            assert gu_scale is not None and dn_scale is not None
            self.register_buffer("gu_packed", gu_packed.to(torch.uint8))
            self.register_buffer("dn_packed", dn_packed.to(torch.uint8))
            self.gu_scale_master = nn.Parameter(gu_scale.float(), requires_grad=True)
            self.dn_scale_master = nn.Parameter(dn_scale.float(), requires_grad=True)
            self.register_buffer("gu_start_scale", gu_scale.to(torch.float8_e4m3fn))
            self.register_buffer("dn_start_scale", dn_scale.to(torch.float8_e4m3fn))
        else:
            assert gu_packed is not None and dn_packed is not None
            assert gu_scale is not None and dn_scale is not None
            self.register_buffer("gu_packed", gu_packed.to(torch.uint8))
            self.register_buffer("dn_packed", dn_packed.to(torch.uint8))
            self.register_buffer("gu_scale", gu_scale.to(torch.float8_e4m3fn))
            self.register_buffer("dn_scale", dn_scale.to(torch.float8_e4m3fn))

    def _expert_weights(self, idx: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "ste_masters":
            w_gu = tc.FixedScaleQuant.apply(self.gu_master[idx], self.gu_scale[idx], float(self.gu_ws2[idx])).to(dtype)
            w_dn = tc.FixedScaleQuant.apply(self.dn_master[idx], self.dn_scale[idx], float(self.dn_ws2[idx])).to(dtype)
            return w_gu, w_dn
        if self.mode == "ste_scales":
            w_gu = FixedCodeScaleSTE.apply(self.gu_scale_master[idx], self.gu_packed[idx], float(self.gu_ws2[idx])).to(dtype)
            w_dn = FixedCodeScaleSTE.apply(self.dn_scale_master[idx], self.dn_packed[idx], float(self.dn_ws2[idx])).to(dtype)
            return w_gu, w_dn
        with torch.no_grad():
            w_gu = _nvfp4_packed_weight(self.gu_packed[idx], self.gu_scale[idx], self.gu_ws2[idx], dtype)
            w_dn = _nvfp4_packed_weight(self.dn_packed[idx], self.dn_scale[idx], self.dn_ws2[idx], dtype)
        return w_gu, w_dn

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        routed = _route_tokens_by_expert(hidden_states, top_k_index, top_k_weights, self.num_experts)
        if routed is None:
            return torch.zeros_like(hidden_states)
        x_sorted, sorted_w, sorted_tok, active_pairs = routed

        if self.mode == "ste_masters":
            y_sorted = _NVFP4ExpertsSteMastersFn.apply(
                x_sorted,
                sorted_w,
                self.gu_master,
                self.dn_master,
                self.gu_scale,
                self.dn_scale,
                self.gu_ws2,
                self.dn_ws2,
                active_pairs,
                self.act_fn,
            )
        elif self.mode == "ste_scales":
            y_sorted = _NVFP4ExpertsSteScalesFn.apply(
                x_sorted,
                sorted_w,
                self.gu_scale_master,
                self.dn_scale_master,
                self.gu_packed,
                self.dn_packed,
                self.gu_ws2,
                self.dn_ws2,
                active_pairs,
                self.act_fn,
            )
        else:
            y_sorted = _NVFP4ExpertsPackedFn.apply(
                x_sorted,
                sorted_w,
                self.gu_packed,
                self.dn_packed,
                self.gu_scale,
                self.dn_scale,
                self.gu_ws2,
                self.dn_ws2,
                active_pairs,
                self.act_fn,
            )

        out = torch.zeros(
            (hidden_states.numel() // hidden_states.shape[-1], hidden_states.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        out.index_add_(0, sorted_tok, y_sorted.to(hidden_states.dtype))
        return out.reshape_as(hidden_states)

    @torch.no_grad()
    def code_flip_counts(self) -> tuple[int, int]:
        if self.mode != "ste_masters" or not hasattr(self, "gu_start_codes"):
            return 0, 0
        diff = tot = 0
        for master, scale, ws2, c0 in (
            (self.gu_master, self.gu_scale, self.gu_ws2, self.gu_start_codes),
            (self.dn_master, self.dn_scale, self.dn_ws2, self.dn_start_codes),
        ):
            cur = batched_codes_for_3d(master.detach(), scale, ws2)
            a = torch.where((c0 & 7) == 0, torch.zeros_like(c0), c0)
            b = torch.where((cur & 7) == 0, torch.zeros_like(cur), cur)
            diff += int((a != b).sum())
            tot += int(a.numel())
        return diff, tot

    @torch.no_grad()
    def scale_flip_counts(self) -> tuple[int, int]:
        if self.mode != "ste_scales":
            return 0, 0
        diff = tot = 0
        for s_m, s0 in ((self.gu_scale_master, self.gu_start_scale), (self.dn_scale_master, self.dn_start_scale)):
            cur = s_m.detach().clamp(min=2.0**-9, max=tc.E4M3_MAX).to(torch.float8_e4m3fn)
            diff += int((cur.view(torch.uint8) != s0.view(torch.uint8)).sum())
            tot += int(s0.numel())
        return diff, tot

    @torch.no_grad()
    def export_nvfp4_3d(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.mode == "ste_masters":
            gu_c = batched_codes_for_3d(self.gu_master.detach(), self.gu_scale, self.gu_ws2)
            dn_c = batched_codes_for_3d(self.dn_master.detach(), self.dn_scale, self.dn_ws2)
            return {
                "gate_up_proj": (batched_pack_3d(gu_c).cpu(), self.gu_scale.to(torch.float8_e4m3fn).cpu(), self.gu_ws2.cpu()),
                "down_proj": (batched_pack_3d(dn_c).cpu(), self.dn_scale.to(torch.float8_e4m3fn).cpu(), self.dn_ws2.cpu()),
            }
        if self.mode == "ste_scales":
            gu_s = self.gu_scale_master.detach().clamp(min=2.0**-9, max=tc.E4M3_MAX).to(torch.float8_e4m3fn)
            dn_s = self.dn_scale_master.detach().clamp(min=2.0**-9, max=tc.E4M3_MAX).to(torch.float8_e4m3fn)
            return {
                "gate_up_proj": (self.gu_packed.cpu(), gu_s.cpu(), self.gu_ws2.cpu()),
                "down_proj": (self.dn_packed.cpu(), dn_s.cpu(), self.dn_ws2.cpu()),
            }
        return {
            "gate_up_proj": (self.gu_packed.cpu(), self.gu_scale.cpu(), self.gu_ws2.cpu()),
            "down_proj": (self.dn_packed.cpu(), self.dn_scale.cpu(), self.dn_ws2.cpu()),
        }


# ---------------------------------------------------------------------------
# Sparse Top-K + Lumped Tail KL Loss & Single-Backward Chunking
# ---------------------------------------------------------------------------


def sparse_topk_kl_chunk(
    hs_chunk: torch.Tensor,
    lm_head_w: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    tail_logprob: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward `KL(teacher || student)` at `T=1.0` from sparse top-K + lumped tail logprobs."""
    hc = hs_chunk if hs_chunk.dtype == lm_head_w.dtype else hs_chunk.to(lm_head_w.dtype)
    logits = F.linear(hc, lm_head_w).float()
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)

    idx = topk_ids.long()
    s_topk_lp = logits.gather(-1, idx) - log_z

    t_topk_lp = topk_logprobs.float()
    t_topk_p = torch.where(torch.isfinite(t_topk_lp), t_topk_lp.exp(), torch.zeros_like(t_topk_lp))
    safe_t_topk_lp = torch.where(t_topk_p > 0, t_topk_lp, torch.zeros_like(t_topk_lp))
    topk_kl = (t_topk_p * (safe_t_topk_lp - s_topk_lp)).sum(dim=-1)

    if idx.shape[-1] < logits.shape[-1]:
        masked_logits = logits.scatter(-1, idx, float("-inf"))
        s_tail_lp = torch.logsumexp(masked_logits, dim=-1) - log_z.squeeze(-1)
        t_tail_lp = tail_logprob.float()
        t_tail_p = torch.where(torch.isfinite(t_tail_lp), t_tail_lp.exp(), torch.zeros_like(t_tail_lp))
        safe_t_tail_lp = torch.where(t_tail_p > 0, t_tail_lp, torch.zeros_like(t_tail_lp))
        safe_s_tail_lp = torch.where(t_tail_p > 0, s_tail_lp, torch.zeros_like(s_tail_lp))
        tail_kl = t_tail_p * (safe_t_tail_lp - safe_s_tail_lp)
    else:
        tail_kl = torch.zeros_like(topk_kl)

    with torch.no_grad():
        t_top1 = idx.gather(-1, t_topk_lp.argmax(dim=-1, keepdim=True)).squeeze(-1)
        hits = (logits.argmax(dim=-1) == t_top1).sum().to(torch.float32)

    return (topk_kl + tail_kl).sum(), hits


def compute_chunked_sparse_kl_loss(
    student: nn.Module,
    sample: Mapping[str, torch.Tensor],
    device: torch.device | str,
    *,
    vocab_chunk: int = 512,
    checkpoint_chunks: bool = True,
) -> tuple[torch.Tensor | None, int, float]:
    """Single-backward chunked sparse KL over all scored positions of one sample.

    Accumulates ONE scalar `loss_sum` across vocab chunks (`CHUNK=512`) so the caller
    executes ONE `.backward()`, avoiding the multi-backward trap under grad checkpointing.
    """
    dev = torch.device(device)
    input_ids = sample["input_ids"].to(device=dev, dtype=torch.long)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    pos = ctl.scored_positions(sample["loss_mask"])
    n_scored = len(pos)
    if n_scored == 0:
        return None, 0, 0.0

    pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
    topk_ids = sample["topk_ids"].to(device=dev)
    topk_lp = sample["topk_logprobs"].to(device=dev)
    tail_lp = sample["tail_logprob"].to(device=dev)
    if topk_ids.shape[0] != n_scored:
        raise ValueError(f"Mismatch: scored positions {n_scored} != topk_ids rows {topk_ids.shape[0]}")

    backbone, lm_head = ctl.get_backbone_and_lm_head(student)
    out = backbone(input_ids=input_ids, use_cache=False)
    hs = out.last_hidden_state[0, pos_t, :] if hasattr(out, "last_hidden_state") else out[0][0, pos_t, :]
    del out

    lm_w = lm_head.weight
    loss_sum: torch.Tensor | None = None
    hits_total = 0.0

    for start in range(0, n_scored, vocab_chunk):
        end = min(n_scored, start + vocab_chunk)
        hc = hs[start:end]
        ic = topk_ids[start:end]
        lpc = topk_lp[start:end]
        tlc = tail_lp[start:end]

        if checkpoint_chunks and hc.requires_grad:
            loss_c, hits_c = torch_checkpoint(
                lambda h, i, lp, tl: sparse_topk_kl_chunk(h, lm_w, i, lp, tl),
                hc,
                ic,
                lpc,
                tlc,
                use_reentrant=False,
            )
        else:
            loss_c, hits_c = sparse_topk_kl_chunk(hc, lm_w, ic, lpc, tlc)

        loss_sum = loss_c if loss_sum is None else (loss_sum + loss_c)
        hits_total += float(hits_c.detach())

    return loss_sum, n_scored, hits_total


# ---------------------------------------------------------------------------
# LoRA merging (`bscode-splash`) + PTQ state management + Wrapping
# ---------------------------------------------------------------------------


def _resolve_lora_dir(lora_dir: str | Path) -> Path:
    p = Path(lora_dir)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(lora_dir)))


def load_bscode_lora_deltas(lora_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load QSA `self_attn.{q,k,v,o}_proj` LoRA `alpha/r * (B @ A)` deltas keyed by `layers.{i}.self_attn.{proj}`."""
    from safetensors.torch import load_file

    resolved = _resolve_lora_dir(lora_dir)
    cfg = json.loads((resolved / "adapter_config.json").read_text(encoding="utf-8"))
    default_r = float(cfg.get("r") or 32)
    default_alpha = float(cfg.get("lora_alpha") or 64.0)
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    raw = load_file(str(resolved / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        m = re.search(r"(layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj))\.(lora_A|lora_B)(?:\.default)?\.weight$", k)
        if not m:
            continue
        ckey, kind = m.group(1), m.group(2)
        pairs.setdefault(ckey, {})[kind] = v

    deltas: dict[str, torch.Tensor] = {}
    for ckey, ab in pairs.items():
        if "lora_A" not in ab or "lora_B" not in ab:
            continue
        r = float(rank_pattern.get(ckey, ab["lora_A"].shape[0] or default_r))
        alpha = float(alpha_pattern.get(ckey, default_alpha))
        scale = alpha / max(1.0, r)
        deltas[ckey] = (ab["lora_B"].float() @ ab["lora_A"].float()) * scale
    return deltas


def load_ptq_state(ptq_dir: Path | None) -> dict[str, Any]:
    """Load PTQ/QAD state from either `nvfp4_state.pt`, `qad_state.pt`, or `init_awq_mse_nvfp4` dir."""
    if ptq_dir is None:
        return {}
    p = Path(ptq_dir)
    raw: dict[str, Any] = {}
    if p.is_file():
        raw = torch.load(p, map_location="cpu", weights_only=False)
    elif (p / "nvfp4_state.pt").is_file():
        raw = torch.load(p / "nvfp4_state.pt", map_location="cpu", weights_only=False)
    elif (p / "qad_state.pt").is_file():
        raw = torch.load(p / "qad_state.pt", map_location="cpu", weights_only=False)
    elif (p / "manifest.json").is_file():
        from init_awq_mse_nvfp4 import load_qad_state

        raw = load_qad_state(p)
    else:
        return {}

    if "quantized_linears" not in raw and "quantized_experts_3d" not in raw:
        return raw

    # Normalize `qwen4_nvfp4_qad_state_v1` schema into canonical layer keys
    norm: dict[str, Any] = {}
    for k, entry in (raw.get("quantized_linears") or {}).items():
        ckey = _canonical_layer_key(k)
        norm[ckey] = {
            "packed": entry["weight"],
            "scale": entry["weight_scale"],
            "ws2": float(entry["weight_scale_2"].reshape(-1)[0]),
        }
    for k, entry in (raw.get("quantized_experts_3d") or {}).items():
        ckey = _canonical_layer_key(k)
        gu_packed = torch.cat([entry["gate_weight"], entry["up_weight"]], dim=1)
        gu_scale = torch.cat([entry["gate_weight_scale"], entry["up_weight_scale"]], dim=1)
        norm[f"{ckey}.gate_up_proj"] = {
            "packed": gu_packed,
            "scale": gu_scale,
            "ws2": entry["gate_weight_scale_2"],
        }
        norm[f"{ckey}.down_proj"] = {
            "packed": entry["down_weight"],
            "scale": entry["down_weight_scale"],
            "ws2": entry["down_weight_scale_2"],
        }
    return norm


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parent_path, _, attr = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr, new_mod)


def _enable_grad_ckpt(model: nn.Module) -> str:
    for mod in (model, getattr(model, "model", None), getattr(getattr(model, "model", None), "language_model", None)):
        if mod is not None and getattr(mod, "config", None) is not None:
            mod.config.use_cache = False
            if hasattr(mod.config, "text_config") and mod.config.text_config is not None:
                mod.config.text_config.use_cache = False

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    route = "none"
    if getattr(base, "supports_gradient_checkpointing", False) and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        route = "hf"
    else:
        for path in ("model.language_model.layers", "model.layers", "backbone.layers", "layers"):
            node: Any = base
            for part in path.split("."):
                node = getattr(node, part, None)
                if node is None:
                    break
            if isinstance(node, nn.ModuleList) and len(node) > 0:
                for layer in node:
                    if not getattr(layer, "_qad_ckpt", False):
                        orig_fwd = layer.forward

                        def _wrapped(*a, _fn=orig_fwd, **kw):
                            return torch_checkpoint(_fn, *a, use_reentrant=False, **kw)

                        layer.forward = _wrapped
                        layer._qad_ckpt = True
                route = "layers"
                break

    # Ensure frozen embeddings still emit grad-enabled activations for checkpointed layers
    emb = None
    for getter in (lambda: model.get_input_embeddings(),):
        try:
            emb = getter()
        except Exception:
            emb = None
    if emb is not None and not getattr(emb, "_qad_req_grad_hook", False):
        def _req_grad_hook(_mod, _inp, out):
            if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and not out.requires_grad:
                return out.detach().requires_grad_(True)
            return out

        emb.register_forward_hook(_req_grad_hook)
        emb._qad_req_grad_hook = True
    return route


def load_qwen4_bf16_cpu(model_dir: Path, *, lora_dir: str | Path | None = None) -> nn.Module:
    """Load BF16 `qwen4_exp` model on CPU with `low_cpu_mem_usage=True` to avoid 96 GB G4 init OOM."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    load_kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kw)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kw)

    if lora_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=False)
        model = model.merge_and_unload()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def simulate_ngram_fp8_(model: nn.Module, *, chunk_rows: int = 1_000_000) -> dict[str, int]:
    """Simulate Splash 1.7.7 F8_E4M3 quantization on student CPU `ngram_embedding` tables in-place.

    Casts each `ngram_embedding.weight.data` chunk via
    `w.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.bfloat16)` in-place so
    student QAD matches Splash 1.7.7's quantized PLE behavior while Teacher stays BF16.
    """
    tables = 0
    elements = 0
    seen_ids: set[int] = set()
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not (isinstance(mod, nn.Embedding) and (name == "ngram_embedding" or name.endswith(".ngram_embedding"))):
                continue
            w = mod.weight.data
            if id(w) in seen_ids:
                continue
            seen_ids.add(id(w))
            rows = int(w.shape[0])
            step = max(1, int(chunk_rows))
            for start in range(0, rows, step):
                end = min(rows, start + step)
                chunk = w[start:end]
                q = chunk.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.bfloat16)
                chunk.copy_(q if q.dtype == w.dtype else q.to(w.dtype))
            tables += 1
            elements += int(w.numel())
    return {"tables": tables, "elements": elements}


def _is_cpu_only_subpath(name: str) -> bool:
    return "ngram_embedding" in name or name == "visual" or name.endswith(".visual") or ".visual." in name


def _move_layer_non_cpu_only_tensors(layer_mod: nn.Module, dev: torch.device) -> None:
    """Keep any `ngram_embedding` / `visual` inside `layer_mod` on CPU and move remaining tensors to `dev`."""
    for _, sub_mod in layer_mod.named_modules():
        table = getattr(sub_mod, "ngram_embedding", None)
        if isinstance(table, nn.Embedding):
            if table.weight.device.type != "cpu":
                table.to("cpu")
            ctl._attach_cpu_embedding_bridge(table)
    if dev.type != "cuda":
        return
    for pname, p in layer_mod.named_parameters():
        if not _is_cpu_only_subpath(pname) and p.device != dev:
            p.data = p.data.to(dev)
    for bname, b in layer_mod.named_buffers():
        if not _is_cpu_only_subpath(bname) and b.device != dev:
            b.data = b.data.to(dev)


def setup_qad_student_and_place(
    model: nn.Module,
    *,
    mode: str,
    active_layers: set[int],
    ptq_state: Mapping[str, Any] | None = None,
    lora_deltas: Mapping[str, torch.Tensor] | None = None,
    ptq_method: str = "max",
    margin: float = 0.95,
    train_dense_in_pass3b: bool = False,
    student_ngram_fp8: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Wrap BF16 CPU model into W4A16_NVFP4 QAD student ONE LAYER AT A TIME and place on `device`.

    For each decoder layer:
      1. Computes per-layer tied `ws2` and wraps dense linears (`project_into_cells` on `device`),
         immediately freeing CPU BF16 source weights.
      2. Wraps routed experts (`gate_up_proj`, then `down_proj` sequentially), projecting on `device`
         and deleting each CPU BF16 source tensor before advancing.
      3. Moves remaining active non-PLE/non-visual layer tensors to `device` and frees CPU memory.

    Finally, optionally simulates Splash 1.7.7 FP8 E4M3 on CPU `ngram_embedding`, keeps
    `ngram_embedding` + `visual` on CPU via `_attach_cpu_embedding_bridge`, and moves global
    non-PLE/non-visual parameters (`embed_tokens`, `lm_head`, `norm`, `hyper_connection_mixer`)
    to `device`.
    """
    dev = torch.device(device)
    ptq_state = ptq_state or {}
    dense_targets, expert_targets, num_layers = discover_qwen4_targets(model)
    full_name_map = {
        **{dt.canonical_key: dt.name for dt in dense_targets},
        **{et.canonical_key: et.name for et in expert_targets},
    }

    for p in model.parameters():
        p.requires_grad_(False)

    dense_by_layer: dict[int, list[DenseTarget]] = {}
    for dt in dense_targets:
        dense_by_layer.setdefault(dt.layer_idx, []).append(dt)
    expert_by_layer: dict[int, list[ExpertTarget]] = {}
    for et in expert_targets:
        expert_by_layer.setdefault(et.layer_idx, []).append(et)
    del dense_targets, expert_targets

    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)$")
    layer_modules: dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        m = layer_re.search(name)
        if m:
            layer_modules[int(m.group(1))] = mod

    master_params: list[tuple[str, nn.Parameter]] = []
    scale_params: list[tuple[str, nn.Parameter]] = []
    master_modules: list[tuple[str, Any]] = []
    scale_modules: list[tuple[str, NVFP4Experts]] = []
    all_nvfp4_modules: list[tuple[str, Any]] = []

    all_layer_indices = sorted(set(dense_by_layer) | set(expert_by_layer) | set(layer_modules))
    for layer_idx in all_layer_indices:
        layer_dense = dense_by_layer.pop(layer_idx, [])
        if layer_dense:
            # Extract per-layer BF16 teacher dense weights (plus bscode LoRA merge on QSA self_attn)
            layer_dense_w: dict[str, torch.Tensor] = {}
            for dt in layer_dense:
                w = dt.module.weight.detach().to(device=dev, dtype=torch.float32)
                if lora_deltas and dt.canonical_key in lora_deltas:
                    w = w + lora_deltas[dt.canonical_key].to(device=dev, dtype=torch.float32)
                layer_dense_w[dt.canonical_key] = w

            tied_ws2 = compute_tied_dense_ws2(layer_dense, layer_dense_w)

            for dt in layer_dense:
                w_teacher = layer_dense_w.pop(dt.canonical_key)
                ws2 = tied_ws2[dt.canonical_key]

                is_bscode_target = dt.role in ("self_attn", "shared_expert")
                if mode in ("pass3a", "pass3c-train"):
                    dense_active = True
                elif mode == "pass3b":
                    dense_active = train_dense_in_pass3b
                elif mode == "bscode-splash":
                    dense_active = is_bscode_target
                else:
                    dense_active = False

                saved = ptq_state.get(dt.canonical_key)
                if saved is not None and not (mode == "bscode-splash" and dt.role == "self_attn"):
                    packed = saved["packed"].to(dev)
                    scale_e4m3 = saved["scale"].to(dev)
                    ws2 = float(saved["ws2"])
                else:
                    packed, scale_e4m3, ws2 = tc.encode(w_teacher, ws2=ws2, method=ptq_method)

                bias = dt.module.bias.detach().to(dev) if dt.module.bias is not None else None
                if dense_active:
                    codes = tc.unpack(packed)
                    sf = tc.block_scales(scale_e4m3)
                    master_w = tc.project_into_cells(w_teacher, codes, sf, ws2, margin=margin)
                    wrapped: nn.Module = NVFP4MasterLinear(master_w, sf, ws2, codes, bias=bias).to(dev)
                    master_params.append((dt.canonical_key, wrapped.qad_master))
                    master_modules.append((dt.canonical_key, wrapped))
                    del codes, sf, master_w
                else:
                    wrapped = PackedNVFP4Linear(packed, scale_e4m3, ws2, bias=bias).to(dev)

                del w_teacher, packed, scale_e4m3
                if hasattr(dt.module, "weight"):
                    del dt.module.weight
                if hasattr(dt.module, "bias") and dt.module.bias is not None:
                    del dt.module.bias
                _set_submodule(model, dt.name, wrapped)
                all_nvfp4_modules.append((dt.canonical_key, wrapped))
            del layer_dense_w, tied_ws2
        del layer_dense

        layer_experts = expert_by_layer.pop(layer_idx, [])
        for et in layer_experts:
            orig = et.module
            act_fn = orig.act_fn

            if mode == "pass3b":
                exp_mode = "ste_masters" if et.layer_idx in active_layers else "packed"
            elif mode in ("pass3a", "pass3c-train", "bscode-splash"):
                exp_mode = "ste_scales"
            else:
                exp_mode = "packed"

            saved_gu = ptq_state.get(f"{et.canonical_key}.gate_up_proj")
            saved_dn = ptq_state.get(f"{et.canonical_key}.down_proj")

            # Process gate_up_proj first and release its CPU BF16 source before down_proj
            gu_teacher = (
                orig.gate_up_proj.detach().to(device=dev, dtype=torch.float32)
                if (saved_gu is None or exp_mode == "ste_masters")
                else None
            )
            if saved_gu is not None:
                gu_packed, gu_scale_e4m3, gu_ws2 = saved_gu["packed"].to(dev), saved_gu["scale"].to(dev), saved_gu["ws2"].to(dev)
            else:
                assert gu_teacher is not None
                gu_packed, gu_scale_e4m3, gu_ws2 = batched_encode_3d(gu_teacher, method=ptq_method)

            gu_master = gu_codes = gu_sf = None
            if exp_mode == "ste_masters":
                assert gu_teacher is not None
                gu_codes = batched_unpack_3d(gu_packed)
                gu_sf = tc.block_scales(gu_scale_e4m3)
                gu_master = batched_project_into_cells_3d(gu_teacher, gu_codes, gu_sf, gu_ws2, margin=margin)
                del gu_packed, gu_scale_e4m3
                gu_packed = gu_scale_e4m3 = None
            del gu_teacher
            if hasattr(orig, "gate_up_proj"):
                del orig.gate_up_proj

            # Now process down_proj and release its CPU BF16 source
            dn_teacher = (
                orig.down_proj.detach().to(device=dev, dtype=torch.float32)
                if (saved_dn is None or exp_mode == "ste_masters")
                else None
            )
            if saved_dn is not None:
                dn_packed, dn_scale_e4m3, dn_ws2 = saved_dn["packed"].to(dev), saved_dn["scale"].to(dev), saved_dn["ws2"].to(dev)
            else:
                assert dn_teacher is not None
                dn_packed, dn_scale_e4m3, dn_ws2 = batched_encode_3d(dn_teacher, method=ptq_method)

            dn_master = dn_codes = dn_sf = None
            if exp_mode == "ste_masters":
                assert dn_teacher is not None
                dn_codes = batched_unpack_3d(dn_packed)
                dn_sf = tc.block_scales(dn_scale_e4m3)
                dn_master = batched_project_into_cells_3d(dn_teacher, dn_codes, dn_sf, dn_ws2, margin=margin)
                del dn_packed, dn_scale_e4m3
                dn_packed = dn_scale_e4m3 = None
            del dn_teacher
            if hasattr(orig, "down_proj"):
                del orig.down_proj

            if exp_mode == "ste_masters":
                wrapped_exp = NVFP4Experts(
                    "ste_masters",
                    act_fn,
                    gu_ws2=gu_ws2,
                    dn_ws2=dn_ws2,
                    gu_master=gu_master,
                    dn_master=dn_master,
                    gu_scale=gu_sf,
                    dn_scale=dn_sf,
                    gu_start_codes=gu_codes,
                    dn_start_codes=dn_codes,
                ).to(dev)
                master_params.append((f"{et.canonical_key}.gate_up_proj", wrapped_exp.gu_master))
                master_params.append((f"{et.canonical_key}.down_proj", wrapped_exp.dn_master))
                master_modules.append((et.canonical_key, wrapped_exp))
            elif exp_mode == "ste_scales":
                assert gu_scale_e4m3 is not None and dn_scale_e4m3 is not None
                wrapped_exp = NVFP4Experts(
                    "ste_scales",
                    act_fn,
                    gu_ws2=gu_ws2,
                    dn_ws2=dn_ws2,
                    gu_scale=tc.block_scales(gu_scale_e4m3),
                    dn_scale=tc.block_scales(dn_scale_e4m3),
                    gu_packed=gu_packed,
                    dn_packed=dn_packed,
                ).to(dev)
                scale_params.append((f"{et.canonical_key}.gate_up_proj.scale", wrapped_exp.gu_scale_master))
                scale_params.append((f"{et.canonical_key}.down_proj.scale", wrapped_exp.dn_scale_master))
                scale_modules.append((et.canonical_key, wrapped_exp))
            else:
                wrapped_exp = NVFP4Experts(
                    "packed",
                    act_fn,
                    gu_ws2=gu_ws2,
                    dn_ws2=dn_ws2,
                    gu_scale=gu_scale_e4m3,
                    dn_scale=dn_scale_e4m3,
                    gu_packed=gu_packed,
                    dn_packed=dn_packed,
                ).to(dev)

            del orig
            _set_submodule(model, et.name, wrapped_exp)
            all_nvfp4_modules.append((et.canonical_key, wrapped_exp))
        del layer_experts

        layer_mod = layer_modules.get(layer_idx)
        if layer_mod is not None:
            _move_layer_non_cpu_only_tensors(layer_mod, dev)

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if student_ngram_fp8:
        simulate_ngram_fp8_(model)

    # Finalize: keep ngram_embedding + visual on CPU with bridge, move global non-PLE/non-visual params to dev
    ctl.place_ngram_and_visual_on_cpu(model, dev)
    if dev.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_gib = torch.cuda.memory_allocated() / (2**30)
        free_gib = free_b / (2**30)
        print(
            f"[nvfp4-place] alloc_gib={alloc_gib:.2f} free_gib={free_gib:.2f}/{total_b / 2**30:.2f}",
            flush=True,
        )

    return {
        "num_layers": num_layers,
        "master_params": master_params,
        "scale_params": scale_params,
        "master_modules": master_modules,
        "scale_modules": scale_modules,
        "all_nvfp4_modules": all_nvfp4_modules,
        "full_name_map": full_name_map,
    }


def setup_qad_student(
    model: nn.Module,
    *,
    mode: str,
    active_layers: set[int],
    ptq_state: Mapping[str, Any] | None = None,
    lora_deltas: Mapping[str, torch.Tensor] | None = None,
    ptq_method: str = "max",
    margin: float = 0.95,
    train_dense_in_pass3b: bool = False,
    student_ngram_fp8: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Convert a BF16 `qwen4_exp` model into the exact W4A16_NVFP4 QAD student for `mode`.

    Backwards-compatible wrapper delegating to `setup_qad_student_and_place`.
    """
    return setup_qad_student_and_place(
        model,
        mode=mode,
        active_layers=active_layers,
        ptq_state=ptq_state,
        lora_deltas=lora_deltas,
        ptq_method=ptq_method,
        margin=margin,
        train_dense_in_pass3b=train_dense_in_pass3b,
        student_ngram_fp8=student_ngram_fp8,
        device=device,
    )


@torch.no_grad()
def compute_codes_and_scales_changed(setup_info: Mapping[str, Any]) -> dict[str, float]:
    code_diff = code_tot = 0
    for _, mod in setup_info["master_modules"]:
        d, t = mod.code_flip_counts()
        code_diff += d
        code_tot += t
    scale_diff = scale_tot = 0
    for _, mod in setup_info["scale_modules"]:
        d, t = mod.scale_flip_counts()
        scale_diff += d
        scale_tot += t
    return {
        "codes_changed": code_diff,
        "codes_total": code_tot,
        "codes_changed_pct": round(100.0 * code_diff / max(1, code_tot), 4) if code_tot else 0.0,
        "scales_changed": scale_diff,
        "scales_total": scale_tot,
        "scales_changed_pct": round(100.0 * scale_diff / max(1, scale_tot), 4) if scale_tot else 0.0,
    }


@torch.no_grad()
def collect_nvfp4_state(setup_info: Mapping[str, Any]) -> dict[str, Any]:
    """Snapshot every dense and routed expert module as pure W4A16_NVFP4 `(packed, scale, ws2)`."""
    state: dict[str, Any] = {}
    for ckey, mod in setup_info["all_nvfp4_modules"]:
        if isinstance(mod, NVFP4MasterLinear):
            codes = tc.codes_for(mod.qad_master.detach(), mod.qad_scale, mod.ws2)
            state[ckey] = {
                "packed": tc.pack(codes).cpu(),
                "scale": mod.qad_scale.to(torch.float8_e4m3fn).cpu(),
                "ws2": float(mod.ws2),
            }
        elif isinstance(mod, PackedNVFP4Linear):
            state[ckey] = {
                "packed": mod.packed.cpu(),
                "scale": mod.scale.cpu(),
                "ws2": float(mod.ws2),
            }
        elif isinstance(mod, NVFP4Experts):
            ex = mod.export_nvfp4_3d()
            for sub_name, (p, s, w) in ex.items():
                state[f"{ckey}.{sub_name}"] = {"packed": p, "scale": s, "ws2": w}
    return state


def to_export_qad_state(nvfp4_state: Mapping[str, Any], full_name_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Convert canonical `nvfp4_state` into `qwen4_nvfp4_qad_state_v1` for `export_nvfp4_qwen4.py`."""
    full_name_map = full_name_map or {}
    q_linears: dict[str, dict[str, Any]] = {}
    q_experts: dict[str, dict[str, torch.Tensor]] = {}
    expert_pairs: dict[str, dict[str, Mapping[str, Any]]] = {}

    for ckey, val in nvfp4_state.items():
        if ckey.endswith(".mlp.experts.gate_up_proj"):
            base = ckey[: -len(".gate_up_proj")]
            expert_pairs.setdefault(base, {})["gu"] = val
        elif ckey.endswith(".mlp.experts.down_proj"):
            base = ckey[: -len(".down_proj")]
            expert_pairs.setdefault(base, {})["dn"] = val
        else:
            full_name = full_name_map.get(ckey, ckey)
            q_linears[full_name] = {
                "kind": "linear",
                "weight": val["packed"],
                "weight_scale": val["scale"],
                "weight_scale_2": torch.tensor([float(val["ws2"])], dtype=torch.float32),
            }

    for base, pair in expert_pairs.items():
        gu = pair["gu"]
        dn = pair["dn"]
        half = gu["packed"].shape[1] // 2
        full_name = full_name_map.get(base, base)
        q_experts[full_name] = {
            "gate_weight": gu["packed"][:, :half, :].contiguous(),
            "gate_weight_scale": gu["scale"][:, :half, :].contiguous(),
            "gate_weight_scale_2": gu["ws2"].float(),
            "up_weight": gu["packed"][:, half:, :].contiguous(),
            "up_weight_scale": gu["scale"][:, half:, :].contiguous(),
            "up_weight_scale_2": gu["ws2"].float().clone(),
            "down_weight": dn["packed"],
            "down_weight_scale": dn["scale"],
            "down_weight_scale_2": dn["ws2"].float(),
        }

    return {"quantized_linears": q_linears, "quantized_experts_3d": q_experts, "act_rms": {}, "multipliers": []}


def verify_tied_ws2_in_state(state: Mapping[str, Any]) -> None:
    """Enforce tied `ws2` invariant on `self_attn.{q,k,v}_proj` and `shared_expert.{gate,up}_proj`."""
    by_parent: dict[str, dict[str, float]] = {}
    for k, v in state.items():
        if k.endswith((".gate_up_proj", ".down_proj")):
            continue
        parent, _, leaf = k.rpartition(".")
        by_parent.setdefault(parent, {})[leaf] = float(v["ws2"])
    for parent, leaves in by_parent.items():
        for group in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            got = {leaf: leaves[leaf] for leaf in group if leaf in leaves}
            if len(got) >= 2:
                vals = list(got.values())
                if min(vals) <= 0 or max(vals) != min(vals):
                    raise ValueError(f"Untied ws2 in {parent}: {got}")


# ---------------------------------------------------------------------------
# Optimizer, Shards Loading, Training Loop
# ---------------------------------------------------------------------------


def build_optimizer(
    master_params: Sequence[tuple[str, nn.Parameter]],
    scale_params: Sequence[tuple[str, nn.Parameter]],
    *,
    lr: float,
    scale_lr: float,
    use_8bit: bool = True,
) -> tuple[torch.optim.Optimizer, str]:
    groups = []
    if master_params:
        groups.append({"params": [p for _, p in master_params], "lr": lr})
    if scale_params:
        groups.append({"params": [p for _, p in scale_params], "lr": scale_lr})
    if not groups:
        raise ValueError("No trainable parameters found for optimizer")

    opt_kind = "AdamW"
    if use_8bit:
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8), "AdamW8bit"
        except Exception:
            opt_kind = "AdamW_fallback"
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8), opt_kind


def load_cached_shards(shards_dir: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for p in sorted(shards_dir.glob("shard_*.pt")):
        payload = torch.load(p, map_location="cpu", weights_only=True)
        samples.extend(payload.get("samples") or [])
    return samples


def _lr_factor(step: int, total_steps: int, warmup_steps: int, lr_min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * progress))


def _atomic_save_torch(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _log_metric(fh, rec: Mapping[str, Any]) -> None:
    out = dict(rec)
    out["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = json.dumps(out)
    fh.write(line + "\n")
    fh.flush()
    print(line, flush=True)


def _run_qad_sample_step(
    student: nn.Module,
    sample: Mapping[str, torch.Tensor],
    dev: torch.device,
    *,
    step_scored_tokens: int,
    vocab_chunk: int,
    checkpoint_chunks: bool,
) -> tuple[float, float, int]:
    """Run forward + backward for one sample in an isolated frame so OOM cleanup frees all tensors."""
    kl_sum, n_sc, hits = compute_chunked_sparse_kl_loss(
        student,
        sample,
        dev,
        vocab_chunk=vocab_chunk,
        checkpoint_chunks=checkpoint_chunks,
    )
    if kl_sum is None or n_sc == 0:
        return 0.0, 0.0, 0
    (kl_sum / step_scored_tokens).backward()
    return float(kl_sum.detach()), float(hits), int(sample["input_ids"].numel())


def run_qad_training_loop(
    student: nn.Module,
    setup_info: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    out_dir: Path,
    device: torch.device | str,
    *,
    mode: str,
    lr: float = 1e-5,
    scale_lr: float = 1e-4,
    lr_min: float = 1e-6,
    warmup_steps: int = 10,
    epochs: int = 1,
    max_steps: int = 0,
    grad_accum: int = 8,
    grad_clip: float = 1.0,
    vocab_chunk: int = 512,
    checkpoint_chunks: bool = True,
    use_8bit_adam: bool = True,
    log_codes_every: int = 25,
    save_every: int = 50,
    resume: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Run STE-NVFP4 QAD optimization over cached sparse teacher-logit samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    master_params: list[tuple[str, nn.Parameter]] = list(setup_info["master_params"])
    scale_params: list[tuple[str, nn.Parameter]] = list(setup_info["scale_params"])
    trainable = [p for _, p in master_params] + [p for _, p in scale_params]

    opt, opt_kind = build_optimizer(
        master_params,
        scale_params,
        lr=lr,
        scale_lr=scale_lr,
        use_8bit=use_8bit_adam,
    )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]
    lr_min_ratio = min(1.0, lr_min / max(1e-12, lr))

    order: list[int] = []
    for e in range(max(1, epochs)):
        ep_ord = list(range(len(samples)))
        random.Random(seed + e).shuffle(ep_ord)
        order.extend(ep_ord)

    planned_steps = max(1, math.ceil(len(order) / max(1, grad_accum)))
    total_steps = min(planned_steps, max_steps) if max_steps > 0 else planned_steps

    state_path = out_dir / "state.pt"
    step = 0
    cursor = 0
    seen_tokens = 0
    if resume and state_path.is_file():
        st = torch.load(state_path, map_location=dev, weights_only=True)
        with torch.no_grad():
            for (_, p), saved in zip(master_params + scale_params, st["trainable"]):
                p.copy_(saved.to(p.device, dtype=p.dtype))
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        cursor = int(st["cursor"])
        seen_tokens = int(st["seen_tokens"])

    def save_resume_state() -> None:
        _atomic_save_torch(
            {
                "mode": mode,
                "step": step,
                "cursor": cursor,
                "seen_tokens": seen_tokens,
                "trainable": [p.detach().cpu() for p in trainable],
                "opt": opt.state_dict(),
            },
            state_path,
        )

    stop_flag = {"term": False}
    prev_handler = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop_flag.update(term=True))
    except ValueError:
        pass

    student.train()
    opt.zero_grad(set_to_none=True)
    mfh = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    t0 = time.time()
    history: list[dict[str, Any]] = []
    final_flips = compute_codes_and_scales_changed(setup_info)
    observed_oom_len: int | None = None

    try:
        _log_metric(
            mfh,
            {
                "event": "start",
                "mode": mode,
                "optimizer": opt_kind,
                "samples": len(samples),
                "total_steps": total_steps,
                "master_params": sum(p.numel() for _, p in master_params),
                "scale_params": sum(p.numel() for _, p in scale_params),
                **final_flips,
            },
        )

        while step < total_steps and cursor < len(order) and not stop_flag["term"]:
            factor = _lr_factor(step, total_steps, warmup_steps, lr_min_ratio)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * factor

            batch_indices = order[cursor : cursor + grad_accum]
            cursor += len(batch_indices)
            if not batch_indices:
                break

            step_t0 = time.time()
            # Count total scored tokens in this step for exact per-token loss normalization
            scored_list = []
            for bi in batch_indices:
                s = samples[bi]
                seq_len = int(s["input_ids"].numel())
                if observed_oom_len is not None and seq_len >= observed_oom_len:
                    continue
                n_sc = int(s["topk_ids"].shape[0])
                if n_sc > 0:
                    scored_list.append((s, n_sc))
            if not scored_list:
                continue

            step_committed = False
            step_scored_tokens = 0
            loss_val = 0.0
            hits_val = 0.0
            while scored_list:
                step_scored_tokens = sum(n for _, n in scored_list)
                loss_val = 0.0
                hits_val = 0.0
                batch_seen = 0
                cur_seq_len = 0
                try:
                    for s, _ in scored_list:
                        cur_seq_len = int(s["input_ids"].numel())
                        l_inc, h_inc, t_inc = _run_qad_sample_step(
                            student,
                            s,
                            dev,
                            step_scored_tokens=step_scored_tokens,
                            vocab_chunk=vocab_chunk,
                            checkpoint_chunks=checkpoint_chunks,
                        )
                        loss_val += l_inc
                        hits_val += h_inc
                        batch_seen += t_inc
                    seen_tokens += batch_seen
                    step_committed = True
                    break
                except torch.OutOfMemoryError as exc:
                    exc.__traceback__ = None
                    del exc
                    opt.zero_grad(set_to_none=True)
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if cur_seq_len > 0 and (observed_oom_len is None or cur_seq_len < observed_oom_len):
                        observed_oom_len = cur_seq_len
                    print(
                        f"[qad-train] GPU OOM at seq_len={cur_seq_len}; skipping >= {observed_oom_len}",
                        flush=True,
                    )
                    if observed_oom_len is None:
                        scored_list = []
                    else:
                        scored_list = [(s, n) for s, n in scored_list if int(s["input_ids"].numel()) < observed_oom_len]

            if not step_committed:
                continue

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip)) if trainable else 0.0
            opt.step()
            opt.zero_grad(set_to_none=True)

            # Clamp E4M3 scale masters inside valid positive range after step
            with torch.no_grad():
                for _, sp in scale_params:
                    sp.clamp_(min=2.0**-9, max=tc.E4M3_MAX)

            step += 1
            mean_kl = loss_val / max(1, step_scored_tokens)
            top1_acc = hits_val / max(1, step_scored_tokens)
            elapsed = max(1e-9, time.time() - t0)
            rec: dict[str, Any] = {
                "event": "step",
                "step": step,
                "mode": mode,
                "loss": round(mean_kl, 6),
                "kl": round(mean_kl, 6),
                "top1_acc": round(top1_acc, 4),
                "lr": opt.param_groups[0]["lr"],
                "gnorm": round(gnorm, 4),
                "scored_tokens": step_scored_tokens,
                "seen": seen_tokens,
                "sec": round(time.time() - step_t0, 3),
                "tok_s": round(seen_tokens / elapsed, 1),
                "peak_gib": round(torch.cuda.max_memory_allocated() / (2**30), 2) if dev.type == "cuda" else None,
            }
            if log_codes_every > 0 and (step % log_codes_every == 0 or step == total_steps or step == 1):
                rec.update(compute_codes_and_scales_changed(setup_info))

            _log_metric(mfh, rec)
            history.append(rec)

            if resume and save_every > 0 and step % save_every == 0 and step < total_steps:
                save_resume_state()

        if resume and not state_path.exists():
            pass
        final_flips = compute_codes_and_scales_changed(setup_info)
        _log_metric(mfh, {"event": "done", "mode": mode, "steps": step, **final_flips})
    finally:
        mfh.close()
        try:
            signal.signal(signal.SIGTERM, prev_handler)
        except ValueError:
            pass

    nvfp4_state = collect_nvfp4_state(setup_info)
    verify_tied_ws2_in_state(nvfp4_state)
    qad_export_state = to_export_qad_state(nvfp4_state, setup_info.get("full_name_map"))
    del nvfp4_state
    _atomic_save_torch(qad_export_state, out_dir / "qad_state.pt")
    state_path.unlink(missing_ok=True)
    return {
        "steps": step,
        "history": history,
        "final_flips": final_flips,
        "nvfp4_state_path": str(out_dir / "qad_state.pt"),
        "qad_state_path": str(out_dir / "qad_state.pt"),
    }


# ---------------------------------------------------------------------------
# Pass 3c On-Policy Deep-Turn Rollout + Teacher Logit Caching
# ---------------------------------------------------------------------------


def _extract_probe_prefixes(
    probes_path: Path,
    tokenizer: Any,
    *,
    min_turn: int = 40,
    max_probes: int = 64,
) -> list[dict[str, Any]]:
    rows = ctl.read_jsonl_any(probes_path)
    prefixes: list[dict[str, Any]] = []
    for r_idx, row in enumerate(rows):
        tools = row.get("tools") or None
        effort = ctl.resolve_reasoning_effort(row, default="high")
        msgs = row.get("messages") or []
        p_map = row.get("probe_message_indices")
        if isinstance(p_map, Mapping) and msgs:
            for t_str, msg_end in sorted(p_map.items(), key=lambda kv: int(kv[0])):
                t_num = int(t_str)
                if t_num < min_turn:
                    continue
                sub_msgs = ctl.normalize_messages_for_jinja(msgs[: int(msg_end) + 1])
                # Ensure prefix ends on a user/tool message so add_generation_prompt=True starts assistant turn
                while sub_msgs and sub_msgs[-1].get("role") == "assistant":
                    sub_msgs.pop()
                if not sub_msgs:
                    continue
                out = tokenizer.apply_chat_template(
                    sub_msgs,
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    enable_thinking=True,
                    reasoning_effort=effort,
                )
                prefixes.append({
                    "id": f"{row.get('id', f'probe_{r_idx}')}:t{t_num}",
                    "source": f"pass3c_probe_t{t_num}",
                    "reasoning_effort": effort,
                    "prompt_ids": [int(x) for x in out["input_ids"]],
                    "messages": sub_msgs,
                    "tools": tools,
                })
        elif msgs:
            sub_msgs = ctl.normalize_messages_for_jinja(msgs)
            while sub_msgs and sub_msgs[-1].get("role") == "assistant":
                sub_msgs.pop()
            if not sub_msgs:
                continue
            out = tokenizer.apply_chat_template(
                sub_msgs,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                enable_thinking=True,
                reasoning_effort=effort,
            )
            prefixes.append({
                "id": str(row.get("id", f"probe_{r_idx}")),
                "source": str(row.get("source") or "pass3c_probe"),
                "reasoning_effort": effort,
                "prompt_ids": [int(x) for x in out["input_ids"]],
                "messages": sub_msgs,
                "tools": tools,
            })
        if max_probes > 0 and len(prefixes) >= max_probes:
            break
    return prefixes[:max_probes] if max_probes > 0 else prefixes


def _extract_cache_from_output(out: Any) -> Any:
    pkv = getattr(out, "past_key_values", None)
    if pkv is None:
        pkv = getattr(out, "cache", None)
    return pkv


@torch.no_grad()
def generate_student_continuation(
    student: nn.Module,
    prompt_ids: Sequence[int],
    tokenizer: Any,
    device: torch.device | str,
    *,
    context_limit: int,
    temperature: float = 0.0,
) -> tuple[list[int], str]:
    """Generate on-policy student continuation bounded strictly by `context_limit` and `detect_repetition_loop`.

    Uses incremental `past_key_values` / `cache` decoding (`use_cache=True` prefill +
    1-token steps) and falls back gracefully to `use_cache=False` only if a custom/toy
    model does not support KV caching.
    """
    dev = torch.device(device)
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None:
        eos_ids.add(int(im_end))
    eos_ids.discard(None)

    cur_ids = list(prompt_ids)
    if len(cur_ids) >= context_limit:
        cur_ids = cur_ids[-(context_limit - 1) :]

    headroom = min(
        compute_physics_max_tokens(len(cur_ids), context_limit=context_limit),
        max(1, context_limit - len(cur_ids)),
    )
    x = torch.tensor([cur_ids], dtype=torch.long, device=dev)
    gen_ids: list[int] = []
    stop_reason = "eos"

    student.eval()
    pkv = None
    use_kv_cache = True
    cache_kwarg: str | None = None

    for step_idx in range(headroom):
        if step_idx == 0:
            try:
                out = student(input_ids=x, use_cache=True)
                pkv = _extract_cache_from_output(out)
                if pkv is None:
                    use_kv_cache = False
            except TypeError:
                use_kv_cache = False
                out = student(input_ids=x, use_cache=False)
        elif use_kv_cache:
            nxt_t = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
            out = None
            candidates = (cache_kwarg,) if cache_kwarg is not None else ("past_key_values", "cache")
            for kw in candidates:
                try:
                    out = student(input_ids=nxt_t, use_cache=True, **{kw: pkv})
                    cache_kwarg = kw
                    break
                except TypeError:
                    continue
            if out is None:
                use_kv_cache = False
                x = torch.tensor([cur_ids + gen_ids], dtype=torch.long, device=dev)
                out = student(input_ids=x, use_cache=False)
            else:
                pkv = _extract_cache_from_output(out)
                if pkv is None:
                    use_kv_cache = False
                    x = torch.tensor([cur_ids + gen_ids], dtype=torch.long, device=dev)
        else:
            out = student(input_ids=x, use_cache=False)

        logits = out.logits[0, -1, :].float()
        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        else:
            nxt = int(logits.argmax(dim=-1).item())
        gen_ids.append(nxt)
        if not use_kv_cache and step_idx + 1 < headroom:
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        if nxt in eos_ids:
            stop_reason = "eos"
            break
        if len(gen_ids) >= 32 and (step_idx % 8 == 7):
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            hit, why = detect_repetition_loop(text, gen_ids)
            if hit:
                stop_reason = f"loop:{why}"
                break
    else:
        stop_reason = "physics_context_limit"

    return gen_ids, stop_reason


def _resolve_vllm_model_name(vllm_url: str, requested_model: str | None = None) -> str:
    if requested_model:
        return requested_model
    try:
        with urllib.request.urlopen(vllm_url.rstrip("/") + "/models", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("data") or []:
            mid = item.get("id")
            if mid:
                return str(mid)
    except Exception:
        pass
    return "default"


def _parse_vllm_token_id(tok_str: str) -> int | None:
    if isinstance(tok_str, str) and tok_str.startswith("token_id:"):
        try:
            return int(tok_str.split(":", 1)[1])
        except ValueError:
            return None
    return None


def generate_vllm_continuation(
    vllm_url: str,
    model_name: str,
    prefix: Mapping[str, Any],
    tokenizer: Any,
    *,
    context_limit: int,
    temperature: float = 0.0,
) -> tuple[list[int], list[int], str]:
    """Stream an on-policy continuation from a live vLLM OpenAI-compatible server."""
    prompt_ids = [int(x) for x in prefix["prompt_ids"]]
    messages = list(prefix.get("messages") or [])
    tools = prefix.get("tools") or None
    effort = str(prefix.get("reasoning_effort") or "high")
    if not messages:
        raise ValueError("vLLM pass3c-rollout requires chat 'messages' on probe prefixes")

    max_tokens = compute_physics_max_tokens(len(prompt_ids), context_limit=context_limit)
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "logprobs": True,
        "top_logprobs": 1,
        "return_tokens_as_token_ids": True,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
    }
    if tools:
        body["tools"] = tools

    req = urllib.request.Request(
        vllm_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )

    think_parts: list[str] = []
    ans_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    stream_gen_ids: list[int] = []
    stop_reason = "eos"
    loop_hit = False
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if not payload or payload == "[DONE]":
                break
            chunk = json.loads(payload)
            ch = (chunk.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                think_parts.append(str(delta["reasoning_content"]))
            if delta.get("reasoning"):
                think_parts.append(str(delta["reasoning"]))
            if delta.get("content"):
                ans_parts.append(str(delta["content"]))
            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                slot = tool_calls_acc.setdefault(
                    idx,
                    {"id": tc_delta.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": []}},
                )
                if tc_delta.get("id"):
                    slot["id"] = tc_delta["id"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"].append(str(fn["arguments"]))

            for it in (ch.get("logprobs") or {}).get("content") or []:
                tid = _parse_vllm_token_id(str(it.get("token") or ""))
                if tid is not None:
                    stream_gen_ids.append(tid)

            if ch.get("finish_reason") == "length":
                stop_reason = "physics_context_limit"

            chunk_count += 1
            if (len(stream_gen_ids) >= 32 or chunk_count >= 16) and (chunk_count % 8 == 0):
                comb = "".join(think_parts)[-4000:] + "\n</think>\n" + "".join(ans_parts)[-4000:]
                hit, why = detect_repetition_loop(comb, token_ids=stream_gen_ids or None)
                if hit:
                    loop_hit = True
                    stop_reason = f"loop:{why}"
                    break

    think_txt = "".join(think_parts)
    ans_txt = "".join(ans_parts)
    if not loop_hit:
        comb_final = think_txt[-4000:] + "\n</think>\n" + ans_txt[-4000:]
        hit, why = detect_repetition_loop(comb_final, token_ids=stream_gen_ids or None)
        if hit:
            loop_hit = True
            stop_reason = f"loop:{why}"

    if stream_gen_ids:
        full_ids = prompt_ids + stream_gen_ids
        loss_mask = [0] * len(prompt_ids) + [1] * len(stream_gen_ids)
        return full_ids, loss_mask, stop_reason

    tool_calls_list = [
        {
            "id": slot["id"],
            "type": slot["type"],
            "function": {"name": slot["function"]["name"], "arguments": "".join(slot["function"]["arguments"])},
        }
        for _, slot in sorted(tool_calls_acc.items())
        if slot["function"]["name"]
    ]
    if not (think_txt or ans_txt or tool_calls_list):
        return prompt_ids, [0] * len(prompt_ids), stop_reason

    if not loop_hit and hasattr(tokenizer, "apply_chat_template"):
        asst_msg: dict[str, Any] = {"role": "assistant", "content": ans_txt}
        if think_txt:
            asst_msg["reasoning_content"] = think_txt
        if tool_calls_list:
            asst_msg["tool_calls"] = tool_calls_list
        try:
            full_ids, loss_mask, _ = ctl.tokenize_chat_row(
                {"messages": messages + [asst_msg], "tools": tools, "reasoning_effort": effort},
                tokenizer,
            )
            return full_ids, loss_mask, stop_reason
        except Exception:
            pass

    raw_gen_txt = f"{think_txt}</think>{ans_txt}" if think_txt else ans_txt
    gen_ids = [int(x) for x in tokenizer.encode(raw_gen_txt, add_special_tokens=False)]
    return prompt_ids + gen_ids, [0] * len(prompt_ids) + [1] * len(gen_ids), stop_reason


def run_pass3c_rollout(args: argparse.Namespace) -> int:
    if not args.probes_jsonl:
        raise SystemExit("--mode pass3c-rollout requires --probes-jsonl")
    rollout_dir = Path(args.rollout_shards_dir or (args.out_dir / "rollout_shards"))
    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    tok = ctl.load_qwen4_tokenizer(args.tokenizer_dir or args.model_dir, args.chat_template)
    context_limit = ctl.resolve_context_limit(args.model_dir, dev, args.max_seq_len)

    prefixes = _extract_probe_prefixes(args.probes_jsonl, tok, min_turn=args.min_probe_turn, max_probes=args.max_rollouts)
    rollout_rows: list[dict[str, Any]] = []

    if getattr(args, "vllm_url", None):
        vllm_model = _resolve_vllm_model_name(args.vllm_url, getattr(args, "vllm_model", None))
        for p in prefixes:
            full_ids, loss_mask, reason = generate_vllm_continuation(
                args.vllm_url,
                vllm_model,
                p,
                tok,
                context_limit=context_limit,
                temperature=args.rollout_temp,
            )
            if not any(loss_mask):
                continue
            rollout_rows.append({
                "id": p["id"],
                "source": p["source"],
                "reasoning_effort": p["reasoning_effort"],
                "input_ids": full_ids,
                "loss_mask": loss_mask,
                "stop_reason": reason,
            })
    else:
        # 1. CPU-first load + layer-by-layer packed NVFP4 student placement, then generate deep continuations
        student = load_qwen4_bf16_cpu(args.model_dir)
        ptq_state = load_ptq_state(args.ptq_dir)
        setup_qad_student_and_place(
            student,
            mode="pass3c-rollout",
            active_layers=set(),
            ptq_state=ptq_state,
            ptq_method=args.ptq_method,
            student_ngram_fp8=getattr(args, "student_ngram_fp8", True),
            device=dev,
        )

        for p in prefixes:
            gen_ids, reason = generate_student_continuation(
                student,
                p["prompt_ids"],
                tok,
                dev,
                context_limit=context_limit,
                temperature=args.rollout_temp,
            )
            if not gen_ids:
                continue
            full_ids = p["prompt_ids"] + gen_ids
            loss_mask = [0] * len(p["prompt_ids"]) + [1] * len(gen_ids)
            rollout_rows.append({
                "id": p["id"],
                "source": p["source"],
                "reasoning_effort": p["reasoning_effort"],
                "input_ids": full_ids,
                "loss_mask": loss_mask,
                "stop_reason": reason,
            })

        del student
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Score rollouts with exact BF16 teacher and save .pt shards
    teacher, _ = ctl.load_qwen4_bf16_teacher(args.model_dir, lora_dir=args.lora_dir, device=str(dev))
    stats = ctl.cache_rows_to_shards(
        teacher,
        rollout_rows,
        tok,
        rollout_dir,
        dev,
        context_limit=context_limit,
        top_k=args.top_k,
        vocab_chunk_size=args.vocab_chunk,
        meta_extra={"mode": "pass3c-rollout", "rollouts": len(rollout_rows), "vllm_url": str(getattr(args, "vllm_url", "") or "")},
    )
    print(json.dumps({"event": "pass3c_rollout_done", "rollouts": len(rollout_rows), **stats}), flush=True)
    return 0


def trigger_export_script(export_script: Path, out_dir: Path, model_dir: Path) -> None:
    if not export_script.is_file():
        return
    qad_state_file = out_dir / "qad_state.pt"
    cmd = [
        sys.executable,
        str(export_script),
        "--src-dir",
        str(model_dir),
        "--out-dir",
        str(out_dir / "exported_nvfp4"),
        "--qad-state",
        str(qad_state_file if qad_state_file.is_file() else (out_dir / "nvfp4_state.pt")),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(
        json.dumps({
            "event": "export_script",
            "script": str(export_script),
            "rc": res.returncode,
            "tail": (res.stdout + res.stderr)[-400:],
        }),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["pass3a", "pass3b", "pass3c-rollout", "pass3c-train", "bscode-splash"])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--ptq-dir", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument(
        "--layers",
        default="35-39",
        help="Layer spec for pass3b 5-layer blocks (default: '35-39'), e.g. '35-39', '30-34', '25-29', '0,1,35-39', 'all'",
    )
    ap.add_argument("--lora-dir", default=None, help="LoRA adapter dir/repo for bscode-splash or teacher caching")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--probes-jsonl", type=Path, default=None)
    ap.add_argument("--rollout-shards-dir", type=Path, default=None)
    ap.add_argument("--min-probe-turn", type=int, default=40)
    ap.add_argument("--max-rollouts", type=int, default=64)
    ap.add_argument("--rollout-temp", type=float, default=0.0)
    ap.add_argument("--vllm-url", default=None, help="Optional live vLLM OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1) for pass3c-rollout")
    ap.add_argument("--vllm-model", default=None, help="Optional served model ID for --vllm-url (auto-detected from /models if omitted)")
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--scale-lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--vocab-chunk", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = physics-only compute_physical_context_limit")
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--train-dense", action="store_true", help="Also train dense linears during pass3b")
    ap.add_argument(
        "--student-ngram-fp8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simulate Splash 1.7.7 F8_E4M3 quantization on student ngram_embedding (default: True)",
    )
    ap.add_argument("--margin", type=float, default=0.95)
    ap.add_argument("--ptq-method", choices=["max", "mse"], default="max")
    ap.add_argument("--no-8bit-adam", action="store_true")
    ap.add_argument("--log-codes-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--export-script", type=Path, default=_COLAB_DIR / "export_nvfp4_qwen4.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    if args.mode == "pass3c-rollout":
        return run_pass3c_rollout(args)

    if not args.shards_dir:
        raise SystemExit(f"--mode {args.mode} requires --shards-dir")

    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    student = load_qwen4_bf16_cpu(args.model_dir)
    _, _, num_layers = discover_qwen4_targets(student)
    active_layers = parse_layer_spec(args.layers, num_layers)
    if args.mode == "pass3b" and not active_layers:
        raise SystemExit("--mode pass3b requires non-empty --layers (e.g. --layers 35-39)")

    ptq_state = load_ptq_state(args.ptq_dir)
    lora_deltas = None
    if args.mode == "bscode-splash":
        lora_src = args.lora_dir or "balllvin/Qwen4-35B-A3B-OBLITERATED-bscode-adapted"
        lora_deltas = load_bscode_lora_deltas(lora_src)

    setup_info = setup_qad_student_and_place(
        student,
        mode=args.mode,
        active_layers=active_layers,
        ptq_state=ptq_state,
        lora_deltas=lora_deltas,
        ptq_method=args.ptq_method,
        margin=args.margin,
        train_dense_in_pass3b=args.train_dense,
        student_ngram_fp8=args.student_ngram_fp8,
        device=dev,
    )
    if args.grad_ckpt:
        _enable_grad_ckpt(student)

    context_limit = ctl.resolve_context_limit(args.model_dir, dev, args.max_seq_len)
    samples = load_cached_shards(args.shards_dir)
    if not samples:
        raise SystemExit(f"No cached samples found in {args.shards_dir}")
    samples = [s for s in samples if int(s["input_ids"].numel()) <= context_limit]

    run_qad_training_loop(
        student,
        setup_info,
        samples,
        args.out_dir,
        dev,
        mode=args.mode,
        lr=args.lr,
        scale_lr=args.scale_lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        grad_clip=args.grad_clip,
        vocab_chunk=args.vocab_chunk,
        checkpoint_chunks=bool(args.grad_ckpt),
        use_8bit_adam=not args.no_8bit_adam,
        log_codes_every=args.log_codes_every,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
    )

    if not args.no_export:
        trigger_export_script(args.export_script, args.out_dir, args.model_dir)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
