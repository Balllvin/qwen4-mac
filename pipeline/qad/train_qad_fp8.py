#!/usr/bin/env python3
"""FP8 (E4M3) QAD Trainer & AWQ-MSE PTQ Initializer for Qwen4-35B-A3B (`qwen4_exp`).

Mirrors `train_qad_nvfp4.py` and consumes the exact same `cache_teacher_logits.py`
top-K=128 shards while quantizing linear projections and routed MoE experts to
Splash 1.7.7 + vLLM compatible `F8_E4M3` weights with per-channel `[out, 1]`
(default, highest granularity accepted by Splash 1.7.7) or per-tensor `[1]`
`float32` scales.

Modes:
  - `init-ptq`: Activation-weighted FP8 scale search over `[0.50 .. 1.05]`
    using `calib_act_256.jsonl.gz` RMS minimizing `((q - w)**2 * act_rms**2).sum(-1)`,
    saving `fp8_state.pt` and `qad_state.pt`.
  - `pass3a`: All 40 dense linears (`self_attn`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`,
    `mlp.shared_expert`, `ple.key_proj`) as FP32 `FP8MasterLinear` + all 40x256 routed
    experts' FP8 scales as trainable FP32 parameters (`FP8FixedCodeScaleSTE`) with frozen
    `F8_E4M3` weights.
  - `pass3b --layers 35-39`: Active 5 layers' 256 routed experts promoted to FP32
    3D masters (anti-grid-center init from BF16 teacher via `project_into_fp8_cells`)
    with `AdamW8bit`, inactive 35 layers packed `F8_E4M3`.
  - `pass3c-rollout`: On-policy student continuation generation + BF16 teacher caching.
  - `pass3c-train`: Final on-policy DAgger polish.
  - `bscode-splash`: Merges QSA `bscode` LoRA (`load_bscode_lora_deltas`), recomputes
    optimal FP8 scales, and recalibrates QSA + `shared_expert` + expert scales against
    cached `BF16 + LoRA` logits.
"""

from __future__ import annotations

import argparse
import gc
import inspect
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

import torch
import torch.nn as nn
import torch.nn.functional as F

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen4_physics import compute_physical_context_limit  # noqa: E402
import cache_teacher_logits as ctl  # noqa: E402
import init_awq_mse_nvfp4 as awq  # noqa: E402
import train_qad_nvfp4 as qnv4  # noqa: E402

E4M3_MAX = 448.0
FP8_SCALE_MIN = 1e-12
FP8_MSE_MULTIPLIERS: tuple[float, ...] = tuple(round(0.50 + 0.025 * i, 4) for i in range(23))  # 0.50 .. 1.05


# ---------------------------------------------------------------------------
# FP8 E4M3 Quantization, Anti-Grid-Center Projection, and STE Autograd Ops
# ---------------------------------------------------------------------------


def _e4m3_mag_lut(device: torch.device | str) -> torch.Tensor:
    """Monotonically increasing positive magnitudes for E4M3 codes 0x00..0x7E."""
    return torch.arange(127, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float()


def fp8_codes_for(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize `w` under FP32 `scale` into `torch.float8_e4m3fn` codes."""
    s = scale.float().clamp(min=FP8_SCALE_MIN)
    return (w.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)


def fp8_decode(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode `torch.float8_e4m3fn` weights with `scale` to FP32."""
    return codes.float() * scale.float()


def fp8_tensor_or_channel_scale(w: torch.Tensor, granularity: str = "per-channel") -> torch.Tensor:
    """Compute max-abs FP8 scale `[..., out, 1]` (per-channel) or `[..., 1]` (per-tensor)."""
    wf = w.detach().float()
    if granularity == "per-channel":
        peak = wf.abs().amax(dim=-1, keepdim=True)
        return torch.where(peak > 0, (peak / E4M3_MAX).clamp(min=FP8_SCALE_MIN), torch.ones_like(peak))
    if granularity == "per-tensor":
        if wf.ndim >= 3:
            peak = wf.abs().amax(dim=(-2, -1), keepdim=True)
        else:
            peak = wf.abs().amax().reshape(1)
        return torch.where(peak > 0, (peak / E4M3_MAX).clamp(min=FP8_SCALE_MIN), torch.ones_like(peak))
    raise ValueError(f"Unsupported FP8 granularity {granularity!r}; expected 'per-channel' or 'per-tensor'")


def encode_fp8_awq_mse(
    w: torch.Tensor,
    act_rms: torch.Tensor | None = None,
    *,
    granularity: str = "per-channel",
    multipliers: Sequence[float] = FP8_MSE_MULTIPLIERS,
    row_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation-weighted MSE FP8 scale search over `multipliers`.

    Minimizes `((q - w)**2 * act_rms**2).sum(-1)` per channel (`[out, 1]`) or
    across the full tensor (`[1]`), returning `(codes_float8_e4m3fn, scale_f32)`.
    """
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight, got shape {tuple(w.shape)}")
    if granularity not in ("per-channel", "per-tensor"):
        raise ValueError(f"Unsupported granularity {granularity!r}")
    if not multipliers:
        raise ValueError("multipliers must be non-empty")

    wf = w.detach().float()
    dev = wf.device
    out_dim, in_dim = wf.shape

    if act_rms is not None:
        if act_rms.numel() != in_dim:
            raise ValueError(f"act_rms length {act_rms.numel()} != in_dim {in_dim}")
        act_sq = act_rms.detach().to(device=dev, dtype=torch.float32).reshape(1, in_dim).pow(2)
        if float(act_sq.sum()) <= 0.0:
            act_sq = torch.ones((1, in_dim), dtype=torch.float32, device=dev)
    else:
        act_sq = torch.ones((1, in_dim), dtype=torch.float32, device=dev)

    mult = torch.tensor(list(multipliers), dtype=torch.float32, device=dev)
    chunk = max(1, int(row_chunk))

    if granularity == "per-channel":
        peak = wf.abs().amax(dim=-1, keepdim=True)  # [out, 1]
        base = torch.where(peak > 0, (peak / E4M3_MAX).clamp(min=FP8_SCALE_MIN), torch.ones_like(peak))
        best_scale = torch.empty_like(base)

        for r0 in range(0, out_dim, chunk):
            r1 = min(out_dim, r0 + chunk)
            wc = wf[r0:r1].unsqueeze(0)  # [1, C, in]
            cand = (base[r0:r1].unsqueeze(0) * mult[:, None, None]).clamp(min=FP8_SCALE_MIN)  # [M, C, 1]
            q = (wc / cand).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * cand
            err = ((q - wc).pow(2) * act_sq.unsqueeze(0)).sum(dim=-1)  # [M, C]
            best_idx = err.argmin(dim=0)
            best_scale[r0:r1] = cand.gather(0, best_idx.view(1, -1, 1)).squeeze(0)

        best_scale = torch.where(peak > 0, best_scale.clamp(min=FP8_SCALE_MIN), torch.ones_like(best_scale))
        return fp8_codes_for(wf, best_scale), best_scale

    # Per-tensor search
    peak_t = wf.abs().amax()
    if float(peak_t) <= 0.0:
        one = torch.ones((1,), dtype=torch.float32, device=dev)
        return fp8_codes_for(wf, one), one

    base_t = max(FP8_SCALE_MIN, float(peak_t) / E4M3_MAX)
    best_m = float(multipliers[0])
    best_err = float("inf")
    for m_val in multipliers:
        s_val = max(FP8_SCALE_MIN, base_t * float(m_val))
        err_val = 0.0
        for r0 in range(0, out_dim, chunk):
            r1 = min(out_dim, r0 + chunk)
            wc = wf[r0:r1]
            q = (wc / s_val).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * s_val
            err_val += float(((q - wc).pow(2) * act_sq).sum())
        if err_val < best_err:
            best_err = err_val
            best_m = float(m_val)

    best_scale_t = torch.tensor([max(FP8_SCALE_MIN, base_t * best_m)], dtype=torch.float32, device=dev)
    return fp8_codes_for(wf, best_scale_t), best_scale_t


def encode_moe_experts_fp8_awq_mse(
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_up_act_rms: torch.Tensor | None = None,
    down_act_rms: torch.Tensor | None = None,
    *,
    granularity: str = "per-channel",
    multipliers: Sequence[float] = FP8_MSE_MULTIPLIERS,
    row_chunk: int = 512,
) -> dict[str, torch.Tensor]:
    """Quantize 3D MoE `gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I] to FP8 per expert."""
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        raise ValueError(f"expected 3D expert tensors, got {tuple(gate_up_proj.shape)} and {tuple(down_proj.shape)}")
    num_experts, two_i, hidden_dim = gate_up_proj.shape
    if two_i % 2:
        raise ValueError(f"gate_up_proj dim 1 ({two_i}) must be even")
    inter_dim = two_i // 2
    if down_proj.shape != (num_experts, hidden_dim, inter_dim):
        raise ValueError(f"down_proj shape {tuple(down_proj.shape)} != {(num_experts, hidden_dim, inter_dim)}")

    dev = gate_up_proj.device
    gu_scale_shape = (num_experts, inter_dim, 1) if granularity == "per-channel" else (num_experts, 1)
    dn_scale_shape = (num_experts, hidden_dim, 1) if granularity == "per-channel" else (num_experts, 1)

    g_w = torch.empty((num_experts, inter_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=dev)
    g_s = torch.empty(gu_scale_shape, dtype=torch.float32, device=dev)
    u_w = torch.empty_like(g_w)
    u_s = torch.empty_like(g_s)
    d_w = torch.empty((num_experts, hidden_dim, inter_dim), dtype=torch.float8_e4m3fn, device=dev)
    d_s = torch.empty(dn_scale_shape, dtype=torch.float32, device=dev)

    for e in range(num_experts):
        gu_rms = gate_up_act_rms[e] if gate_up_act_rms is not None else None
        d_rms = down_act_rms[e] if down_act_rms is not None else None
        gw, gs = encode_fp8_awq_mse(gate_up_proj[e, :inter_dim], act_rms=gu_rms, granularity=granularity, multipliers=multipliers, row_chunk=row_chunk)
        uw, us = encode_fp8_awq_mse(gate_up_proj[e, inter_dim:], act_rms=gu_rms, granularity=granularity, multipliers=multipliers, row_chunk=row_chunk)
        dw, ds = encode_fp8_awq_mse(down_proj[e], act_rms=d_rms, granularity=granularity, multipliers=multipliers, row_chunk=row_chunk)
        g_w[e], g_s[e] = gw, gs
        u_w[e], u_s[e] = uw, us
        d_w[e], d_s[e] = dw, ds

    return {
        "gate_weight": g_w,
        "gate_weight_scale": g_s,
        "up_weight": u_w,
        "up_weight_scale": u_s,
        "down_weight": d_w,
        "down_weight_scale": d_s,
    }


def batched_encode_fp8_3d(
    w3d: torch.Tensor,
    *,
    granularity: str = "per-channel",
    method: str = "max",
    act_rms_3d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `[E, out, in]` weights to `(codes_float8_e4m3fn, scale_f32)`."""
    wf = w3d.detach().float()
    if method == "max":
        scale = fp8_tensor_or_channel_scale(wf, granularity=granularity)
        return fp8_codes_for(wf, scale), scale
    if method == "mse":
        e_cnt, out_dim, in_dim = wf.shape
        s_shape = (e_cnt, out_dim, 1) if granularity == "per-channel" else (e_cnt, 1, 1)
        codes = torch.empty_like(wf, dtype=torch.float8_e4m3fn)
        scales = torch.empty(s_shape, dtype=torch.float32, device=wf.device)
        for e in range(e_cnt):
            rms = act_rms_3d[e] if act_rms_3d is not None else None
            c_e, s_e = encode_fp8_awq_mse(wf[e], act_rms=rms, granularity=granularity)
            codes[e] = c_e
            scales[e] = s_e.view(s_shape[1:])
        return codes, scales
    raise ValueError(f"Unknown FP8 PTQ method {method!r}")


def project_into_fp8_cells(
    target: torch.Tensor,
    codes_f8: torch.Tensor,
    scale: torch.Tensor,
    margin: float = 0.95,
) -> torch.Tensor:
    """Anti-grid-center initialization: clamp `target` inside each FP8 code's rounding cell.

    Prevents masters from sitting on discrete FP8 grid centers (or flipping codes
    on step 0) while leaning `margin` of the way toward the BF16 teacher `target`.
    """
    s = scale.float().clamp(min=FP8_SCALE_MIN)
    lut = _e4m3_mag_lut(codes_f8.device)
    raw = codes_f8.view(torch.uint8)
    mag_idx = (raw & 0x7F).clamp(max=126).long()
    neg = (raw >> 7).bool()

    v = lut[mag_idx]
    v_prev = lut[(mag_idx - 1).clamp(min=0)]
    v_next = lut[(mag_idx + 1).clamp(max=126)]
    lo = torch.where(mag_idx > 0, 0.5 * (v_prev + v), torch.zeros_like(v))
    hi = torch.where(mag_idx < 126, 0.5 * (v + v_next), v)

    xt = target.float() / s
    mag = torch.where(neg, -xt, xt)
    mag = torch.minimum(torch.maximum(mag, v - margin * (v - lo)), v + margin * (hi - v))
    mag = torch.where(mag_idx == 0, mag.clamp(min=0.0), mag)
    return torch.where(neg, -mag, mag) * s


class FP8FixedScaleSTE(torch.autograd.Function):
    """Differentiable FP8 E4M3 fake quantizer with frozen scale and straight-through gradient."""

    @staticmethod
    def forward(ctx, master: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        s = scale.float().clamp(min=FP8_SCALE_MIN)
        codes = (master.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return codes.float() * s

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad, None


class FP8FixedCodeScaleSTE(torch.autograd.Function):
    """STE over dimensionless FP8 scale multiplier (`base_scale * scale_mult`) with frozen `F8_E4M3` weights (`pass3a`)."""

    @staticmethod
    def forward(ctx, scale_mult: torch.Tensor, base_scale: torch.Tensor, frozen_fp8: torch.Tensor) -> torch.Tensor:
        s = (base_scale.float() * scale_mult.float()).clamp(min=FP8_SCALE_MIN)
        vals = frozen_fp8.float()
        ctx.save_for_backward(vals, base_scale, scale_mult)
        return vals * s

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        vals, base_scale, scale_mult = ctx.saved_tensors
        prod = grad_w.float() * vals * base_scale.float()
        if scale_mult.ndim >= 2 and scale_mult.shape[-1] == 1 and scale_mult.shape[-2] == vals.shape[-2]:
            grad_mult = prod.sum(dim=-1, keepdim=True)
        elif scale_mult.ndim >= 2:
            grad_mult = prod.sum(dim=(-2, -1), keepdim=True)
        else:
            grad_mult = prod.sum().reshape_as(scale_mult)
        return grad_mult.to(scale_mult.dtype), None, None


# ---------------------------------------------------------------------------
# FP8 Student Modules
# ---------------------------------------------------------------------------


def _normalize_fp8_code_bytes(codes_f8: torch.Tensor) -> torch.Tensor:
    raw = codes_f8.view(torch.uint8)
    return torch.where((raw & 0x7F) == 0, torch.zeros_like(raw), raw)


class FP8MasterLinear(nn.Module):
    """Dense Linear with FP32 master + frozen FP8 scale via `FP8FixedScaleSTE`."""

    def __init__(
        self,
        master: torch.Tensor,
        scale: torch.Tensor,
        start_codes: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.qad_master = nn.Parameter(master.float(), requires_grad=True)
        self.register_buffer("qad_scale", scale.float())
        self.register_buffer("start_codes", start_codes.to(torch.float8_e4m3fn))
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = FP8FixedScaleSTE.apply(self.qad_master, self.qad_scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def code_flip_counts(self) -> tuple[int, int]:
        cur = fp8_codes_for(self.qad_master.detach(), self.qad_scale)
        c0 = _normalize_fp8_code_bytes(self.start_codes)
        c1 = _normalize_fp8_code_bytes(cur)
        return int((c1 != c0).sum()), int(c0.numel())


class PackedFP8Linear(nn.Module):
    """Frozen packed `F8_E4M3` dense Linear (~1 byte/param)."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight_fp8", weight_fp8.to(torch.float8_e4m3fn))
        self.register_buffer("weight_scale", weight_scale.float())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            w = fp8_decode(self.weight_fp8, self.weight_scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _fp8_ste_master_weight(
    master_e: torch.Tensor,
    scale_e: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    s = scale_e.float().clamp(min=FP8_SCALE_MIN)
    codes = (master_e.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return (codes.float() * s).to(dtype)


def _fp8_ste_scale_weight(
    scale_mult_e: torch.Tensor,
    base_scale_e: torch.Tensor,
    fp8_e: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    s = (base_scale_e.float() * scale_mult_e.float()).clamp(min=FP8_SCALE_MIN)
    vals = fp8_e.float()
    return (vals * s).to(dtype), vals


def _fp8_packed_weight(
    fp8_e: torch.Tensor,
    scale_e: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    return (fp8_e.float() * scale_e.float()).to(dtype)


def _fp8_scale_mult_grad(
    grad_w_e: torch.Tensor,
    vals_e: torch.Tensor,
    base_scale_e: torch.Tensor,
    scale_mult_3d: torch.Tensor,
) -> torch.Tensor:
    prod = grad_w_e.float() * vals_e * base_scale_e.float()
    if scale_mult_3d.ndim >= 3 and scale_mult_3d.shape[-1] == 1 and scale_mult_3d.shape[-2] == vals_e.shape[-2]:
        grad_mult = prod.sum(dim=-1, keepdim=True)
    elif scale_mult_3d.ndim >= 3:
        grad_mult = prod.sum(dim=(-2, -1), keepdim=True)
    else:
        grad_mult = prod.sum().reshape_as(scale_mult_3d[0])
    return grad_mult.to(scale_mult_3d.dtype)


class _FP8ExpertsSteScalesFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for `FP8Experts` in `ste_scales` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_scale_master: torch.Tensor,
        dn_scale_master: torch.Tensor,
        gu_base_scale: torch.Tensor,
        dn_base_scale: torch.Tensor,
        gu_fp8: torch.Tensor,
        dn_fp8: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e, _ = _fp8_ste_scale_weight(gu_scale_master[e], gu_base_scale[e], gu_fp8[e], dtype)
            w_dn_e, _ = _fp8_ste_scale_weight(dn_scale_master[e], dn_base_scale[e], dn_fp8[e], dtype)
            y_sorted[s0:s1] = qnv4._experts_mlp_forward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn
            )
        ctx.save_for_backward(
            x_sorted, sorted_w, gu_scale_master, dn_scale_master, gu_base_scale, dn_base_scale, gu_fp8, dn_fp8
        )
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_scale_master, dn_scale_master, gu_base_scale, dn_base_scale, gu_fp8, dn_fp8 = (
            ctx.saved_tensors
        )
        need_x, need_w, need_gu, need_dn = ctx.needs_input_grad[:4]
        if not (need_x or need_w or need_gu or need_dn):
            return (None,) * 10

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        grad_gu = torch.zeros_like(gu_scale_master) if need_gu else None
        grad_dn = torch.zeros_like(dn_scale_master) if need_dn else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e, vals_gu = _fp8_ste_scale_weight(gu_scale_master[e], gu_base_scale[e], gu_fp8[e], dtype)
            w_dn_e, vals_dn = _fp8_ste_scale_weight(dn_scale_master[e], dn_base_scale[e], dn_fp8[e], dtype)
            gx_e, gw_e, gw_gu_e, gw_dn_e = qnv4._experts_mlp_backward_slice(
                x_sorted[s0:s1],
                sorted_w[s0:s1],
                w_gu_e,
                w_dn_e,
                grad_y[s0:s1],
                ctx.act_fn,
                need_x=need_x,
                need_w=need_w,
                need_gu_w=need_gu,
                need_dn_w=need_dn,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
            if need_gu:
                grad_gu[e] = _fp8_scale_mult_grad(gw_gu_e, vals_gu, gu_base_scale[e], gu_scale_master)
            if need_dn:
                grad_dn[e] = _fp8_scale_mult_grad(gw_dn_e, vals_dn, dn_base_scale[e], dn_scale_master)
        return grad_x, grad_w, grad_gu, grad_dn, None, None, None, None, None, None


class _FP8ExpertsSteMastersFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for `FP8Experts` in `ste_masters` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_master: torch.Tensor,
        dn_master: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_scale: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e = _fp8_ste_master_weight(gu_master[e], gu_scale[e], dtype)
            w_dn_e = _fp8_ste_master_weight(dn_master[e], dn_scale[e], dtype)
            y_sorted[s0:s1] = qnv4._experts_mlp_forward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn
            )
        ctx.save_for_backward(x_sorted, sorted_w, gu_master, dn_master, gu_scale, dn_scale)
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_master, dn_master, gu_scale, dn_scale = ctx.saved_tensors
        need_x, need_w, need_gu, need_dn = ctx.needs_input_grad[:4]
        if not (need_x or need_w or need_gu or need_dn):
            return (None,) * 8

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        grad_gu = torch.zeros_like(gu_master) if need_gu else None
        grad_dn = torch.zeros_like(dn_master) if need_dn else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e = _fp8_ste_master_weight(gu_master[e], gu_scale[e], dtype)
            w_dn_e = _fp8_ste_master_weight(dn_master[e], dn_scale[e], dtype)
            gx_e, gw_e, gw_gu_e, gw_dn_e = qnv4._experts_mlp_backward_slice(
                x_sorted[s0:s1],
                sorted_w[s0:s1],
                w_gu_e,
                w_dn_e,
                grad_y[s0:s1],
                ctx.act_fn,
                need_x=need_x,
                need_w=need_w,
                need_gu_w=need_gu,
                need_dn_w=need_dn,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
            if need_gu:
                grad_gu[e] = gw_gu_e.to(grad_gu.dtype)
            if need_dn:
                grad_dn[e] = gw_dn_e.to(grad_dn.dtype)
        return grad_x, grad_w, grad_gu, grad_dn, None, None, None, None


class _FP8ExpertsPackedFn(torch.autograd.Function):
    """Layer-level routed MoE autograd for frozen `FP8Experts` in `packed` mode."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor,
        gu_fp8: torch.Tensor,
        dn_fp8: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_scale: torch.Tensor,
        active_pairs: tuple[tuple[int, int, int], ...],
        act_fn: nn.Module,
    ) -> torch.Tensor:
        y_sorted = torch.empty_like(x_sorted)
        dtype = x_sorted.dtype
        for e, s0, s1 in active_pairs:
            w_gu_e = _fp8_packed_weight(gu_fp8[e], gu_scale[e], dtype)
            w_dn_e = _fp8_packed_weight(dn_fp8[e], dn_scale[e], dtype)
            y_sorted[s0:s1] = qnv4._experts_mlp_forward_slice(
                x_sorted[s0:s1], sorted_w[s0:s1], w_gu_e, w_dn_e, act_fn
            )
        ctx.save_for_backward(x_sorted, sorted_w, gu_fp8, dn_fp8, gu_scale, dn_scale)
        ctx.active_pairs = active_pairs
        ctx.act_fn = act_fn
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_sorted, sorted_w, gu_fp8, dn_fp8, gu_scale, dn_scale = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        if not (need_x or need_w):
            return (None,) * 8

        grad_x = torch.empty_like(x_sorted) if need_x else None
        grad_w = torch.empty_like(sorted_w) if need_w else None
        dtype = x_sorted.dtype

        for e, s0, s1 in ctx.active_pairs:
            w_gu_e = _fp8_packed_weight(gu_fp8[e], gu_scale[e], dtype)
            w_dn_e = _fp8_packed_weight(dn_fp8[e], dn_scale[e], dtype)
            gx_e, gw_e, _, _ = qnv4._experts_mlp_backward_slice(
                x_sorted[s0:s1],
                sorted_w[s0:s1],
                w_gu_e,
                w_dn_e,
                grad_y[s0:s1],
                ctx.act_fn,
                need_x=need_x,
                need_w=need_w,
                need_gu_w=False,
                need_dn_w=False,
            )
            if need_x:
                grad_x[s0:s1] = gx_e
            if need_w:
                grad_w[s0:s1] = gw_e
        return grad_x, grad_w, None, None, None, None, None, None


class FP8Experts(nn.Module):
    """Drop-in replacement for `Qwen4ExpTextExperts` supporting `ste_masters`, `ste_scales`, and `packed`."""

    def __init__(
        self,
        mode: str,
        act_fn: nn.Module,
        *,
        gu_scale: torch.Tensor,
        dn_scale: torch.Tensor,
        gu_master: torch.Tensor | None = None,
        dn_master: torch.Tensor | None = None,
        gu_fp8: torch.Tensor | None = None,
        dn_fp8: torch.Tensor | None = None,
        gu_start_codes: torch.Tensor | None = None,
        dn_start_codes: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("ste_masters", "ste_scales", "packed"):
            raise ValueError(f"Unknown expert mode {mode!r}")
        self.mode = mode
        self.act_fn = act_fn
        self.num_experts = int(gu_scale.shape[0])

        if mode == "ste_masters":
            assert gu_master is not None and dn_master is not None
            self.gu_master = nn.Parameter(gu_master.float(), requires_grad=True)
            self.dn_master = nn.Parameter(dn_master.float(), requires_grad=True)
            self.register_buffer("gu_scale", gu_scale.float())
            self.register_buffer("dn_scale", dn_scale.float())
            if gu_start_codes is not None:
                self.register_buffer("gu_start_codes", gu_start_codes.to(torch.float8_e4m3fn))
                self.register_buffer("dn_start_codes", dn_start_codes.to(torch.float8_e4m3fn))
        elif mode == "ste_scales":
            assert gu_fp8 is not None and dn_fp8 is not None
            self.register_buffer("gu_fp8", gu_fp8.to(torch.float8_e4m3fn))
            self.register_buffer("dn_fp8", dn_fp8.to(torch.float8_e4m3fn))
            self.register_buffer("gu_base_scale", gu_scale.float().clamp(min=FP8_SCALE_MIN))
            self.register_buffer("dn_base_scale", dn_scale.float().clamp(min=FP8_SCALE_MIN))
            self.gu_scale_master = nn.Parameter(torch.ones_like(self.gu_base_scale), requires_grad=True)
            self.dn_scale_master = nn.Parameter(torch.ones_like(self.dn_base_scale), requires_grad=True)
            self.register_buffer("gu_start_scale", self.gu_base_scale.clone())
            self.register_buffer("dn_start_scale", self.dn_base_scale.clone())
        else:
            assert gu_fp8 is not None and dn_fp8 is not None
            self.register_buffer("gu_fp8", gu_fp8.to(torch.float8_e4m3fn))
            self.register_buffer("dn_fp8", dn_fp8.to(torch.float8_e4m3fn))
            self.register_buffer("gu_scale", gu_scale.float())
            self.register_buffer("dn_scale", dn_scale.float())

    def _expert_weights(self, idx: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "ste_masters":
            w_gu = FP8FixedScaleSTE.apply(self.gu_master[idx], self.gu_scale[idx]).to(dtype)
            w_dn = FP8FixedScaleSTE.apply(self.dn_master[idx], self.dn_scale[idx]).to(dtype)
            return w_gu, w_dn
        if self.mode == "ste_scales":
            w_gu = FP8FixedCodeScaleSTE.apply(self.gu_scale_master[idx], self.gu_base_scale[idx], self.gu_fp8[idx]).to(dtype)
            w_dn = FP8FixedCodeScaleSTE.apply(self.dn_scale_master[idx], self.dn_base_scale[idx], self.dn_fp8[idx]).to(dtype)
            return w_gu, w_dn
        with torch.no_grad():
            w_gu = fp8_decode(self.gu_fp8[idx], self.gu_scale[idx]).to(dtype)
            w_dn = fp8_decode(self.dn_fp8[idx], self.dn_scale[idx]).to(dtype)
        return w_gu, w_dn

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        routed = qnv4._route_tokens_by_expert(hidden_states, top_k_index, top_k_weights, self.num_experts)
        if routed is None:
            return torch.zeros_like(hidden_states)
        x_sorted, sorted_w, sorted_tok, active_pairs = routed

        if self.mode == "ste_masters":
            y_sorted = _FP8ExpertsSteMastersFn.apply(
                x_sorted,
                sorted_w,
                self.gu_master,
                self.dn_master,
                self.gu_scale,
                self.dn_scale,
                active_pairs,
                self.act_fn,
            )
        elif self.mode == "ste_scales":
            y_sorted = _FP8ExpertsSteScalesFn.apply(
                x_sorted,
                sorted_w,
                self.gu_scale_master,
                self.dn_scale_master,
                self.gu_base_scale,
                self.dn_base_scale,
                self.gu_fp8,
                self.dn_fp8,
                active_pairs,
                self.act_fn,
            )
        else:
            y_sorted = _FP8ExpertsPackedFn.apply(
                x_sorted,
                sorted_w,
                self.gu_fp8,
                self.dn_fp8,
                self.gu_scale,
                self.dn_scale,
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
        for master, scale, c0 in (
            (self.gu_master, self.gu_scale, self.gu_start_codes),
            (self.dn_master, self.dn_scale, self.dn_start_codes),
        ):
            cur = fp8_codes_for(master.detach(), scale)
            a = _normalize_fp8_code_bytes(c0)
            b = _normalize_fp8_code_bytes(cur)
            diff += int((a != b).sum())
            tot += int(a.numel())
        return diff, tot

    @torch.no_grad()
    def scale_flip_counts(self) -> tuple[int, int]:
        if self.mode != "ste_scales":
            return 0, 0
        diff = tot = 0
        for s_m, b_s, s0 in (
            (self.gu_scale_master, self.gu_base_scale, self.gu_start_scale),
            (self.dn_scale_master, self.dn_base_scale, self.dn_start_scale),
        ):
            cur = (b_s * s_m.detach()).clamp(min=FP8_SCALE_MIN)
            tol = 1e-6 * s0.abs().clamp(min=1e-6)
            diff += int(((cur - s0).abs() > tol).sum())
            tot += int(s0.numel())
        return diff, tot

    @torch.no_grad()
    def export_fp8_3d(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        if self.mode == "ste_masters":
            gu_c = fp8_codes_for(self.gu_master.detach(), self.gu_scale).cpu()
            dn_c = fp8_codes_for(self.dn_master.detach(), self.dn_scale).cpu()
            return {
                "gate_up_proj": (gu_c, self.gu_scale.float().cpu()),
                "down_proj": (dn_c, self.dn_scale.float().cpu()),
            }
        if self.mode == "ste_scales":
            gu_s = (self.gu_base_scale * self.gu_scale_master.detach()).clamp(min=FP8_SCALE_MIN).float().cpu()
            dn_s = (self.dn_base_scale * self.dn_scale_master.detach()).clamp(min=FP8_SCALE_MIN).float().cpu()
            return {
                "gate_up_proj": (self.gu_fp8.cpu(), gu_s),
                "down_proj": (self.dn_fp8.cpu(), dn_s),
            }
        return {
            "gate_up_proj": (self.gu_fp8.cpu(), self.gu_scale.float().cpu()),
            "down_proj": (self.dn_fp8.cpu(), self.dn_scale.float().cpu()),
        }


# ---------------------------------------------------------------------------
# CPU-First Load, Simulated FP8 N-gram Embedding, & Layer-by-Layer GPU Wrap
# ---------------------------------------------------------------------------


def simulate_ngram_fp8_inplace(model: nn.Module) -> int:
    """Simulate Splash FP8 `ngram_embedding` in place: `w.clamp(-448, 448).to(float8_e4m3fn).to(dtype)`."""
    count = 0
    for _, mod in model.named_modules():
        table = getattr(mod, "ngram_embedding", None)
        if isinstance(table, nn.Embedding):
            with torch.no_grad():
                w = table.weight.data
                w.clamp_(-E4M3_MAX, E4M3_MAX)
                w.copy_(w.to(torch.float8_e4m3fn).to(w.dtype))
            count += 1
    return count


def load_qwen4_bf16_cpu(
    model_dir: Path,
    *,
    student_ngram_fp8: bool = True,
) -> nn.Module:
    """CPU-first BF16 load keeping `ngram_embedding` + `visual` on CPU with bridge hooks."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    load_kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kw)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kw)

    if student_ngram_fp8:
        simulate_ngram_fp8_inplace(model)
    ctl.place_ngram_and_visual_on_cpu(model, "cpu")
    return model


def _save_fp8_qad_state_dir_or_pt(state: Mapping[str, Any], out_path: Path) -> Path:
    """Save `qwen4_fp8_qad_state_v1` to a `.pt` file or layer-sharded directory."""
    out_path = Path(out_path)
    if out_path.suffix == ".pt":
        qnv4._atomic_save_torch(dict(state), out_path)
        return out_path

    out_path.mkdir(parents=True, exist_ok=True)
    layers_dir = out_path / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    layer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    by_layer: dict[int, dict[str, Any]] = {}
    non_layer: dict[str, Any] = {"quantized_linears": {}, "quantized_experts_3d": {}}

    for name, entry in state["quantized_linears"].items():
        m = layer_pat.search(name)
        if m:
            lid = int(m.group(1))
            by_layer.setdefault(lid, {"quantized_linears": {}, "quantized_experts_3d": {}})["quantized_linears"][name] = entry
        else:
            non_layer["quantized_linears"][name] = entry

    for name, entry in state["quantized_experts_3d"].items():
        m = layer_pat.search(name)
        if m:
            lid = int(m.group(1))
            by_layer.setdefault(lid, {"quantized_linears": {}, "quantized_experts_3d": {}})["quantized_experts_3d"][name] = entry
        else:
            non_layer["quantized_experts_3d"][name] = entry

    layer_files: dict[str, str] = {}
    for lid in sorted(by_layer):
        rel = f"layers/layer_{lid:02d}.pt"
        torch.save(by_layer[lid], out_path / rel)
        layer_files[str(lid)] = rel
    torch.save(non_layer, out_path / "non_layer.pt")
    torch.save(state.get("act_rms", {}), out_path / "act_rms.pt")
    manifest = {
        "format": "qwen4_fp8_qad_state_v1",
        "granularity": state.get("granularity", "per-channel"),
        "multipliers": state.get("multipliers", list(FP8_MSE_MULTIPLIERS)),
        "num_linears": len(state["quantized_linears"]),
        "num_experts_3d": len(state["quantized_experts_3d"]),
        "layer_files": layer_files,
        "non_layer_file": "non_layer.pt",
        "act_rms_file": "act_rms.pt",
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_fp8_ptq_state(ptq_dir: Path | None) -> dict[str, Any]:
    """Load FP8 PTQ/QAD state from `fp8_state.pt`, `qad_state.pt`, or layer-sharded dir."""
    if ptq_dir is None:
        return {}
    p = Path(ptq_dir)
    raw: dict[str, Any] = {}
    if p.is_file():
        raw = torch.load(p, map_location="cpu", weights_only=False)
    elif (p / "fp8_state.pt").is_file():
        raw = torch.load(p / "fp8_state.pt", map_location="cpu", weights_only=False)
    elif (p / "qad_state.pt").is_file():
        raw = torch.load(p / "qad_state.pt", map_location="cpu", weights_only=False)
    elif (p / "manifest.json").is_file():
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
        act_rms = torch.load(p / manifest["act_rms_file"], map_location="cpu", weights_only=False)
        raw = {
            "quantized_linears": linears,
            "quantized_experts_3d": experts_3d,
            "act_rms": act_rms,
            "granularity": manifest.get("granularity", "per-channel"),
        }
    elif (p / "model.safetensors.index.json").is_file():
        from safetensors.torch import safe_open

        idx_data = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx_data.get("weight_map") or {}
        shard_to_keys: dict[str, list[str]] = {}
        for k, s in weight_map.items():
            shard_to_keys.setdefault(s, []).append(k)

        exp_pat = re.compile(
            r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale)$"
        )
        norm: dict[str, Any] = {}
        grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
        for shard_name, keys in sorted(shard_to_keys.items()):
            with safe_open(str(p / shard_name), framework="pt", device="cpu") as f:
                for k in keys:
                    m = exp_pat.match(k)
                    if m:
                        prefix, eid, proj, field = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                        grouped.setdefault(prefix, {}).setdefault(eid, {}).setdefault(proj, {})[field] = f.get_tensor(k)
                    elif k.endswith(".weight"):
                        base = k[: -len(".weight")]
                        if f"{base}.weight_scale" in weight_map:
                            norm[qnv4._canonical_layer_key(base)] = {
                                "weight": f.get_tensor(k),
                                "scale": None,
                            }
                    elif k.endswith(".weight_scale"):
                        base = k[: -len(".weight_scale")]
                        ckey = qnv4._canonical_layer_key(base)
                        if ckey in norm:
                            norm[ckey]["scale"] = f.get_tensor(k)

                for shard_k in keys:
                    if shard_k.endswith(".weight_scale") and not exp_pat.match(shard_k):
                        base = shard_k[: -len(".weight_scale")]
                        ckey = qnv4._canonical_layer_key(base)
                        if ckey in norm and norm[ckey]["scale"] is None:
                            norm[ckey]["scale"] = f.get_tensor(shard_k)

        # Fill any dense weight_scale whose shard appeared before its weight shard.
        missing_scale_bases = [
            base for k in weight_map
            if k.endswith(".weight") and not exp_pat.match(k)
            for base in (k[: -len(".weight")],)
            if f"{base}.weight_scale" in weight_map
            and (norm.get(qnv4._canonical_layer_key(base), {}).get("scale") is None)
        ]
        if missing_scale_bases:
            scale_shards: dict[str, list[str]] = {}
            for base in missing_scale_bases:
                sk = f"{base}.weight_scale"
                scale_shards.setdefault(weight_map[sk], []).append(base)
            for shard_name, bases in scale_shards.items():
                with safe_open(str(p / shard_name), framework="pt", device="cpu") as f:
                    for base in bases:
                        norm[qnv4._canonical_layer_key(base)]["scale"] = f.get_tensor(f"{base}.weight_scale")

        for prefix, by_eid in grouped.items():
            eids = sorted(by_eid)
            ckey = qnv4._canonical_layer_key(f"{prefix}.mlp.experts")
            gw = torch.stack([by_eid[e]["gate_proj"]["weight"] for e in eids], dim=0)
            uw = torch.stack([by_eid[e]["up_proj"]["weight"] for e in eids], dim=0)
            gs = torch.stack([by_eid[e]["gate_proj"]["weight_scale"] for e in eids], dim=0)
            us = torch.stack([by_eid[e]["up_proj"]["weight_scale"] for e in eids], dim=0)
            dw = torch.stack([by_eid[e]["down_proj"]["weight"] for e in eids], dim=0)
            ds = torch.stack([by_eid[e]["down_proj"]["weight_scale"] for e in eids], dim=0)
            norm[f"{ckey}.gate_up_proj"] = {
                "weight": torch.cat([gw, uw], dim=1).contiguous(),
                "scale": torch.cat([gs, us], dim=1).contiguous(),
            }
            norm[f"{ckey}.down_proj"] = {
                "weight": dw.contiguous(),
                "scale": ds.contiguous(),
            }
        by_eid_clear = None
        grouped.clear()
        del by_eid_clear

        act_file = p / "act_rms_only.pt"
        if act_file.is_file():
            act_obj = torch.load(act_file, map_location="cpu", weights_only=False)
            act_dict = act_obj.get("act_rms", act_obj) if isinstance(act_obj, dict) else {}
            if act_dict:
                norm["__act_rms__"] = {qnv4._canonical_layer_key(k): v for k, v in act_dict.items()}
        return norm
    else:
        return {}

    if "quantized_linears" not in raw and "quantized_experts_3d" not in raw:
        return raw

    norm: dict[str, Any] = {}
    for k, entry in (raw.get("quantized_linears") or {}).items():
        ckey = qnv4._canonical_layer_key(k)
        norm[ckey] = {"weight": entry["weight"], "scale": entry["weight_scale"]}
    for k, entry in (raw.get("quantized_experts_3d") or {}).items():
        ckey = qnv4._canonical_layer_key(k)
        norm[f"{ckey}.gate_up_proj"] = {
            "weight": torch.cat([entry["gate_weight"], entry["up_weight"]], dim=1),
            "scale": torch.cat([entry["gate_weight_scale"], entry["up_weight_scale"]], dim=1),
        }
        norm[f"{ckey}.down_proj"] = {
            "weight": entry["down_weight"],
            "scale": entry["down_weight_scale"],
        }
    if raw.get("act_rms"):
        norm["__act_rms__"] = {qnv4._canonical_layer_key(k): v for k, v in raw["act_rms"].items()}
    return norm


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for path in ("model.language_model.layers", "model.layers", "backbone.layers", "layers"):
        node: Any = base
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if isinstance(node, nn.ModuleList) and len(node) > 0:
            return node
    return None


def _move_module_non_cpu_subtrees_to(mod: nn.Module, dev: torch.device) -> None:
    if dev.type != "cuda":
        return
    cpu_param_ids: set[int] = set()
    cpu_buf_ids: set[int] = set()
    for name, sub in mod.named_modules():
        if "ngram_embedding" in name or name == "visual" or name.endswith(".visual") or ".visual." in name:
            for p in sub.parameters():
                cpu_param_ids.add(id(p))
            for b in sub.buffers():
                cpu_buf_ids.add(id(b))
    for pname, p in mod.named_parameters():
        if id(p) not in cpu_param_ids and "ngram_embedding" not in pname and ".visual." not in pname and p.device != dev:
            p.data = p.data.to(dev)
    for bname, b in mod.named_buffers():
        if id(b) not in cpu_buf_ids and "ngram_embedding" not in bname and ".visual." not in bname and b.device != dev:
            b.data = b.data.to(dev)


def setup_fp8_qad_student(
    model: nn.Module,
    *,
    mode: str,
    active_layers: set[int],
    granularity: str = "per-channel",
    ptq_state: Mapping[str, Any] | None = None,
    lora_deltas: Mapping[str, torch.Tensor] | None = None,
    ptq_method: str = "max",
    margin: float = 0.95,
    train_dense_in_pass3b: bool = False,
    student_ngram_fp8: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Wrap BF16 `qwen4_exp` layer-by-layer into an FP8 QAD student and move non-CPU layers to `device`.

    All FP32 masters are initialized from the BF16 teacher via
    `project_into_fp8_cells(teacher_w, ptq_codes, scale, margin=0.95)` (never from
    decoded FP8 alone). `ngram_embedding` + `visual` remain on CPU with bridge hooks.
    """
    dev = torch.device(device)
    ptq_state = ptq_state or {}
    act_rms_map: Mapping[str, torch.Tensor] = ptq_state.get("__act_rms__", {})

    if student_ngram_fp8:
        simulate_ngram_fp8_inplace(model)
    ctl.place_ngram_and_visual_on_cpu(model, "cpu")

    dense_targets, expert_targets, num_layers = qnv4.discover_qwen4_targets(model)
    for p in model.parameters():
        p.requires_grad_(False)

    dense_by_layer: dict[int, list[qnv4.DenseTarget]] = {}
    for dt in dense_targets:
        dense_by_layer.setdefault(dt.layer_idx, []).append(dt)
    experts_by_layer: dict[int, list[qnv4.ExpertTarget]] = {}
    for et in expert_targets:
        experts_by_layer.setdefault(et.layer_idx, []).append(et)

    full_name_map = {
        **{dt.canonical_key: dt.name for dt in dense_targets},
        **{et.canonical_key: et.name for et in expert_targets},
    }
    del dense_targets, expert_targets

    master_params: list[tuple[str, nn.Parameter]] = []
    scale_params: list[tuple[str, nn.Parameter]] = []
    master_modules: list[tuple[str, Any]] = []
    scale_modules: list[tuple[str, FP8Experts]] = []
    all_fp8_modules: list[tuple[str, Any]] = []

    decoder_layers = _find_decoder_layers(model)

    # Move non-layer global text modules (embed_tokens, lm_head, final norm, hc_mixer) first
    if dev.type == "cuda":
        layer_param_ids: set[int] = set()
        layer_buf_ids: set[int] = set()
        if decoder_layers is not None:
            for lyr in decoder_layers:
                layer_param_ids.update(id(p) for p in lyr.parameters())
                layer_buf_ids.update(id(b) for b in lyr.buffers())
        for pname, p in model.named_parameters():
            if id(p) not in layer_param_ids and "ngram_embedding" not in pname and ".visual." not in pname and p.device != dev:
                p.data = p.data.to(dev)
        for bname, b in model.named_buffers():
            if id(b) not in layer_buf_ids and "ngram_embedding" not in bname and ".visual." not in bname and b.device != dev:
                b.data = b.data.to(dev)

    # Layer-by-layer wrap & move to `dev` so full BF16 + FP32 masters never coexist on GPU
    for layer_idx in range(num_layers):
        for dt in dense_by_layer.pop(layer_idx, ()):
            w_teacher = dt.module.weight.detach().to(device=dev, dtype=torch.float32)
            if lora_deltas and dt.canonical_key in lora_deltas:
                w_teacher = w_teacher + lora_deltas[dt.canonical_key].to(device=dev, dtype=torch.float32)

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
                codes_f8 = saved["weight"].to(device=dev, dtype=torch.float8_e4m3fn)
                scale_f32 = saved["scale"].to(device=dev, dtype=torch.float32)
            elif ptq_method == "mse" or mode == "bscode-splash":
                rms = act_rms_map.get(dt.canonical_key)
                codes_f8, scale_f32 = encode_fp8_awq_mse(w_teacher, act_rms=rms, granularity=granularity)
            else:
                scale_f32 = fp8_tensor_or_channel_scale(w_teacher, granularity=granularity)
                codes_f8 = fp8_codes_for(w_teacher, scale_f32)

            bias = dt.module.bias.detach().to(dev) if dt.module.bias is not None else None
            if dense_active:
                master_w = project_into_fp8_cells(w_teacher, codes_f8, scale_f32, margin=margin)
                wrapped: nn.Module = FP8MasterLinear(master_w, scale_f32, codes_f8, bias=bias).to(dev)
                master_params.append((dt.canonical_key, wrapped.qad_master))
                master_modules.append((dt.canonical_key, wrapped))
            else:
                wrapped = PackedFP8Linear(codes_f8, scale_f32, bias=bias).to(dev)

            qnv4._set_submodule(model, dt.name, wrapped)
            all_fp8_modules.append((dt.canonical_key, wrapped))
            del w_teacher, dt

        for et in experts_by_layer.pop(layer_idx, ()):
            orig = et.module
            gu_teacher = orig.gate_up_proj.detach().to(device=dev, dtype=torch.float32)
            dn_teacher = orig.down_proj.detach().to(device=dev, dtype=torch.float32)
            act_fn = orig.act_fn

            if mode == "pass3b":
                exp_mode = "ste_masters" if et.layer_idx in active_layers else "packed"
            elif mode in ("pass3a", "pass3c-train", "bscode-splash"):
                exp_mode = "ste_scales"
            else:
                exp_mode = "packed"

            saved_gu = ptq_state.get(f"{et.canonical_key}.gate_up_proj")
            saved_dn = ptq_state.get(f"{et.canonical_key}.down_proj")
            if saved_gu is not None and saved_dn is not None:
                gu_fp8 = saved_gu["weight"].to(device=dev, dtype=torch.float8_e4m3fn)
                gu_scale = saved_gu["scale"].to(device=dev, dtype=torch.float32)
                dn_fp8 = saved_dn["weight"].to(device=dev, dtype=torch.float8_e4m3fn)
                dn_scale = saved_dn["scale"].to(device=dev, dtype=torch.float32)
            else:
                gu_rms = act_rms_map.get(f"{et.canonical_key}.gate_up")
                dn_rms = act_rms_map.get(f"{et.canonical_key}.down")
                if ptq_method == "mse":
                    res_e = encode_moe_experts_fp8_awq_mse(gu_teacher, dn_teacher, gu_rms, dn_rms, granularity=granularity)
                    gu_fp8 = torch.cat([res_e["gate_weight"], res_e["up_weight"]], dim=1)
                    gu_scale = torch.cat([res_e["gate_weight_scale"], res_e["up_weight_scale"]], dim=1)
                    if gu_scale.ndim == 2:
                        gu_scale = gu_scale.unsqueeze(-1)
                    dn_fp8 = res_e["down_weight"]
                    dn_scale = res_e["down_weight_scale"]
                    if dn_scale.ndim == 2:
                        dn_scale = dn_scale.unsqueeze(-1)
                else:
                    gu_fp8, gu_scale = batched_encode_fp8_3d(gu_teacher, granularity=granularity, method="max")
                    dn_fp8, dn_scale = batched_encode_fp8_3d(dn_teacher, granularity=granularity, method="max")

            if gu_scale.ndim == 2:
                gu_scale = gu_scale.unsqueeze(-1)
            if dn_scale.ndim == 2:
                dn_scale = dn_scale.unsqueeze(-1)

            if exp_mode == "ste_masters":
                gu_master = project_into_fp8_cells(gu_teacher, gu_fp8, gu_scale, margin=margin)
                dn_master = project_into_fp8_cells(dn_teacher, dn_fp8, dn_scale, margin=margin)
                wrapped_exp = FP8Experts(
                    "ste_masters",
                    act_fn,
                    gu_scale=gu_scale,
                    dn_scale=dn_scale,
                    gu_master=gu_master,
                    dn_master=dn_master,
                    gu_start_codes=gu_fp8,
                    dn_start_codes=dn_fp8,
                ).to(dev)
                master_params.append((f"{et.canonical_key}.gate_up_proj", wrapped_exp.gu_master))
                master_params.append((f"{et.canonical_key}.down_proj", wrapped_exp.dn_master))
                master_modules.append((et.canonical_key, wrapped_exp))
            elif exp_mode == "ste_scales":
                wrapped_exp = FP8Experts(
                    "ste_scales",
                    act_fn,
                    gu_scale=gu_scale,
                    dn_scale=dn_scale,
                    gu_fp8=gu_fp8,
                    dn_fp8=dn_fp8,
                ).to(dev)
                scale_params.append((f"{et.canonical_key}.gate_up_proj.scale", wrapped_exp.gu_scale_master))
                scale_params.append((f"{et.canonical_key}.down_proj.scale", wrapped_exp.dn_scale_master))
                scale_modules.append((et.canonical_key, wrapped_exp))
            else:
                wrapped_exp = FP8Experts(
                    "packed",
                    act_fn,
                    gu_scale=gu_scale,
                    dn_scale=dn_scale,
                    gu_fp8=gu_fp8,
                    dn_fp8=dn_fp8,
                ).to(dev)

            qnv4._set_submodule(model, et.name, wrapped_exp)
            all_fp8_modules.append((et.canonical_key, wrapped_exp))
            del gu_teacher, dn_teacher, orig, et

        if decoder_layers is not None and layer_idx < len(decoder_layers):
            _move_module_non_cpu_subtrees_to(decoder_layers[layer_idx], dev)

    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_gib = torch.cuda.memory_allocated() / (2**30)
        free_gib = free_b / (2**30)
        print(
            f"[fp8-place] alloc_gib={alloc_gib:.2f} free_gib={free_gib:.2f}/{total_b / 2**30:.2f}",
            flush=True,
        )

    return {
        "num_layers": num_layers,
        "granularity": granularity,
        "master_params": master_params,
        "scale_params": scale_params,
        "master_modules": master_modules,
        "scale_modules": scale_modules,
        "all_fp8_modules": all_fp8_modules,
        "full_name_map": full_name_map,
    }


def _symlink_fp8_alias(qad_pt: Path, fp8_pt: Path) -> None:
    """Point `fp8_state.pt` at `qad_state.pt` via symlink to avoid duplicate 32 GB checkpoints."""
    if fp8_pt.is_symlink() or fp8_pt.exists():
        fp8_pt.unlink()
    fp8_pt.symlink_to(qad_pt.name)


@torch.no_grad()
def collect_fp8_state(setup_info: Mapping[str, Any]) -> dict[str, Any]:
    """Snapshot every dense and routed expert module as `(weight F8_E4M3, scale F32)`."""
    state: dict[str, Any] = {}
    for ckey, mod in setup_info["all_fp8_modules"]:
        if isinstance(mod, FP8MasterLinear):
            codes = fp8_codes_for(mod.qad_master.detach(), mod.qad_scale)
            state[ckey] = {"weight": codes.cpu(), "scale": mod.qad_scale.float().cpu()}
        elif isinstance(mod, PackedFP8Linear):
            state[ckey] = {"weight": mod.weight_fp8.cpu(), "scale": mod.weight_scale.float().cpu()}
        elif isinstance(mod, FP8Experts):
            ex = mod.export_fp8_3d()
            for sub_name, (w_f8, s_f32) in ex.items():
                state[f"{ckey}.{sub_name}"] = {"weight": w_f8, "scale": s_f32}
    return state


def to_export_fp8_qad_state(
    fp8_state: Mapping[str, Any],
    full_name_map: Mapping[str, str] | None = None,
    *,
    granularity: str = "per-channel",
    act_rms: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Convert canonical `fp8_state` into `qwen4_fp8_qad_state_v1` for `export_fp8_qwen4.py`."""
    full_name_map = full_name_map or {}
    q_linears: dict[str, dict[str, Any]] = {}
    q_experts: dict[str, dict[str, torch.Tensor]] = {}
    expert_pairs: dict[str, dict[str, Mapping[str, Any]]] = {}

    for ckey, val in fp8_state.items():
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
                "weight": val["weight"].to(torch.float8_e4m3fn).cpu(),
                "weight_scale": val["scale"].float().cpu(),
            }

    for base, pair in expert_pairs.items():
        gu = pair["gu"]
        dn = pair["dn"]
        half = gu["weight"].shape[1] // 2
        full_name = full_name_map.get(base, base)
        gs_raw = gu["scale"].float()
        if gs_raw.shape[1] == 2 * half:
            g_scale = gs_raw[:, :half].contiguous()
            u_scale = gs_raw[:, half:].contiguous()
        else:
            g_scale = gs_raw.reshape(gs_raw.shape[0], 1).contiguous()
            u_scale = g_scale.clone()
        ds_raw = dn["scale"].float()
        d_scale = ds_raw if ds_raw.shape[1] == dn["weight"].shape[1] else ds_raw.reshape(ds_raw.shape[0], 1).contiguous()

        q_experts[full_name] = {
            "gate_weight": gu["weight"][:, :half, :].contiguous().to(torch.float8_e4m3fn).cpu(),
            "gate_weight_scale": g_scale.cpu(),
            "up_weight": gu["weight"][:, half:, :].contiguous().to(torch.float8_e4m3fn).cpu(),
            "up_weight_scale": u_scale.cpu(),
            "down_weight": dn["weight"].contiguous().to(torch.float8_e4m3fn).cpu(),
            "down_weight_scale": d_scale.cpu(),
        }

    return {
        "format": "qwen4_fp8_qad_state_v1",
        "granularity": granularity,
        "quantized_linears": q_linears,
        "quantized_experts_3d": q_experts,
        "act_rms": dict(act_rms or {}),
        "multipliers": list(FP8_MSE_MULTIPLIERS),
    }


# ---------------------------------------------------------------------------
# Init-PTQ (Activation-Weighted FP8 Scale Search)
# ---------------------------------------------------------------------------


def quantize_model_fp8_awq_mse(
    model: nn.Module,
    act_rms_map: Mapping[str, torch.Tensor],
    *,
    granularity: str = "per-channel",
    quant_device: str = "cpu",
    multipliers: Sequence[float] = FP8_MSE_MULTIPLIERS,
) -> dict[str, Any]:
    """Quantize all target 2D linears and 3D MoE experts in `model` to FP8 using `act_rms_map`."""
    modules = dict(model.named_modules())
    linear_names = sorted(n for n, m in modules.items() if isinstance(m, nn.Linear) and awq.is_quantized_linear_name(n))

    quantized: dict[str, dict[str, Any]] = {}
    for name in linear_names:
        w = modules[name].weight.detach().to(quant_device)
        rms = act_rms_map.get(name)
        if rms is not None:
            rms = rms.to(quant_device)
        w_fp8, s_f32 = encode_fp8_awq_mse(w, act_rms=rms, granularity=granularity, multipliers=multipliers)
        quantized[name] = {
            "kind": "linear",
            "weight": w_fp8.cpu(),
            "weight_scale": s_f32.cpu(),
        }

    experts_3d: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod in modules.items():
        if awq.is_quantized_experts_name(name) and hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            gu = mod.gate_up_proj.detach().to(quant_device)
            dn = mod.down_proj.detach().to(quant_device)
            gu_rms = act_rms_map.get(f"{name}.gate_up")
            dn_rms = act_rms_map.get(f"{name}.down")
            if gu_rms is not None:
                gu_rms = gu_rms.to(quant_device)
            if dn_rms is not None:
                dn_rms = dn_rms.to(quant_device)
            experts_3d[name] = {
                k: v.cpu()
                for k, v in encode_moe_experts_fp8_awq_mse(
                    gu, dn, gu_rms, dn_rms, granularity=granularity, multipliers=multipliers
                ).items()
            }

    return {
        "format": "qwen4_fp8_qad_state_v1",
        "granularity": granularity,
        "quantized_linears": quantized,
        "quantized_experts_3d": experts_3d,
        "act_rms": {k: v.cpu().float() for k, v in act_rms_map.items()},
        "multipliers": list(multipliers),
    }


def _run_fp8_calib_forward(
    model: nn.Module,
    seg: Sequence[int],
    compute_dev: str,
    fwd_kwargs: Mapping[str, Any],
) -> int:
    """Run one calibration forward segment in its own frame so OOM cleanup frees all tensors."""
    ids = torch.tensor([list(seg)], dtype=torch.long, device=compute_dev)
    model(input_ids=ids, **fwd_kwargs)
    return len(seg)


def run_fp8_ptq_init(
    model_dir: Path,
    calib_path: Path | None,
    out_dir: Path,
    *,
    reuse_act_rms: Path | None = None,
    granularity: str = "per-channel",
    max_seq_len: int = 0,
    max_samples: int = 0,
    student_ngram_fp8: bool = True,
    device: str = "auto",
) -> dict[str, Any]:
    """Collect calibration activation RMS (`calib_act_256.jsonl.gz`) or reuse saved `act_rms`, then init FP8 scales."""
    t0 = time.perf_counter()
    compute_dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    out_dir = Path(out_dir)

    model = load_qwen4_bf16_cpu(model_dir, student_ngram_fp8=student_ngram_fp8)
    model.eval()
    ctx_limit = 0
    total_tokens = 0
    num_chunks = 0

    if reuse_act_rms is not None:
        raw_act = awq.load_qad_state(Path(reuse_act_rms))
        act_rms_map = {k: v.float() for k, v in (raw_act.get("act_rms") or {}).items()}
        print(f"[fp8-init-ptq] Reusing {len(act_rms_map)} saved act_rms tensors from {reuse_act_rms} (skipping forward calib!)", flush=True)
        # Keep model on CPU and quantize weight-by-weight on compute_dev so zero full-model VRAM overhead
        quant_model_fn_dev = compute_dev
        awq.place_qwen4_for_calibration  # referenced below only if needed
        state = quantize_model_fp8_awq_mse(model, act_rms_map, granularity=granularity, quant_device=quant_model_fn_dev)
        state["meta"] = {
            "model_dir": str(model_dir),
            "calib_path": str(reuse_act_rms),
            "reused_act_rms": True,
            "granularity": granularity,
            "ctx_limit": 0,
            "total_tokens": 0,
            "num_chunks": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if out_dir.suffix == ".pt":
            saved = _save_fp8_qad_state_dir_or_pt(state, out_dir)
            print(f"[fp8-init-ptq] Saved FP8 state to {saved} in {state['meta']['elapsed_s']}s", flush=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            qad_pt = _save_fp8_qad_state_dir_or_pt(state, out_dir / "qad_state.pt")
            fp8_pt = out_dir / "fp8_state.pt"
            _symlink_fp8_alias(qad_pt, fp8_pt)
            print(f"[fp8-init-ptq] Saved {qad_pt} (-> {fp8_pt.name}) in {state['meta']['elapsed_s']}s", flush=True)
        return state

    if calib_path is None:
        raise ValueError("calib_path is required when reuse_act_rms is None")

    awq.place_qwen4_for_calibration(model, compute_dev)
    if str(compute_dev).startswith("cuda"):
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_gib = torch.cuda.memory_allocated() / (2**30)
        free_gib = free_b / (2**30)
        print(
            f"[fp8-ptq-place] alloc_gib={alloc_gib:.2f} free_gib={free_gib:.2f}/{total_b / 2**30:.2f}",
            flush=True,
        )

    if max_seq_len > 0:
        ctx_limit = int(max_seq_len)
    elif str(compute_dev).startswith("cuda"):
        free_b, _ = torch.cuda.mem_get_info(0)
        ctx_limit = ctl.compute_eager_forward_context_limit(model_dir, free_b)
    else:
        ctx_limit = ctl.compute_eager_forward_context_limit(model_dir, 32 * (1024**3))

    tok = awq.load_tokenizer(model_dir)
    seqs = awq.tokenize_calib_rows(calib_path, tok, max_samples=max_samples)
    # Process sequences individually (never mega-concatenate across rows), clipped at eager ctx limit
    chunks: list[list[int]] = []
    for seq in seqs:
        if len(seq) <= ctx_limit:
            chunks.append(list(seq))
        else:
            for start in range(0, len(seq), ctx_limit):
                chunks.append(list(seq[start : start + ctx_limit]))

    num_chunks = len(chunks)
    fwd_params = inspect.signature(model.forward).parameters
    fwd_kwargs: dict[str, Any] = {"use_cache": False}
    if "logits_to_keep" in fwd_params:
        fwd_kwargs["logits_to_keep"] = 1

    collector = awq.ActivationCollector(model)
    observed_oom_len: int | None = None
    with torch.inference_mode():
        for idx, ch in enumerate(chunks, start=1):
            if observed_oom_len is not None and observed_oom_len > 1024:
                cur_max = min(len(ch), max(1024, observed_oom_len // 2))
            else:
                cur_max = len(ch)
            pending: list[Sequence[int]] = [ch[s : s + cur_max] for s in range(0, len(ch), max(1, cur_max))]
            while pending:
                seg = pending.pop(0)
                if not seg:
                    continue
                if observed_oom_len is not None and observed_oom_len > 1024 and len(seg) >= observed_oom_len:
                    sub_max = max(1024, observed_oom_len // 2)
                    pending = [seg[s : s + sub_max] for s in range(0, len(seg), sub_max)] + pending
                    continue
                try:
                    total_tokens += _run_fp8_calib_forward(model, seg, compute_dev, fwd_kwargs)
                except torch.OutOfMemoryError as exc:
                    exc.__traceback__ = None
                    del exc
                    gc.collect()
                    if str(compute_dev).startswith("cuda"):
                        torch.cuda.empty_cache()
                    n_seg = len(seg)
                    if observed_oom_len is None or n_seg < observed_oom_len:
                        observed_oom_len = n_seg
                    if n_seg <= 1024:
                        print(f"[fp8-ptq-calib] GPU OOM at len={n_seg} <= 1024; skipping segment", flush=True)
                        continue
                    mid = n_seg // 2
                    print(
                        f"[fp8-ptq-calib] GPU OOM at len={n_seg}, halving to {mid} (oom_floor={observed_oom_len})",
                        flush=True,
                    )
                    pending = [seg[:mid], seg[mid:]] + pending
            if idx % 16 == 0 or idx == len(chunks):
                print(
                    f"[fp8-ptq-calib] chunk {idx}/{len(chunks)} tokens={total_tokens} eager_ctx={ctx_limit}",
                    flush=True,
                )
    act_rms_map = collector.rms_dict()
    collector.remove()

    state = quantize_model_fp8_awq_mse(model, act_rms_map, granularity=granularity, quant_device=compute_dev)
    state["meta"] = {
        "model_dir": str(model_dir),
        "calib_path": str(calib_path),
        "granularity": granularity,
        "ctx_limit": ctx_limit,
        "total_tokens": total_tokens,
        "num_chunks": num_chunks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    if out_dir.suffix == ".pt":
        saved = _save_fp8_qad_state_dir_or_pt(state, out_dir)
        print(f"[fp8-init-ptq] Saved FP8 state to {saved} in {state['meta']['elapsed_s']}s", flush=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        qad_pt = _save_fp8_qad_state_dir_or_pt(state, out_dir / "qad_state.pt")
        fp8_pt = out_dir / "fp8_state.pt"
        _symlink_fp8_alias(qad_pt, fp8_pt)
        print(f"[fp8-init-ptq] Saved {qad_pt} (-> {fp8_pt.name}) in {state['meta']['elapsed_s']}s", flush=True)
    return state


# ---------------------------------------------------------------------------
# Training Loop (Single-Backward Chunked Sparse KL)
# ---------------------------------------------------------------------------


def run_fp8_qad_training_loop(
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
    """Run STE-FP8 QAD optimization over cached sparse teacher-logit samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    master_params: list[tuple[str, nn.Parameter]] = list(setup_info["master_params"])
    scale_params: list[tuple[str, nn.Parameter]] = list(setup_info["scale_params"])
    trainable = [p for _, p in master_params] + [p for _, p in scale_params]

    opt, opt_kind = qnv4.build_optimizer(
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
        qnv4._atomic_save_torch(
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
    final_flips = qnv4.compute_codes_and_scales_changed(setup_info)
    observed_oom_len: int | None = None

    try:
        qnv4._log_metric(
            mfh,
            {
                "event": "start",
                "mode": mode,
                "granularity": setup_info.get("granularity", "per-channel"),
                "optimizer": opt_kind,
                "samples": len(samples),
                "total_steps": total_steps,
                "master_params": sum(p.numel() for _, p in master_params),
                "scale_params": sum(p.numel() for _, p in scale_params),
                **final_flips,
            },
        )

        while step < total_steps and cursor < len(order) and not stop_flag["term"]:
            factor = qnv4._lr_factor(step, total_steps, warmup_steps, lr_min_ratio)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * factor

            batch_indices = order[cursor : cursor + grad_accum]
            cursor += len(batch_indices)
            if not batch_indices:
                break

            step_t0 = time.time()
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
                        l_inc, h_inc, t_inc = qnv4._run_qad_sample_step(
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
                        f"[fp8-train] GPU OOM at seq_len={cur_seq_len}; skipping >= {observed_oom_len}",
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

            with torch.no_grad():
                for _, sp in scale_params:
                    sp.clamp_(min=0.05, max=20.0)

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
                rec.update(qnv4.compute_codes_and_scales_changed(setup_info))

            qnv4._log_metric(mfh, rec)
            history.append(rec)

            if save_every > 0 and step % save_every == 0:
                save_resume_state()

        save_resume_state()
        final_flips = qnv4.compute_codes_and_scales_changed(setup_info)
        qnv4._log_metric(mfh, {"event": "done", "mode": mode, "steps": step, **final_flips})
    finally:
        mfh.close()
        try:
            signal.signal(signal.SIGTERM, prev_handler)
        except ValueError:
            pass

    fp8_state = collect_fp8_state(setup_info)
    qad_export_state = to_export_fp8_qad_state(
        fp8_state,
        setup_info.get("full_name_map"),
        granularity=str(setup_info.get("granularity", "per-channel")),
    )
    del fp8_state
    qad_pt = out_dir / "qad_state.pt"
    qnv4._atomic_save_torch(qad_export_state, qad_pt)
    _symlink_fp8_alias(qad_pt, out_dir / "fp8_state.pt")
    resume_pt = out_dir / "state.pt"
    if resume_pt.is_file():
        resume_pt.unlink()
    return {
        "steps": step,
        "history": history,
        "final_flips": final_flips,
        "fp8_state_path": str(out_dir / "fp8_state.pt"),
        "qad_state_path": str(qad_pt),
    }


def run_pass3c_rollout_fp8(args: argparse.Namespace) -> int:
    if not args.probes_jsonl:
        raise SystemExit("--mode pass3c-rollout requires --probes-jsonl")
    rollout_dir = Path(args.rollout_shards_dir or (args.out_dir / "rollout_shards"))
    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    tok = ctl.load_qwen4_tokenizer(args.tokenizer_dir or args.model_dir, args.chat_template)
    context_limit = ctl.resolve_context_limit(args.model_dir, dev, args.max_seq_len)

    student = load_qwen4_bf16_cpu(args.model_dir, student_ngram_fp8=args.student_ngram_fp8)
    ptq_state = load_fp8_ptq_state(args.ptq_dir)
    setup_fp8_qad_student(
        student,
        mode="pass3c-rollout",
        active_layers=set(),
        granularity=args.granularity,
        ptq_state=ptq_state,
        ptq_method=args.ptq_method,
        student_ngram_fp8=args.student_ngram_fp8,
        device=dev,
    )

    prefixes = qnv4._extract_probe_prefixes(args.probes_jsonl, tok, min_turn=args.min_probe_turn, max_probes=args.max_rollouts)
    rollout_rows: list[dict[str, Any]] = []
    for p in prefixes:
        gen_ids, reason = qnv4.generate_student_continuation(
            student,
            p["prompt_ids"],
            tok,
            dev,
            context_limit=context_limit,
            temperature=args.rollout_temp,
        )
        if not gen_ids:
            continue
        rollout_rows.append({
            "id": p["id"],
            "source": p["source"],
            "reasoning_effort": p["reasoning_effort"],
            "input_ids": p["prompt_ids"] + gen_ids,
            "loss_mask": [0] * len(p["prompt_ids"]) + [1] * len(gen_ids),
            "stop_reason": reason,
        })

    del student
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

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
        meta_extra={"mode": "pass3c-rollout-fp8", "rollouts": len(rollout_rows)},
    )
    print(json.dumps({"event": "pass3c_rollout_fp8_done", "rollouts": len(rollout_rows), **stats}), flush=True)
    return 0


def trigger_fp8_export_script(export_script: Path, out_dir: Path, model_dir: Path, granularity: str) -> None:
    if not export_script.is_file():
        return
    qad_state_file = out_dir / "qad_state.pt"
    cmd = [
        sys.executable,
        str(export_script),
        "--src-dir",
        str(model_dir),
        "--out-dir",
        str(out_dir / "exported_fp8"),
        "--qad-state",
        str(qad_state_file if qad_state_file.is_file() else (out_dir / "fp8_state.pt")),
        "--scale-granularity",
        granularity,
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
    ap.add_argument(
        "--mode",
        required=True,
        choices=["init-ptq", "pass3a", "pass3b", "pass3c-rollout", "pass3c-train", "bscode-splash"],
    )
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--calib-path", type=Path, default=None, help="Required for --mode init-ptq unless --reuse-act-rms")
    ap.add_argument("--reuse-act-rms", type=Path, default=None, help="Skip calib forward passes by reusing saved act_rms from an init-ptq .pt")
    ap.add_argument("--ptq-dir", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--granularity", choices=["per-channel", "per-tensor"], default="per-channel")
    ap.add_argument(
        "--student-ngram-fp8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simulate student FP8 E4M3 ngram_embedding in-memory (default ON)",
    )
    ap.add_argument("--layers", default="", help="Layer spec for pass3b, e.g. '35-39', '30-34', 'all'")
    ap.add_argument("--lora-dir", default=None, help="LoRA adapter dir/repo for bscode-splash or teacher caching")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--probes-jsonl", type=Path, default=None)
    ap.add_argument("--rollout-shards-dir", type=Path, default=None)
    ap.add_argument("--min-probe-turn", type=int, default=40)
    ap.add_argument("--max-rollouts", type=int, default=64)
    ap.add_argument("--rollout-temp", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--scale-lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--vocab-chunk", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = physics-only compute_physical_context_limit")
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--train-dense", action="store_true", help="Also train dense linears during pass3b")
    ap.add_argument("--margin", type=float, default=0.95)
    ap.add_argument("--ptq-method", choices=["max", "mse"], default="max")
    ap.add_argument("--no-8bit-adam", action="store_true")
    ap.add_argument("--log-codes-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--export-script", type=Path, default=_COLAB_DIR / "export_fp8_qwen4.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    if args.mode == "init-ptq":
        if not args.calib_path and not args.reuse_act_rms:
            raise SystemExit("--mode init-ptq requires --calib-path or --reuse-act-rms")
        run_fp8_ptq_init(
            args.model_dir,
            args.calib_path,
            args.out_dir,
            reuse_act_rms=args.reuse_act_rms,
            granularity=args.granularity,
            max_seq_len=args.max_seq_len,
            max_samples=args.max_samples,
            student_ngram_fp8=args.student_ngram_fp8,
            device=args.device,
        )
        return 0

    if args.mode == "pass3c-rollout":
        return run_pass3c_rollout_fp8(args)

    if not args.shards_dir:
        raise SystemExit(f"--mode {args.mode} requires --shards-dir")

    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    student = load_qwen4_bf16_cpu(args.model_dir, student_ngram_fp8=args.student_ngram_fp8)
    _, _, num_layers = qnv4.discover_qwen4_targets(student)
    active_layers = qnv4.parse_layer_spec(args.layers, num_layers)
    if args.mode == "pass3b" and not active_layers:
        raise SystemExit("--mode pass3b requires non-empty --layers (e.g. --layers 35-39)")

    ptq_state = load_fp8_ptq_state(args.ptq_dir)
    lora_deltas = None
    if args.mode == "bscode-splash":
        lora_src = args.lora_dir or "balllvin/Qwen4-35B-A3B-OBLITERATED-bscode-adapted"
        lora_deltas = qnv4.load_bscode_lora_deltas(lora_src)

    setup_info = setup_fp8_qad_student(
        student,
        mode=args.mode,
        active_layers=active_layers,
        granularity=args.granularity,
        ptq_state=ptq_state,
        lora_deltas=lora_deltas,
        ptq_method=args.ptq_method,
        margin=args.margin,
        train_dense_in_pass3b=args.train_dense,
        student_ngram_fp8=args.student_ngram_fp8,
        device=dev,
    )
    if args.grad_ckpt:
        qnv4._enable_grad_ckpt(student)

    context_limit = ctl.resolve_context_limit(args.model_dir, dev, args.max_seq_len)
    samples = qnv4.load_cached_shards(args.shards_dir)
    if not samples:
        raise SystemExit(f"No cached samples found in {args.shards_dir}")
    samples = [s for s in samples if int(s["input_ids"].numel()) <= context_limit]

    run_fp8_qad_training_loop(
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
        trigger_fp8_export_script(args.export_script, args.out_dir, args.model_dir, args.granularity)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
