"""W4A16_NVFP4 in torch, on any device: decode, ModelOpt-style encode, and fixed-scale fake quantizer for QAD.

Byte layout: two E2M1 codes per byte (low nibble on the even column, bit 3 the sign),
one F8_E4M3 block scale per 16 columns, and one fp32 tensor scale ``weight_scale_2``.
"""

from __future__ import annotations

import torch

GROUP = 16
E4M3_MAX = 448.0
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
MSE_MULTIPLIERS = tuple(round(0.5 + 0.05 * i, 2) for i in range(21))  # 0.50 .. 1.50


def _lut(device) -> torch.Tensor:
    return torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """[out, in/2] uint8 -> [out, in] uint8 codes (low nibble first)."""
    p = packed.to(torch.uint8)
    out = torch.empty((p.shape[0], p.shape[1] * 2), dtype=torch.uint8, device=p.device)
    out[:, 0::2] = p & 0xF
    out[:, 1::2] = p >> 4
    return out


def pack(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.uint8)
    return (c[:, 1::2] << 4) | c[:, 0::2]


def signed_values(codes: torch.Tensor) -> torch.Tensor:
    lut = _lut(codes.device)
    sign = 1.0 - 2.0 * ((codes >> 3) & 1).float()
    return sign * lut[(codes & 7).long()]


def block_scales(scale_bytes: torch.Tensor) -> torch.Tensor:
    """F8_E4M3 block scales (stored as float8_e4m3fn or raw uint8) -> fp32."""
    if scale_bytes.dtype == torch.uint8:
        scale_bytes = scale_bytes.view(torch.float8_e4m3fn)
    return scale_bytes.float()


def decode(packed: torch.Tensor, scale_bytes: torch.Tensor, ws2: float | torch.Tensor) -> torch.Tensor:
    """fp32 weights ``e2m1(code) * e4m3(block) * ws2``."""
    vals = signed_values(unpack(packed))
    s = block_scales(scale_bytes).repeat_interleave(GROUP, dim=1)
    return vals * s * float(ws2)


def round_e2m1_index(mag: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 magnitude index of ``mag`` (already clamped to [0, 6]); ties to the even index."""
    mids = torch.tensor(_MID, dtype=mag.dtype, device=mag.device)
    idx = torch.bucketize(mag, mids)
    tie = (idx < len(_MID)) & (mag == mids[idx.clamp(max=len(_MID) - 1)]) & (idx % 2 == 1)
    return idx + tie.long()


def codes_for(w: torch.Tensor, scale_fp32: torch.Tensor, ws2: float | torch.Tensor) -> torch.Tensor:
    """uint8 codes of ``w`` [out, in] under given fp32 block scales [out, in/16] and tensor scale."""
    s = scale_fp32.repeat_interleave(GROUP, dim=1) * float(ws2)
    x = torch.where(s > 0, w.float() / s, torch.zeros_like(w, dtype=torch.float32))
    idx = round_e2m1_index(x.abs().clamp(max=6.0))
    sign = torch.signbit(x).to(torch.uint8)
    return idx.to(torch.uint8) | (sign << 3)


def project_into_cells(
    target: torch.Tensor,
    codes: torch.Tensor,
    scale_fp32: torch.Tensor,
    ws2: float | torch.Tensor,
    margin: float = 0.95,
) -> torch.Tensor:
    """Latent fp32 weights that round to exactly ``codes`` and lean toward ``target``."""
    s = scale_fp32.repeat_interleave(GROUP, dim=1) * float(ws2)
    lut = _lut(codes.device)
    mids = torch.tensor(_MID, dtype=torch.float32, device=codes.device)
    idx = (codes & 7).long()
    neg = ((codes >> 3) & 1).bool()
    v = lut[idx]
    lo = torch.where(idx > 0, mids[(idx - 1).clamp(min=0)], torch.zeros_like(v))
    hi = torch.where(idx < 7, mids[idx.clamp(max=len(_MID) - 1)], v)
    xt = torch.where(s > 0, target.float() / s, torch.zeros_like(s))
    mag = torch.where(neg, -xt, xt)
    mag = torch.minimum(torch.maximum(mag, v - margin * (v - lo)), v + margin * (hi - v))
    mag = torch.where(idx == 0, mag.clamp(min=0.0), mag)
    return torch.where(neg, -mag, mag) * s


def tensor_scale(w: torch.Tensor) -> float:
    amax = float(w.detach().abs().max())
    return amax / (6.0 * E4M3_MAX) if amax > 0 else 1.0


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float()


def encode(w: torch.Tensor, ws2: float | None = None, method: str = "max") -> tuple[torch.Tensor, torch.Tensor, float]:
    """``(packed uint8, scale float8_e4m3fn, ws2)`` of ``w`` [out, in]."""
    w = w.float()
    out, width = w.shape
    if width % GROUP:
        raise ValueError(f"width {width} is not a multiple of {GROUP}")
    ws2 = tensor_scale(w) if ws2 is None else float(ws2)
    g = w.reshape(out, width // GROUP, GROUP)
    peak = g.abs().amax(-1)
    base = peak / (6.0 * ws2)
    best = _e4m3(base)
    if method == "mse":
        err_best = None
        for m in MSE_MULTIPLIERS:
            cand = _e4m3(base * m)
            q = decode(pack(codes_for(w, cand, ws2)), cand.to(torch.float8_e4m3fn), ws2).reshape(g.shape)
            err = (q - g).pow(2).sum(-1)
            if err_best is None:
                best, err_best = cand, err
            else:
                take = err < err_best
                best, err_best = torch.where(take, cand, best), torch.where(take, err, err_best)
    elif method != "max":
        raise ValueError(f"unknown method {method!r}")
    best = torch.where(peak > 0, best, torch.ones_like(best))
    best = torch.where(best > 0, best, torch.full_like(best, 2.0 ** -9))
    codes = codes_for(w, best, ws2)
    return pack(codes), best.to(torch.float8_e4m3fn), ws2


def requant_error(w: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, ws2: float) -> dict[str, float]:
    q = decode(packed, scale, ws2)
    diff = q - w.float()
    return {
        "rel_rmse": float(diff.pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt().clamp(min=1e-30)),
        "max_abs": float(diff.abs().max()),
    }


class FixedScaleQuant(torch.autograd.Function):
    """QAD fake quantizer with frozen block scales and tensor scale."""

    @staticmethod
    def forward(ctx, master, scale_fp32, ws2):
        vals = signed_values(codes_for(master, scale_fp32, ws2))
        return vals * scale_fp32.repeat_interleave(GROUP, dim=1) * float(ws2)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None
