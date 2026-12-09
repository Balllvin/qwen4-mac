#!/usr/bin/env python3
"""Activation-weighted MSE NVFP4 PTQ initializer for Qwen4-35B-A3B (qwen4_exp).

Collects per-input-channel activation RMS across every quantized 2D Linear and
3D MoE expert projection using ``calib_act_256.jsonl.gz`` (chunked/packed up to
``compute_physical_context_limit`` with zero artificial context caps), then
computes optimal W4A16_NVFP4 codes and FP8 E4M3 block scales via vectorized
activation-weighted MSE search over 31 multipliers in [0.40, 1.60].

Fused projection groups share a single FP32 ``weight_scale_2``:
  - ``self_attn.{q_proj,k_proj,v_proj}``
  - ``mlp.shared_expert.{gate_proj,up_proj}``
  - per-expert ``mlp.experts.{e}.{gate_proj,up_proj}``
"""

from __future__ import annotations

import argparse
import gc
import gzip
import inspect
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nvfp4_codec as tc  # noqa: E402
from qwen4_physics import compute_physical_context_limit  # noqa: E402

GROUP = tc.GROUP
E4M3_MAX = tc.E4M3_MAX
E4M3_MIN_POS = 2.0 ** -9
AWQ_MSE_MULTIPLIERS: tuple[float, ...] = tuple(round(0.40 + 0.04 * i, 2) for i in range(31))

_QUANT_LINEAR_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
    "ple.key_proj",
    "ple.value_proj",
)
_EXPERT_LINEAR_RE = re.compile(r"(?:^|\.)mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$")


def is_quantized_linear_name(name: str) -> bool:
    """Return True if module ``name`` is a W4A16_NVFP4-quantized 2D Linear."""
    if not name or name.startswith("mtp.") or ".mtp." in name or "visual" in name:
        return False
    if any(name.endswith(f".{s}") or name == s for s in _QUANT_LINEAR_SUFFIXES):
        return True
    return bool(_EXPERT_LINEAR_RE.search(name))


def is_quantized_experts_name(name: str) -> bool:
    """Return True if module ``name`` is a fused 3D MoE experts container."""
    if not name or name.startswith("mtp.") or ".mtp." in name or "visual" in name:
        return False
    return name == "mlp.experts" or name.endswith(".mlp.experts")


def _fused_group_key(name: str) -> tuple[str, str] | None:
    """Return ``(group_id, member)`` for modules sharing ``weight_scale_2``."""
    for member in ("q_proj", "k_proj", "v_proj"):
        sfx = f".self_attn.{member}"
        if name.endswith(sfx):
            return name[: -len(f".{member}")], member
    for member in ("gate_proj", "up_proj"):
        sfx = f".mlp.shared_expert.{member}"
        if name.endswith(sfx):
            return name[: -len(f".{member}")], member
    m = _EXPERT_LINEAR_RE.search(name)
    if m and m.group(2) in ("gate_proj", "up_proj"):
        member = m.group(2)
        return name[: -len(f".{member}")], member
    return None


def encode_awq_mse(
    w: torch.Tensor,
    act_rms: torch.Tensor | None = None,
    ws2: float | None = None,
    multipliers: Sequence[float] = AWQ_MSE_MULTIPLIERS,
    row_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Vectorized activation-weighted MSE NVFP4 quantization.

    Searches ``multipliers`` per 16-column block to minimize
    ``((q - w)**2 * act_rms**2).sum(-1)`` while keeping exact parity with
    ``torch_codec.decode`` / ``torch_codec.codes_for``.
    """
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight, got shape {tuple(w.shape)}")
    out_dim, in_dim = w.shape
    if in_dim % GROUP:
        raise ValueError(f"in_dim {in_dim} is not a multiple of {GROUP}")
    if not multipliers:
        raise ValueError("multipliers must be non-empty")

    wf = w.detach().float()
    dev = wf.device
    ws2_val = tc.tensor_scale(wf) if ws2 is None else float(ws2)
    ws2_f32 = float(torch.tensor(ws2_val, dtype=torch.float32).item())
    if ws2_f32 <= 0.0:
        ws2_f32 = 1.0

    nb = in_dim // GROUP
    g = wf.reshape(out_dim, nb, GROUP)
    peak = g.abs().amax(-1)  # [out, nb]
    base = peak / (6.0 * ws2_f32)

    if act_rms is not None:
        if act_rms.numel() != in_dim:
            raise ValueError(f"act_rms length {act_rms.numel()} != in_dim {in_dim}")
        act_sq = act_rms.detach().to(device=dev, dtype=torch.float32).reshape(1, nb, GROUP).pow(2)
        has_act = act_sq.sum(dim=-1, keepdim=True) > 0
        eff_act_sq = torch.where(has_act, act_sq, torch.ones_like(act_sq))
    else:
        eff_act_sq = torch.ones((1, nb, GROUP), dtype=torch.float32, device=dev)

    mult = torch.tensor(list(multipliers), dtype=torch.float32, device=dev)  # [M]
    lut = tc._lut(dev)
    best_scales = torch.empty((out_dim, nb), dtype=torch.float32, device=dev)
    chunk = max(1, int(row_chunk))

    for r0 in range(0, out_dim, chunk):
        r1 = min(out_dim, r0 + chunk)
        g_c = g[r0:r1]        # [C, nb, 16]
        peak_c = peak[r0:r1]  # [C, nb]
        base_c = base[r0:r1]  # [C, nb]

        cand = (base_c.unsqueeze(0) * mult[:, None, None]).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float()
        cand = torch.where(peak_c.unsqueeze(0) > 0, cand.clamp(min=E4M3_MIN_POS), torch.ones_like(cand))

        s = cand.unsqueeze(-1) * ws2_f32  # [M, C, nb, 1]
        x = torch.where(s > 0, g_c.unsqueeze(0) / s, torch.zeros_like(g_c.unsqueeze(0)))
        idx = tc.round_e2m1_index(x.abs().clamp(max=6.0))
        vals = lut[idx]
        q = torch.where(x < 0, -vals, vals) * s
        err = ((q - g_c.unsqueeze(0)).pow(2) * eff_act_sq.unsqueeze(0)).sum(dim=-1)  # [M, C, nb]
        best_m = err.argmin(dim=0)
        best_scales[r0:r1] = cand.gather(0, best_m.unsqueeze(0)).squeeze(0)

    best_scales = torch.where(peak > 0, best_scales.clamp(min=E4M3_MIN_POS), torch.ones_like(best_scales))
    codes = tc.codes_for(wf, best_scales, ws2_f32)
    return tc.pack(codes), best_scales.to(torch.float8_e4m3fn), ws2_f32


def encode_moe_experts_awq_mse(
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_up_act_rms: torch.Tensor | None = None,
    down_act_rms: torch.Tensor | None = None,
    multipliers: Sequence[float] = AWQ_MSE_MULTIPLIERS,
    row_chunk: int = 512,
) -> dict[str, torch.Tensor]:
    """Quantize 3D MoE ``gate_up_proj`` [E, 2I, H] and ``down_proj`` [E, H, I] per expert.

    Slices ``gate_proj = gate_up_proj[e, :I]`` and ``up_proj = gate_up_proj[e, I:]``
    and ties ``ws2_e = max(tensor_scale(gate_e), tensor_scale(up_e))``.
    """
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        raise ValueError(f"expected 3D expert tensors, got {tuple(gate_up_proj.shape)} and {tuple(down_proj.shape)}")
    num_experts, two_i, hidden_dim = gate_up_proj.shape
    if two_i % 2:
        raise ValueError(f"gate_up_proj dim 1 ({two_i}) must be even")
    inter_dim = two_i // 2
    if down_proj.shape != (num_experts, hidden_dim, inter_dim):
        raise ValueError(
            f"down_proj shape {tuple(down_proj.shape)} != {(num_experts, hidden_dim, inter_dim)}"
        )

    dev = gate_up_proj.device
    g_packed = torch.empty((num_experts, inter_dim, hidden_dim // 2), dtype=torch.uint8, device=dev)
    g_scale = torch.empty((num_experts, inter_dim, hidden_dim // GROUP), dtype=torch.float8_e4m3fn, device=dev)
    u_packed = torch.empty_like(g_packed)
    u_scale = torch.empty_like(g_scale)
    gu_ws2 = torch.empty((num_experts,), dtype=torch.float32, device=dev)

    d_packed = torch.empty((num_experts, hidden_dim, inter_dim // 2), dtype=torch.uint8, device=dev)
    d_scale = torch.empty((num_experts, hidden_dim, inter_dim // GROUP), dtype=torch.float8_e4m3fn, device=dev)
    d_ws2 = torch.empty((num_experts,), dtype=torch.float32, device=dev)

    for e in range(num_experts):
        gw = gate_up_proj[e, :inter_dim, :]
        uw = gate_up_proj[e, inter_dim:, :]
        ws2_e = max(tc.tensor_scale(gw), tc.tensor_scale(uw))
        gu_rms = gate_up_act_rms[e] if gate_up_act_rms is not None else None
        gp, gs, ws2_tied = encode_awq_mse(gw, act_rms=gu_rms, ws2=ws2_e, multipliers=multipliers, row_chunk=row_chunk)
        up, us, _ = encode_awq_mse(uw, act_rms=gu_rms, ws2=ws2_tied, multipliers=multipliers, row_chunk=row_chunk)
        g_packed[e], g_scale[e] = gp, gs
        u_packed[e], u_scale[e] = up, us
        gu_ws2[e] = ws2_tied

        dw = down_proj[e]
        d_rms = down_act_rms[e] if down_act_rms is not None else None
        dp, ds, ws2_d = encode_awq_mse(dw, act_rms=d_rms, ws2=None, multipliers=multipliers, row_chunk=row_chunk)
        d_packed[e], d_scale[e], d_ws2[e] = dp, ds, ws2_d

    return {
        "gate_weight": g_packed,
        "gate_weight_scale": g_scale,
        "gate_weight_scale_2": gu_ws2,
        "up_weight": u_packed,
        "up_weight_scale": u_scale,
        "up_weight_scale_2": gu_ws2.clone(),
        "down_weight": d_packed,
        "down_weight_scale": d_scale,
        "down_weight_scale_2": d_ws2,
    }


class ActivationCollector:
    """Forward pre-hooks accumulating per-input-channel ``sum(x^2)`` and token counts."""

    def __init__(self, model: nn.Module) -> None:
        self.linear_stats: dict[str, tuple[torch.Tensor, int]] = {}
        self.expert_stats: dict[str, dict[str, Any]] = {}
        self._handles: list[Any] = []
        self._register(model)

    def _register(self, model: nn.Module) -> None:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and is_quantized_linear_name(name):
                self._handles.append(mod.register_forward_pre_hook(self._make_linear_hook(name)))
            elif is_quantized_experts_name(name) and hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
                self._handles.append(mod.register_forward_pre_hook(self._make_experts_hook(name), with_kwargs=True))

    def _make_linear_hook(self, name: str):
        def _hook(mod: nn.Linear, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0].detach()
            if x.numel() == 0:
                return
            x2d = x.reshape(-1, x.shape[-1]).float()
            sq = (x2d * x2d).sum(dim=0)
            n = int(x2d.shape[0])
            if name not in self.linear_stats:
                self.linear_stats[name] = (sq, n)
            else:
                prev_sq, prev_n = self.linear_stats[name]
                self.linear_stats[name] = (prev_sq + sq.to(prev_sq.device), prev_n + n)

        return _hook

    def _make_experts_hook(self, name: str):
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            top_k_index = args[1] if len(args) > 1 else kwargs.get("top_k_index")
            if not isinstance(hidden_states, torch.Tensor) or not isinstance(top_k_index, torch.Tensor):
                return
            if hidden_states.numel() == 0:
                return

            num_experts, two_i, hidden_dim = mod.gate_up_proj.shape
            inter_dim = two_i // 2
            dev = hidden_states.device
            if name not in self.expert_stats:
                self.expert_stats[name] = {
                    "gu_sq": torch.zeros((num_experts, hidden_dim), dtype=torch.float32, device=dev),
                    "gu_n": torch.zeros((num_experts,), dtype=torch.int64, device=dev),
                    "down_sq": torch.zeros((num_experts, inter_dim), dtype=torch.float32, device=dev),
                    "down_n": torch.zeros((num_experts,), dtype=torch.int64, device=dev),
                }
            st = self.expert_stats[name]

            with torch.no_grad():
                unique_experts = torch.unique(top_k_index)
                for e_t in unique_experts.tolist():
                    e = int(e_t)
                    if e < 0 or e >= num_experts:
                        continue
                    _, token_idx = torch.where(top_k_index == e)
                    if token_idx.numel() == 0:
                        continue
                    cur = hidden_states[token_idx]
                    st["gu_sq"][e] += cur.float().pow(2).sum(dim=0)
                    st["gu_n"][e] += int(cur.shape[0])

                    gate, up = F.linear(cur, mod.gate_up_proj[e]).chunk(2, dim=-1)
                    d_in = mod.act_fn(gate) * up
                    st["down_sq"][e] += d_in.float().pow(2).sum(dim=0)
                    st["down_n"][e] += int(d_in.shape[0])

        return _hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def rms_dict(self) -> dict[str, torch.Tensor]:
        """Return ``{module_or_expert_key: act_rms_fp32_cpu}``."""
        out: dict[str, torch.Tensor] = {}
        for name, (sq, n) in self.linear_stats.items():
            rms = torch.sqrt(sq / max(1, n)) if n > 0 else torch.zeros_like(sq)
            out[name] = rms.cpu().float()
        for name, st in self.expert_stats.items():
            gu_n = st["gu_n"].clamp(min=1).unsqueeze(-1).float()
            gu_rms = torch.where(st["gu_n"].unsqueeze(-1) > 0, torch.sqrt(st["gu_sq"] / gu_n), torch.zeros_like(st["gu_sq"]))
            d_n = st["down_n"].clamp(min=1).unsqueeze(-1).float()
            d_rms = torch.where(st["down_n"].unsqueeze(-1) > 0, torch.sqrt(st["down_sq"] / d_n), torch.zeros_like(st["down_sq"]))
            out[f"{name}.gate_up"] = gu_rms.cpu().float()
            out[f"{name}.down"] = d_rms.cpu().float()
        return out


def _attach_cpu_embedding_bridge(table: nn.Embedding) -> None:
    if getattr(table, "_q4_cpu_bridge_attached", False):
        return

    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if args and isinstance(args[0], torch.Tensor) and args[0].device.type != "cpu":
            mod._q4_last_in_dev = args[0].device
            return (args[0].to("cpu"), *args[1:])
        mod._q4_last_in_dev = None
        return args

    def _post(mod: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        dev = getattr(mod, "_q4_last_in_dev", None)
        if dev is not None and isinstance(output, torch.Tensor) and output.device != dev:
            return output.to(dev)
        return output

    table.register_forward_pre_hook(_pre)
    table.register_forward_hook(_post)
    table._q4_cpu_bridge_attached = True


def compute_eager_forward_context_limit(
    model_dir: Path | str,
    free_vram_bytes: int,
    *,
    min_ctx: int = 2048,
    safety_frac: float = 0.55,
) -> int:
    """Compute eager-PyTorch forward context limit from `config.json` physics + free VRAM.

    Unlike KV-cache inference (`compute_physical_context_limit`), eager PyTorch
    BF16 forwards materialize full-sequence hidden/MoE/GDN activations (~320-400 KB/tok).
    """
    kv_limit = compute_physical_context_limit(model_dir, free_vram_bytes, batch_size=1)
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    tc_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    max_pos = int(tc_cfg.get("max_position_embeddings") or 1048576)
    h = int(tc_cfg.get("hidden_size") or 2048)
    hc = int(tc_cfg.get("hc_count") or 4)
    k_tok = int(tc_cfg.get("num_experts_per_tok") or 8)
    lin_v = int(tc_cfg.get("linear_num_value_heads") or 32) * int(tc_cfg.get("linear_value_head_dim") or 128)
    bytes_per_tok_eager = (h * hc * 2 + h * k_tok * 2 + lin_v * 4) * 8
    raw = max(min_ctx, int(free_vram_bytes * safety_frac) // max(1, bytes_per_tok_eager))
    aligned = max(min_ctx, (raw // 1024) * 1024)
    return min(max_pos, kv_limit, aligned)


def place_qwen4_for_calibration(model: nn.Module, compute_device: str) -> None:
    """Keep 38 GiB ``ngram_embedding`` and ``visual`` on CPU; place active text compute on ``compute_device``."""
    if compute_device == "cpu":
        return
    cpu_param_ids: set[int] = set()
    cpu_buf_ids: set[int] = set()
    ngram_bytes = 0
    visual_bytes = 0
    for name, mod in model.named_modules():
        table = getattr(mod, "ngram_embedding", None)
        if isinstance(table, nn.Embedding):
            if table.weight.device.type != "cpu":
                table.to("cpu")
            _attach_cpu_embedding_bridge(table)
            cpu_param_ids.update(id(p) for p in table.parameters())
            cpu_buf_ids.update(id(b) for b in table.buffers())
        if "ngram_embedding" in name or name == "visual" or name.endswith(".visual") or ".visual." in name:
            mod.to("cpu")
            cpu_param_ids.update(id(p) for p in mod.parameters())
            cpu_buf_ids.update(id(b) for b in mod.buffers())

    gpu_bytes = 0
    for pname, p in model.named_parameters():
        if "ngram_embedding" in pname or "ple_embedding.ngram" in pname:
            ngram_bytes += p.numel() * p.element_size()
            if p.device.type != "cpu":
                p.data = p.data.to("cpu")
        elif ".visual." in pname or pname.startswith("visual."):
            visual_bytes += p.numel() * p.element_size()
            if p.device.type != "cpu":
                p.data = p.data.to("cpu")
        elif id(p) not in cpu_param_ids:
            p.data = p.data.to(compute_device)
            gpu_bytes += p.numel() * p.element_size()
        else:
            ngram_bytes += p.numel() * p.element_size()
    for bname, b in model.named_buffers():
        if id(b) not in cpu_buf_ids and "ngram_embedding" not in bname and ".visual." not in bname:
            b.data = b.data.to(compute_device)
    if str(compute_device).startswith("cuda"):
        gc.collect()
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_b = torch.cuda.memory_allocated(0)
        print(
            f"[place] gpu_weights={gpu_bytes/2**30:.2f}GiB alloc={alloc_b/2**30:.2f}GiB "
            f"free={free_b/2**30:.2f}/{total_b/2**30:.2f}GiB "
            f"cpu_ngram={ngram_bytes/2**30:.2f}GiB cpu_visual={visual_bytes/2**30:.2f}GiB",
            flush=True,
        )


def load_tokenizer(model_dir: Path):
    from transformers import AutoTokenizer

    compat = model_dir / "tokenizer-compat"
    tok_dir = compat if (compat / "tokenizer.json").is_file() and (compat / "tokenizer_config.json").is_file() else model_dir
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    if not getattr(tok, "chat_template", None) and (model_dir / "chat_template.jinja").is_file():
        tok.chat_template = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    return tok


def tokenize_calib_rows(
    calib_path: Path,
    tok: Any,
    *,
    max_samples: int = 0,
) -> list[list[int]]:
    """Load and tokenize ``calib_act_256.jsonl.gz`` rows without truncation."""
    opener = gzip.open if calib_path.name.endswith(".gz") else Path.open
    seqs: list[list[int]] = []
    with opener(calib_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "input_ids" in row and isinstance(row["input_ids"], list):
                ids = [int(t) for t in row["input_ids"]]
            elif "messages" in row:
                msgs = row["messages"]
                norm_msgs = []
                for m in msgs:
                    m2 = dict(m)
                    if isinstance(m2.get("tool_calls"), list):
                        ntcs = []
                        for tc_item in m2["tool_calls"]:
                            if isinstance(tc_item, dict):
                                tc2 = dict(tc_item)
                                fn = tc2.get("function")
                                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                                    fn2 = dict(fn)
                                    try:
                                        parsed = json.loads(fn2["arguments"])
                                        fn2["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                                    except Exception:
                                        fn2["arguments"] = {"_raw": fn2["arguments"]}
                                    tc2["function"] = fn2
                                ntcs.append(tc2)
                            else:
                                ntcs.append(tc_item)
                        m2["tool_calls"] = ntcs
                    norm_msgs.append(m2)
                eff = str(row.get("reasoning_effort") or (row.get("meta") or {}).get("reasoning_effort") or "high").lower()
                if eff not in ("high", "low", "xhigh"):
                    eff = "high"
                enc = tok.apply_chat_template(
                    norm_msgs,
                    tools=row.get("tools") or None,
                    tokenize=True,
                    add_generation_prompt=False,
                    enable_thinking=True,
                    reasoning_effort=eff,
                )
                raw_ids = enc["input_ids"] if hasattr(enc, "keys") else enc
                if raw_ids and isinstance(raw_ids[0], list):
                    raw_ids = raw_ids[0]
                ids = [int(t) for t in raw_ids]
            elif "text" in row:
                ids = [int(t) for t in tok.encode(row["text"], add_special_tokens=True)]
            else:
                continue
            if ids:
                seqs.append(ids)
            if max_samples > 0 and len(seqs) >= max_samples:
                break
    return seqs


def pack_and_chunk_sequences(sequences: Sequence[Sequence[int]], chunk_limit: int) -> list[list[int]]:
    """Pack short sequences and slice long sequences into chunks of at most ``chunk_limit`` tokens."""
    if chunk_limit <= 0:
        raise ValueError(f"chunk_limit must be > 0, got {chunk_limit}")
    chunks: list[list[int]] = []
    cur: list[int] = []
    for seq in sequences:
        n = len(seq)
        if n == 0:
            continue
        if n >= chunk_limit:
            if cur:
                chunks.append(cur)
                cur = []
            for start in range(0, n, chunk_limit):
                chunks.append(list(seq[start : start + chunk_limit]))
            continue
        if len(cur) + n > chunk_limit:
            chunks.append(cur)
            cur = []
        cur.extend(seq)
    if cur:
        chunks.append(cur)
    return chunks


def quantize_model_awq_mse(
    model: nn.Module,
    act_rms_map: Mapping[str, torch.Tensor],
    *,
    quant_device: str = "cpu",
    multipliers: Sequence[float] = AWQ_MSE_MULTIPLIERS,
) -> dict[str, Any]:
    """Quantize all target 2D Linears and 3D MoE experts in ``model`` using ``act_rms_map``."""
    modules = dict(model.named_modules())
    linear_names = sorted(n for n, m in modules.items() if isinstance(m, nn.Linear) and is_quantized_linear_name(n))

    # Precompute tied ws2 for fused groups (q/k/v, shared_expert gate/up, per-expert gate/up)
    grouped: dict[str, list[str]] = {}
    for name in linear_names:
        ginfo = _fused_group_key(name)
        if ginfo is not None:
            grouped.setdefault(ginfo[0], []).append(name)

    tied_ws2: dict[str, float] = {}
    for members in grouped.values():
        shared = max(tc.tensor_scale(modules[m].weight) for m in members)
        for m in members:
            tied_ws2[m] = shared

    quantized: dict[str, dict[str, Any]] = {}
    for name in linear_names:
        w = modules[name].weight.detach().to(quant_device)
        rms = act_rms_map.get(name)
        if rms is not None:
            rms = rms.to(quant_device)
        packed, scale, ws2 = encode_awq_mse(w, act_rms=rms, ws2=tied_ws2.get(name), multipliers=multipliers)
        quantized[name] = {
            "kind": "linear",
            "weight": packed.cpu(),
            "weight_scale": scale.cpu(),
            "weight_scale_2": torch.tensor([ws2], dtype=torch.float32),
        }

    experts_3d: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod in modules.items():
        if is_quantized_experts_name(name) and hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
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
                for k, v in encode_moe_experts_awq_mse(gu, dn, gu_rms, dn_rms, multipliers=multipliers).items()
            }

    return {
        "quantized_linears": quantized,
        "quantized_experts_3d": experts_3d,
        "act_rms": {k: v.cpu().float() for k, v in act_rms_map.items()},
        "multipliers": list(multipliers),
    }


def save_qad_state(state: Mapping[str, Any], out_path: Path) -> Path:
    """Save QAD state to a single ``.pt`` file or a layer-sharded directory."""
    out_path = Path(out_path)
    if out_path.suffix == ".pt":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state), out_path)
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
    torch.save(state["act_rms"], out_path / "act_rms.pt")
    manifest = {
        "format": "qwen4_nvfp4_qad_state_v1",
        "multipliers": state["multipliers"],
        "num_linears": len(state["quantized_linears"]),
        "num_experts_3d": len(state["quantized_experts_3d"]),
        "layer_files": layer_files,
        "non_layer_file": "non_layer.pt",
        "act_rms_file": "act_rms.pt",
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_qad_state(path: Path) -> dict[str, Any]:
    """Load QAD state saved by ``save_qad_state`` (either ``.pt`` file or directory)."""
    path = Path(path)
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=False)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    linears: dict[str, Any] = {}
    experts_3d: dict[str, Any] = {}
    non_layer = torch.load(path / manifest["non_layer_file"], map_location="cpu", weights_only=False)
    linears.update(non_layer.get("quantized_linears", {}))
    experts_3d.update(non_layer.get("quantized_experts_3d", {}))
    for rel in manifest["layer_files"].values():
        ldata = torch.load(path / rel, map_location="cpu", weights_only=False)
        linears.update(ldata.get("quantized_linears", {}))
        experts_3d.update(ldata.get("quantized_experts_3d", {}))
    act_rms = torch.load(path / manifest["act_rms_file"], map_location="cpu", weights_only=False)
    return {
        "quantized_linears": linears,
        "quantized_experts_3d": experts_3d,
        "act_rms": act_rms,
        "multipliers": manifest.get("multipliers", list(AWQ_MSE_MULTIPLIERS)),
    }


def run_awq_mse_init(
    model_dir: Path,
    calib_path: Path | None,
    out_path: Path,
    *,
    reuse_act_rms: Path | None = None,
    max_seq_len: int = 0,
    max_samples: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """End-to-end calibration RMS collection (or saved ``act_rms`` reuse) + AWQ-MSE NVFP4 init."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    t0 = time.perf_counter()
    if device == "auto":
        compute_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        compute_dev = device

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    model.eval()

    ctx_limit = 0
    total_tokens = 0
    num_chunks = 0
    if reuse_act_rms is not None:
        raw_act = load_qad_state(Path(reuse_act_rms))
        act_rms_map = {k: v.float() for k, v in (raw_act.get("act_rms") or {}).items()}
        print(f"[awq-init] Reusing {len(act_rms_map)} saved act_rms tensors from {reuse_act_rms}", flush=True)
    else:
        if calib_path is None:
            raise ValueError("calib_path is required when reuse_act_rms is None")
        place_qwen4_for_calibration(model, compute_dev)

        if max_seq_len > 0:
            ctx_limit = int(max_seq_len)
        elif compute_dev.startswith("cuda"):
            free_b, _ = torch.cuda.mem_get_info(0)
            ctx_limit = compute_eager_forward_context_limit(model_dir, free_b)
        else:
            ctx_limit = compute_eager_forward_context_limit(model_dir, 32 * (1024**3))

        tok = load_tokenizer(model_dir)
        seqs = tokenize_calib_rows(calib_path, tok, max_samples=max_samples)
        # Process sequences individually (never mega-concatenate) clipped at eager_ctx physics limit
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

        collector = ActivationCollector(model)
        observed_oom_len: int | None = None

        with torch.inference_mode():
            for idx, ch in enumerate(chunks, start=1):
                cur_max = min(len(ch), (observed_oom_len - 512) if observed_oom_len and observed_oom_len > 1024 else len(ch))
                pending: list[Sequence[int]] = [ch[s : s + cur_max] for s in range(0, len(ch), max(1024, cur_max))]
                while pending:
                    seg = pending.pop(0)
                    if not seg:
                        continue
                    ids = torch.tensor([list(seg)], dtype=torch.long, device=compute_dev)
                    try:
                        model(input_ids=ids, **fwd_kwargs)
                        total_tokens += len(seg)
                        del ids
                    except torch.OutOfMemoryError as exc:
                        exc.__traceback__ = None
                        del exc
                        del ids
                        gc.collect()
                        if compute_dev.startswith("cuda"):
                            torch.cuda.empty_cache()
                        n_seg = len(seg)
                        if observed_oom_len is None or n_seg < observed_oom_len:
                            observed_oom_len = n_seg
                        if n_seg <= 1024:
                            raise
                        mid = n_seg // 2
                        print(f"[awq-calib] GPU OOM at len={n_seg}, halving to {mid} (oom_floor={observed_oom_len})", flush=True)
                        pending = [seg[:mid], seg[mid:]] + pending
                if idx % 16 == 0 or idx == len(chunks):
                    print(
                        f"[awq-calib] chunk {idx}/{len(chunks)} tokens={total_tokens} eager_ctx={ctx_limit}",
                        flush=True,
                    )
        act_rms_map = collector.rms_dict()
        collector.remove()

    state = quantize_model_awq_mse(model, act_rms_map, quant_device=compute_dev)
    state["meta"] = {
        "model_dir": str(model_dir),
        "calib_path": str(calib_path if calib_path is not None else reuse_act_rms),
        "reused_act_rms": reuse_act_rms is not None,
        "ctx_limit": ctx_limit,
        "total_tokens": total_tokens,
        "num_chunks": num_chunks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    saved = save_qad_state(state, out_path)
    print(
        f"[awq-init] Saved {len(state['quantized_linears'])} linears + "
        f"{len(state['quantized_experts_3d'])} 3D expert blocks to {saved} in {state['meta']['elapsed_s']}s",
        flush=True,
    )
    return state


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--calib-path", type=Path, default=None)
    ap.add_argument("--reuse-act-rms", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = physics-only compute_physical_context_limit")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all rows")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.calib_path is None and args.reuse_act_rms is None:
        raise SystemExit("--calib-path or --reuse-act-rms is required")

    run_awq_mse_init(
        args.model_dir,
        args.calib_path,
        args.out,
        reuse_act_rms=args.reuse_act_rms,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
