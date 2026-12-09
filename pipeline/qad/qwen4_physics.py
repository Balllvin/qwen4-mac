#!/usr/bin/env python3
"""Physics-only context calculator & repetition-loop detector for Qwen4-35B-A3B.

Never hardcodes artificial context or generation limits. Computes physical context
from `config.json` (`layer_types`, `head_dim`, `num_key_value_heads`, Gated DeltaNet
state bytes, `max_position_embeddings`) and available GPU VRAM.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
import re
from typing import Any, Sequence


def compute_physical_context_limit(
    model_dir: Path | str,
    free_vram_bytes: int,
    *,
    batch_size: int = 8,
    dtype_bytes: int = 2,
    reserve_frac: float = 0.80,
    min_ctx: int = 4096,
) -> int:
    """Compute max sequence length physically sustainable by free GPU VRAM."""
    cfg_path = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    max_pos = int(tc.get("max_position_embeddings") or 1048576)
    layer_types = list(tc.get("layer_types") or [])
    n_attn = sum(1 for t in layer_types if t in ("indexed_attention", "full_attention", "attention"))
    if n_attn == 0:
        n_attn = max(1, int(tc.get("num_hidden_layers") or 40) // 4)
    n_kv_heads = int(tc.get("num_key_value_heads") or 2)
    head_dim = int(tc.get("head_dim") or 256)
    indexer_dim = int(tc.get("indexer_head_dim") or 128)
    indexer_kv = int(tc.get("indexer_kv_heads") or 1)

    # K + V cache per token across all indexed_attention layers + indexer keys
    kv_bytes_per_tok = n_attn * (2 * n_kv_heads * head_dim + indexer_kv * indexer_dim) * dtype_bytes
    # Fixed per-sequence Gated DeltaNet recurrent states (30 layers, fp32)
    n_lin = sum(1 for t in layer_types if t == "linear_attention")
    v_heads = int(tc.get("linear_num_value_heads") or 32)
    v_dim = int(tc.get("linear_value_head_dim") or 128)
    k_dim = int(tc.get("linear_key_head_dim") or 128)
    gdn_state_bytes = n_lin * (v_heads * v_dim * k_dim * 4)

    usable = max(0, int(free_vram_bytes * reserve_frac) - max(1, batch_size) * gdn_state_bytes)
    denom = max(1, batch_size) * max(1, kv_bytes_per_tok)
    phys = usable // denom
    # Round down to 1024-token block boundary, clamped only by model max_position_embeddings
    aligned = max(min_ctx, (phys // 1024) * 1024)
    return min(max_pos, aligned)


def compute_physics_max_tokens(prompt_tokens: int, *, context_limit: int, safety_margin: int = 64) -> int:
    """Remaining generation headroom dictated purely by physical context limit."""
    return max(256, int(context_limit) - int(prompt_tokens) - int(safety_margin))


_DIVIDER_RE = re.compile(r"^[\s\-_=*~`|+#.]{8,}$")
_NUMERIC_CSV_RE = re.compile(r"^[\d\s,.;:+\-/%]+$")
_STRUCTURED_PREFIXES = ("| ", "assert ", "{name:", "def ", "class ", "import ", "from ")


def _detect_token_loop(token_ids: Sequence[int]) -> tuple[bool, str]:
    n = len(token_ids)
    if n < 32:
        return False, ""
    tail = token_ids[-512:]
    m = len(tail)
    # Single token repeated >= 32x
    last = tail[-1]
    run = 0
    for t in reversed(tail):
        if t == last:
            run += 1
        else:
            break
    if run >= 32:
        return True, f"tok_repeat:1x{run}"
    # Multi-token period 2..64 repeated >= 6x (or >= 4x for period >= 16)
    for p in range(2, min(65, m // 4 + 1)):
        need = 4 if p >= 16 else 6
        if m < p * need:
            continue
        unit = tail[m - p :]
        if len(set(unit)) < 2:
            continue
        reps = 1
        pos = m - 2 * p
        while pos >= 0 and tail[pos : pos + p] == unit:
            reps += 1
            pos -= p
        if reps >= need:
            return True, f"tok_cycle:{p}x{reps}"
    return False, ""


def _scan_text_window(seg: str) -> tuple[bool, str]:
    n = len(seg)
    if n < 128:
        return False, ""
    for p in range(32, min(800, n // 4) + 1):
        need = 4 if p >= 120 else 5
        if n < p * need:
            break
        unit = seg[n - p :]
        compact = re.sub(r"\s+", "", unit)
        if len(compact) < 16 or len(set(compact)) < 6:
            continue
        if _DIVIDER_RE.match(unit) or _NUMERIC_CSV_RE.match(unit):
            continue
        reps = 1
        pos = n - 2 * p
        while pos >= 0 and seg[pos : pos + p] == unit:
            reps += 1
            pos -= p
        if reps >= need:
            return True, f"exact_cycle:{p}x{reps}"
    # Near-repeat check across last 3 blocks
    for p in range(80, min(500, n // 3) + 1, 16):
        b0 = seg[n - 3 * p : n - 2 * p]
        b1 = seg[n - 2 * p : n - p]
        b2 = seg[n - p :]
        if _DIVIDER_RE.match(b0) or _NUMERIC_CSV_RE.match(b0):
            continue
        if len(set(re.sub(r"\s+", "", b0))) < 6:
            continue
        if difflib.SequenceMatcher(None, b0, b1).ratio() > 0.92 and difflib.SequenceMatcher(None, b1, b2).ratio() > 0.92:
            if not (any(ln.lstrip().startswith(_STRUCTURED_PREFIXES) for ln in b0.splitlines()) and b0 != b1 and b1 != b2):
                return True, f"near_cycle:{p}x3"
    return False, ""


def detect_repetition_loop(text: str, token_ids: Sequence[int] | None = None) -> tuple[bool, str]:
    """Detect genuine consecutive repetition loops in text and/or token_ids."""
    if token_ids is not None and len(token_ids) >= 32:
        hit, why = _detect_token_loop(token_ids)
        if hit:
            return True, why
    raw = text or ""
    if len(raw) < 128:
        return False, ""
    regions: list[tuple[str, str]] = []
    if "</think>" in raw:
        t_part, a_part = raw.split("</think>", 1)
        if t_part:
            regions.append(("think", t_part[-4000:]))
        if a_part:
            regions.append(("post_think", a_part[-4000:]))
    regions.append(("tail", raw[-4000:]))
    for tag, seg in regions:
        hit, why = _scan_text_window(seg)
        if hit:
            return True, f"{tag}:{why}"
    return False, ""
