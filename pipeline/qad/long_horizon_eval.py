#!/usr/bin/env python3
"""Tier-1 Long-Horizon (100-200+ Turn) Agreement & Drift Eval Suite for Qwen4-QAD.

Evaluates a student model against a BF16 Teacher (live PyTorch, cached top-K
logprobs/greedy probes, or live OpenAI-compatible HTTP server) on
`long_horizon_eval_100_200t.jsonl[.gz]`.

Reports aggregate and stratified metrics across:
  - Turn buckets: `1-20`, `21-50`, `51-100`, `101-200+`
  - Context buckets: `<16k`, `16k-64k`, `64k+`
  - Per-layer diagnostics (0..N-1): `moe_router_top8_jaccard`,
    `deltanet_hidden_cosine`, and `layer_hidden_cosine`
  - Deep-turn greedy exact prefix match (256 tokens from turn probes 100/150/200)

Enforces physics-only context limits (`compute_physical_context_limit`,
`max_seq_len=0`), Natural Thinking ON (`enable_thinking=True`), and repetition
loop stopping only via `detect_repetition_loop`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import urllib.request

import torch
import torch.nn.functional as F

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen4_physics import (  # noqa: E402
    compute_physical_context_limit,
    compute_physics_max_tokens,
    detect_repetition_loop,
)

TURN_BUCKETS: tuple[str, ...] = ("1-20", "21-50", "51-100", "101-200+")
CONTEXT_BUCKETS: tuple[str, ...] = ("<16k", "16k-64k", "64k+")
DEEP_PROBE_TURNS: tuple[int, ...] = (100, 150, 200)
GREEDY_PROBE_TOKENS = 256
OVERALL_TOP1_TARGET = 0.990
DEEP_TURN_TOP1_TARGET = 0.985


def turn_bucket_of(turn: int) -> str:
    if turn <= 20:
        return "1-20"
    if turn <= 50:
        return "21-50"
    if turn <= 100:
        return "51-100"
    return "101-200+"


def context_bucket_of(context_tokens: int) -> str:
    if context_tokens < 16384:
        return "<16k"
    if context_tokens < 65536:
        return "16k-64k"
    return "64k+"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def simulate_ngram_fp8_(model: torch.nn.Module, *, chunk_rows: int = 1_000_000) -> dict[str, int]:
    """Simulate Splash 1.7.7 F8_E4M3 quantization of CPU `ngram_embedding` in-place on the student.

    Casts each `ngram_embedding.weight.data` chunk via
    `w.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.bfloat16)` in-place so
    Tier-1 Eval matches Splash 1.7.7's quantized PLE behavior while Teacher keeps BF16.
    """
    tables = 0
    elements = 0
    seen_ids: set[int] = set()
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not (isinstance(mod, torch.nn.Embedding) and (name == "ngram_embedding" or name.endswith(".ngram_embedding"))):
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


def resolve_physical_context_limit(
    *,
    max_seq_len: int = 0,
    model_dir: Path | str | None = None,
    model_cfg: Any = None,
    server_url: str | None = None,
    batch_size: int = 1,
    free_vram_bytes: int | None = None,
) -> int:
    """Resolve context limit strictly from GPU physics or model config; never artificial caps."""
    if max_seq_len > 0:
        return int(max_seq_len)

    if server_url:
        try:
            with urllib.request.urlopen(server_url.rstrip("/") + "/models", timeout=10) as resp:
                mdata = json.loads(resp.read().decode("utf-8"))
            for item in mdata.get("data") or []:
                if item.get("max_model_len"):
                    return int(item["max_model_len"])
        except Exception:
            pass

    if model_dir is not None and Path(model_dir, "config.json").exists():
        vram = free_vram_bytes
        if vram is None and torch.cuda.is_available():
            vram, _ = torch.cuda.mem_get_info(0)
        if vram is not None and vram > 0:
            return compute_physical_context_limit(model_dir, vram, batch_size=max(1, batch_size))
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        return int(tc.get("max_position_embeddings") or 262144)

    if model_cfg is not None:
        tc = getattr(model_cfg, "text_config", model_cfg)
        return int(getattr(tc, "max_position_embeddings", None) or 262144)

    raise ValueError("Cannot resolve physical context limit: provide model_dir, model_cfg, server_url, or max_seq_len > 0")


def compute_distribution_metrics(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact full-vocabulary agreement and divergence metrics over `[N, V]` logits."""
    t_logits = teacher_logits.detach().float()
    s_logits = student_logits.detach().float()
    if t_logits.ndim == 3:
        t_logits = t_logits.reshape(-1, t_logits.shape[-1])
        s_logits = s_logits.reshape(-1, s_logits.shape[-1])
    if t_logits.shape != s_logits.shape:
        raise ValueError(f"Logit shape mismatch: teacher={tuple(t_logits.shape)} student={tuple(s_logits.shape)}")
    n, vocab = t_logits.shape
    if n == 0:
        return {
            "count": 0,
            "top1_matches": 0,
            "top5_matches": 0,
            "top1_agreement": 0.0,
            "top5_agreement": 0.0,
            "forward_kl": 0.0,
            "reverse_kl": 0.0,
            "mean_abs_prob_diff": 0.0,
        }

    log_p = F.log_softmax(t_logits, dim=-1)
    log_q = F.log_softmax(s_logits, dim=-1)
    p = log_p.exp().clamp_min(eps)
    q = log_q.exp().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    log_p = p.log()
    log_q = q.log()

    t_top1 = t_logits.argmax(dim=-1)
    s_top1 = s_logits.argmax(dim=-1)
    k5 = min(5, vocab)
    s_top5 = s_logits.topk(k5, dim=-1).indices

    top1_hits = (t_top1 == s_top1).to(torch.float64)
    top5_hits = (s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).to(torch.float64)
    fwd_kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    rev_kl = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
    abs_diff = (p - q).abs().sum(dim=-1)

    return {
        "count": int(n),
        "top1_matches": int(top1_hits.sum().item()),
        "top5_matches": int(top5_hits.sum().item()),
        "top1_agreement": float(top1_hits.mean().item()),
        "top5_agreement": float(top5_hits.mean().item()),
        "forward_kl": float(fwd_kl.mean().item()),
        "reverse_kl": float(rev_kl.mean().item()),
        "mean_abs_prob_diff": float(abs_diff.mean().item()),
        "_sum_fwd_kl": float(fwd_kl.sum().item()),
        "_sum_rev_kl": float(rev_kl.sum().item()),
        "_sum_abs_prob_diff": float(abs_diff.sum().item()),
    }


def compute_topk_distribution_metrics(
    teacher_top_ids: torch.Tensor,
    teacher_top_logprobs: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare cached Teacher top-K `(ids, logprobs)` `[N, K]` against dense Student `[N, V]` logits.

    Preserves residual probability mass `(1 - sum_k p_k)` in a tail bucket so KL
    and L1 probability differences remain well-defined over the full simplex.
    """
    t_ids = teacher_top_ids.detach().long()
    t_lps = teacher_top_logprobs.detach().float()
    s_logits = student_logits.detach().float()
    if t_ids.ndim == 1:
        t_ids = t_ids.unsqueeze(0)
        t_lps = t_lps.unsqueeze(0)
    if s_logits.ndim == 1:
        s_logits = s_logits.unsqueeze(0)

    n, k = t_ids.shape
    vocab = s_logits.shape[-1]
    if n == 0 or k == 0:
        return compute_distribution_metrics(torch.empty((0, vocab)), torch.empty((0, vocab)))

    log_q_full = F.log_softmax(s_logits, dim=-1)
    q_full = log_q_full.exp()

    t_top1 = t_ids[torch.arange(n, device=t_ids.device), t_lps.argmax(dim=-1)]
    s_top1 = s_logits.argmax(dim=-1)
    s_top5 = s_logits.topk(min(5, vocab), dim=-1).indices

    top1_hits = (t_top1 == s_top1).to(torch.float64)
    top5_hits = (s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).to(torch.float64)

    p_k = t_lps.exp().clamp_min(eps)
    p_sum = p_k.sum(dim=-1, keepdim=True)
    # Normalize only if cached top-K exceeded 1.0 due to fp16 rounding
    p_k = torch.where(p_sum > 1.0, p_k / p_sum.clamp_min(eps), p_k)
    p_tail = (1.0 - p_k.sum(dim=-1, keepdim=True)).clamp_min(0.0)

    q_k = q_full.gather(dim=-1, index=t_ids).clamp_min(eps)
    q_tail = (1.0 - q_k.sum(dim=-1, keepdim=True)).clamp_min(0.0)

    p_vec = torch.cat([p_k, p_tail], dim=-1)
    q_vec = torch.cat([q_k, q_tail], dim=-1)
    p_vec = p_vec.clamp_min(eps)
    q_vec = q_vec.clamp_min(eps)
    p_vec = p_vec / p_vec.sum(dim=-1, keepdim=True)
    q_vec = q_vec / q_vec.sum(dim=-1, keepdim=True)

    log_p = p_vec.log()
    log_q = q_vec.log()
    fwd_kl = (p_vec * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    rev_kl = (q_vec * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
    abs_diff = (p_vec - q_vec).abs().sum(dim=-1)

    return {
        "count": int(n),
        "top1_matches": int(top1_hits.sum().item()),
        "top5_matches": int(top5_hits.sum().item()),
        "top1_agreement": float(top1_hits.mean().item()),
        "top5_agreement": float(top5_hits.mean().item()),
        "forward_kl": float(fwd_kl.mean().item()),
        "reverse_kl": float(rev_kl.mean().item()),
        "mean_abs_prob_diff": float(abs_diff.mean().item()),
        "_sum_fwd_kl": float(fwd_kl.sum().item()),
        "_sum_rev_kl": float(rev_kl.sum().item()),
        "_sum_abs_prob_diff": float(abs_diff.sum().item()),
    }


def compute_sparse_topk_metrics(
    teacher_top_maps: Sequence[Mapping[int | str, float]],
    student_top_maps: Sequence[Mapping[int | str, float]],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare sparse HTTP `top_logprobs` token->logprob maps over their union support + tail mass."""
    n = len(teacher_top_maps)
    if n != len(student_top_maps):
        raise ValueError(f"Sparse top-K length mismatch: {n} vs {len(student_top_maps)}")
    if n == 0:
        return {
            "count": 0,
            "top1_matches": 0,
            "top5_matches": 0,
            "top1_agreement": 0.0,
            "top5_agreement": 0.0,
            "forward_kl": 0.0,
            "reverse_kl": 0.0,
            "mean_abs_prob_diff": 0.0,
            "_sum_fwd_kl": 0.0,
            "_sum_rev_kl": 0.0,
            "_sum_abs_prob_diff": 0.0,
        }

    t1 = t5 = 0
    sum_fkl = sum_rkl = sum_l1 = 0.0
    for tm_raw, sm_raw in zip(teacher_top_maps, student_top_maps):
        tm = {str(k): float(v) for k, v in tm_raw.items()}
        sm = {str(k): float(v) for k, v in sm_raw.items()}
        if not tm or not sm:
            continue
        t_sorted = sorted(tm.items(), key=lambda kv: kv[1], reverse=True)
        s_sorted = sorted(sm.items(), key=lambda kv: kv[1], reverse=True)
        t_best = t_sorted[0][0]
        s_best = s_sorted[0][0]
        s_top5 = {k for k, _ in s_sorted[:5]}
        if t_best == s_best:
            t1 += 1
        if t_best in s_top5:
            t5 += 1

        keys = sorted(set(tm) | set(sm))
        # Assign small fallback logprob to keys missing from one side's top-K before tail balancing
        p_vals = [math.exp(tm[k]) if k in tm else eps for k in keys]
        q_vals = [math.exp(sm[k]) if k in sm else eps for k in keys]
        p_sum = sum(p_vals)
        q_sum = sum(q_vals)
        if p_sum > 1.0:
            p_vals = [v / p_sum for v in p_vals]
            p_tail = eps
        else:
            p_tail = max(eps, 1.0 - p_sum)
        if q_sum > 1.0:
            q_vals = [v / q_sum for v in q_vals]
            q_tail = eps
        else:
            q_tail = max(eps, 1.0 - q_sum)

        p_vec = p_vals + [p_tail]
        q_vec = q_vals + [q_tail]
        ps = sum(p_vec)
        qs = sum(q_vec)
        p_vec = [max(eps, v / ps) for v in p_vec]
        q_vec = [max(eps, v / qs) for v in q_vec]

        sum_fkl += sum(p * math.log(p / q) for p, q in zip(p_vec, q_vec))
        sum_rkl += sum(q * math.log(q / p) for p, q in zip(p_vec, q_vec))
        sum_l1 += sum(abs(p - q) for p, q in zip(p_vec, q_vec))

    return {
        "count": n,
        "top1_matches": t1,
        "top5_matches": t5,
        "top1_agreement": t1 / n,
        "top5_agreement": t5 / n,
        "forward_kl": sum_fkl / n,
        "reverse_kl": sum_rkl / n,
        "mean_abs_prob_diff": sum_l1 / n,
        "_sum_fwd_kl": sum_fkl,
        "_sum_rev_kl": sum_rkl,
        "_sum_abs_prob_diff": sum_l1,
    }


def compute_topk_jaccard(
    teacher_router: torch.Tensor,
    student_router: torch.Tensor,
    *,
    k: int = 8,
) -> float:
    """Compute mean per-token Jaccard similarity of top-K selected experts."""
    t_idx = _extract_router_topk_indices(teacher_router, k=k)
    s_idx = _extract_router_topk_indices(student_router, k=k)
    if t_idx.shape != s_idx.shape:
        raise ValueError(f"Router index shape mismatch: {tuple(t_idx.shape)} vs {tuple(s_idx.shape)}")
    if t_idx.shape[0] == 0:
        return 1.0
    # Vectorized set intersection via broadcast equality: [N, K, 1] == [N, 1, K]
    inter = (t_idx.unsqueeze(-1) == s_idx.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
    k_eff = float(t_idx.shape[-1])
    union = (2.0 * k_eff - inter).clamp_min(1.0)
    return float((inter / union).mean().item())


def _extract_router_topk_indices(router_out: torch.Tensor, *, k: int = 8) -> torch.Tensor:
    t = router_out.detach()
    if t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        t = t.reshape(-1, t.shape[-1])
        return t[:, : min(k, t.shape[-1])].long()
    t = t.reshape(-1, t.shape[-1]).float()
    return t.topk(min(k, t.shape[-1]), dim=-1).indices.long()


def compute_hidden_cosine(teacher_hidden: torch.Tensor, student_hidden: torch.Tensor) -> float:
    """Compute mean per-token cosine similarity between two hidden state tensors."""
    t = teacher_hidden.detach().float().reshape(-1, teacher_hidden.shape[-1])
    s = student_hidden.detach().float().reshape(-1, student_hidden.shape[-1])
    if t.shape != s.shape:
        raise ValueError(f"Hidden shape mismatch: {tuple(t.shape)} vs {tuple(s.shape)}")
    if t.shape[0] == 0:
        return 1.0
    t_norm = t.norm(dim=-1)
    s_norm = s.norm(dim=-1)
    both_zero = (t_norm == 0) & (s_norm == 0)
    cos = F.cosine_similarity(t, s, dim=-1, eps=1e-12)
    cos = torch.where(both_zero, torch.ones_like(cos), cos)
    return float(cos.mean().item())


def compute_greedy_prefix_match(
    teacher_tokens: Sequence[int],
    student_tokens: Sequence[int],
    *,
    max_tokens: int = GREEDY_PROBE_TOKENS,
) -> dict[str, Any]:
    """Compare 256-token greedy generation prefixes between Teacher and Student."""
    t_seq = [int(x) for x in teacher_tokens[:max_tokens]]
    s_seq = [int(x) for x in student_tokens[:max_tokens]]
    denom = min(len(t_seq), max_tokens) if t_seq else 0
    lcp = 0
    for a, b in zip(t_seq, s_seq):
        if a != b:
            break
        lcp += 1
    exact_rate = (lcp / denom) if denom > 0 else 1.0
    full_match = bool(denom > 0 and lcp == denom and len(s_seq) >= denom)
    return {
        "target_tokens": denom,
        "exact_prefix_len": lcp,
        "exact_match_rate": float(exact_rate),
        "full_match": full_match,
    }


class LayerDiagnosticsCollector:
    """Forward hooks capturing per-layer MoE router top-8 indices and DeltaNet/layer hidden states."""

    def __init__(self, model: torch.nn.Module, *, router_k: int = 8) -> None:
        self.model = model
        self.router_k = router_k
        self._handles: list[Any] = []
        self.layer_types: dict[int, str] = {}
        self.router_indices: dict[int, torch.Tensor] = {}
        self.deltanet_hidden: dict[int, torch.Tensor] = {}
        self.layer_hidden: dict[int, torch.Tensor] = {}

    def __enter__(self) -> "LayerDiagnosticsCollector":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def clear(self) -> None:
        self.router_indices.clear()
        self.deltanet_hidden.clear()
        self.layer_hidden.clear()

    def attach(self) -> None:
        self.detach()
        layer_re = re.compile(r"(?:^|\.)layers\.(\d+)$")
        gate_re = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.(?:gate|router)$")
        delta_re = re.compile(r"(?:^|\.)layers\.(\d+)\.linear_attn$")

        for name, mod in self.model.named_modules():
            m_layer = layer_re.search(name)
            if m_layer:
                idx = int(m_layer.group(1))
                ltype = getattr(mod, "layer_type", None) or (
                    "linear_attention" if hasattr(mod, "linear_attn") else "full_attention"
                )
                self.layer_types[idx] = str(ltype)
                self._handles.append(mod.register_forward_hook(self._make_layer_hook(idx)))
                continue

            m_gate = gate_re.search(name)
            if m_gate:
                idx = int(m_gate.group(1))
                self._handles.append(mod.register_forward_hook(self._make_router_hook(idx)))
                continue

            m_delta = delta_re.search(name)
            if m_delta:
                idx = int(m_delta.group(1))
                self._handles.append(mod.register_forward_hook(self._make_delta_hook(idx)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_layer_hook(self, idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                self.layer_hidden[idx] = t.detach()
        return _hook

    def _make_delta_hook(self, idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                self.deltanet_hidden[idx] = t.detach()
        return _hook

    def _make_router_hook(self, idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            if isinstance(out, tuple):
                # Qwen4MoeTextTopKRouter returns (router_logits, router_scores, router_indices)
                cand = out[2] if len(out) >= 3 and isinstance(out[2], torch.Tensor) else out[0]
            else:
                cand = out
            if isinstance(cand, torch.Tensor):
                self.router_indices[idx] = _extract_router_topk_indices(cand, k=self.router_k)
        return _hook


@dataclass
class _BucketAccumulator:
    tokens: int = 0
    top1_hits: int = 0
    top5_hits: int = 0
    sum_fwd_kl: float = 0.0
    sum_rev_kl: float = 0.0
    sum_abs_prob_diff: float = 0.0
    probes: int = 0

    def add(self, stats: Mapping[str, Any]) -> None:
        c = int(stats.get("count", 0))
        if c <= 0:
            return
        self.probes += 1
        self.tokens += c
        self.top1_hits += int(stats.get("top1_matches", 0))
        self.top5_hits += int(stats.get("top5_matches", 0))
        self.sum_fwd_kl += float(stats.get("_sum_fwd_kl", float(stats.get("forward_kl", 0.0)) * c))
        self.sum_rev_kl += float(stats.get("_sum_rev_kl", float(stats.get("reverse_kl", 0.0)) * c))
        self.sum_abs_prob_diff += float(
            stats.get("_sum_abs_prob_diff", float(stats.get("mean_abs_prob_diff", 0.0)) * c)
        )

    def summarize(self) -> dict[str, Any]:
        if self.tokens == 0:
            return {
                "probes": 0,
                "tokens": 0,
                "top1_agreement": None,
                "top5_agreement": None,
                "forward_kl": None,
                "reverse_kl": None,
                "mean_abs_prob_diff": None,
            }
        denom = float(self.tokens)
        return {
            "probes": self.probes,
            "tokens": self.tokens,
            "top1_agreement": round(self.top1_hits / denom, 6),
            "top5_agreement": round(self.top5_hits / denom, 6),
            "forward_kl": round(self.sum_fwd_kl / denom, 8),
            "reverse_kl": round(self.sum_rev_kl / denom, 8),
            "mean_abs_prob_diff": round(self.sum_abs_prob_diff / denom, 8),
        }


@dataclass
class _LayerAccumulator:
    layer_types: dict[int, str] = field(default_factory=dict)
    router_jaccards: dict[int, list[float]] = field(default_factory=dict)
    deltanet_cosines: dict[int, list[float]] = field(default_factory=dict)
    layer_cosines: dict[int, list[float]] = field(default_factory=dict)

    def add_pair(
        self,
        teacher_diag: LayerDiagnosticsCollector,
        student_diag: LayerDiagnosticsCollector,
        *,
        eval_positions: Sequence[int] | None = None,
        router_k: int = 8,
    ) -> None:
        all_layers = sorted(
            set(teacher_diag.layer_types)
            | set(student_diag.layer_types)
            | set(teacher_diag.router_indices)
            | set(teacher_diag.layer_hidden)
        )
        pos_idx = torch.tensor(list(eval_positions), dtype=torch.long) if eval_positions else None

        for idx in all_layers:
            ltype = teacher_diag.layer_types.get(idx) or student_diag.layer_types.get(idx) or "unknown"
            self.layer_types[idx] = ltype

            if idx in teacher_diag.router_indices and idx in student_diag.router_indices:
                tr = teacher_diag.router_indices[idx]
                sr = student_diag.router_indices[idx]
                if pos_idx is not None and tr.shape[0] > int(pos_idx.max()):
                    tr = tr[pos_idx.to(tr.device)]
                    sr = sr[pos_idx.to(sr.device)]
                self.router_jaccards.setdefault(idx, []).append(compute_topk_jaccard(tr, sr, k=router_k))

            if idx in teacher_diag.deltanet_hidden and idx in student_diag.deltanet_hidden:
                td = teacher_diag.deltanet_hidden[idx].reshape(-1, teacher_diag.deltanet_hidden[idx].shape[-1])
                sd = student_diag.deltanet_hidden[idx].reshape(-1, student_diag.deltanet_hidden[idx].shape[-1])
                if pos_idx is not None and td.shape[0] > int(pos_idx.max()):
                    td = td[pos_idx.to(td.device)]
                    sd = sd[pos_idx.to(sd.device)]
                self.deltanet_cosines.setdefault(idx, []).append(compute_hidden_cosine(td, sd))

            if idx in teacher_diag.layer_hidden and idx in student_diag.layer_hidden:
                tl = teacher_diag.layer_hidden[idx].reshape(-1, teacher_diag.layer_hidden[idx].shape[-1])
                sl = student_diag.layer_hidden[idx].reshape(-1, student_diag.layer_hidden[idx].shape[-1])
                if pos_idx is not None and tl.shape[0] > int(pos_idx.max()):
                    tl = tl[pos_idx.to(tl.device)]
                    sl = sl[pos_idx.to(sl.device)]
                self.layer_cosines.setdefault(idx, []).append(compute_hidden_cosine(tl, sl))

    def summarize(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        per_layer: dict[str, dict[str, Any]] = {}
        all_layers = sorted(
            set(self.layer_types)
            | set(self.router_jaccards)
            | set(self.deltanet_cosines)
            | set(self.layer_cosines)
        )
        for idx in all_layers:
            rj = self.router_jaccards.get(idx, [])
            dc = self.deltanet_cosines.get(idx, [])
            lc = self.layer_cosines.get(idx, [])
            per_layer[str(idx)] = {
                "layer": idx,
                "layer_type": self.layer_types.get(idx, "unknown"),
                "moe_router_top8_jaccard": round(sum(rj) / len(rj), 6) if rj else None,
                "deltanet_hidden_cosine": round(sum(dc) / len(dc), 6) if dc else None,
                "layer_hidden_cosine": round(sum(lc) / len(lc), 6) if lc else None,
            }

        worst_router = sorted(
            ((v["layer"], v["moe_router_top8_jaccard"]) for v in per_layer.values() if v["moe_router_top8_jaccard"] is not None),
            key=lambda x: x[1],
        )[:5]
        worst_deltanet = sorted(
            ((v["layer"], v["deltanet_hidden_cosine"]) for v in per_layer.values() if v["deltanet_hidden_cosine"] is not None),
            key=lambda x: x[1],
        )[:5]
        worst_layer = sorted(
            ((v["layer"], v["layer_hidden_cosine"]) for v in per_layer.values() if v["layer_hidden_cosine"] is not None),
            key=lambda x: x[1],
        )[:5]
        diagnosis = {
            "lowest_router_top8_jaccard_layers": [{"layer": l, "value": v} for l, v in worst_router],
            "lowest_deltanet_hidden_cosine_layers": [{"layer": l, "value": v} for l, v in worst_deltanet],
            "lowest_layer_hidden_cosine_layers": [{"layer": l, "value": v} for l, v in worst_layer],
        }
        return per_layer, diagnosis


def _normalize_probe_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any | None = None,
    *,
    reasoning_effort: str = "high",
) -> list[dict[str, Any]]:
    """Normalize flat probes or multi-turn episodes into uniform probe dictionaries."""
    probes: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        ep_id = str(row.get("episode_id") or row.get("id") or row.get("task_id") or f"ep_{row_idx}")
        if isinstance(row.get("turns"), list) and "turn" not in row:
            for t in row["turns"]:
                item = dict(t)
                item.setdefault("episode_id", ep_id)
                probes.append(_normalize_single_probe(item, tokenizer, reasoning_effort=reasoning_effort))
        elif (
            isinstance(row.get("probe_turn_indices"), list)
            and isinstance(row.get("probe_message_indices"), Mapping)
            and isinstance(row.get("messages"), list)
            and "turn" not in row
        ):
            msgs = row["messages"]
            pmi = row["probe_message_indices"]
            for t_idx in row["probe_turn_indices"]:
                msg_idx = pmi.get(str(t_idx))
                if msg_idx is None:
                    msg_idx = pmi.get(t_idx)
                if msg_idx is None:
                    continue
                end_msg = min(len(msgs), int(msg_idx) + 1)
                if end_msg <= 0:
                    continue
                item: dict[str, Any] = {
                    "episode_id": ep_id,
                    "turn": int(t_idx),
                    "messages": list(msgs[:end_msg]),
                    "is_deep_probe": int(t_idx) in DEEP_PROBE_TURNS,
                }
                if row.get("tools") is not None:
                    item["tools"] = row["tools"]
                if row.get("source") is not None:
                    item["source"] = row["source"]
                if row.get("tail_eval_tokens") is not None:
                    item["tail_eval_tokens"] = row["tail_eval_tokens"]
                probes.append(_normalize_single_probe(item, tokenizer, reasoning_effort=reasoning_effort))
        else:
            item = dict(row)
            item.setdefault("episode_id", ep_id)
            probes.append(_normalize_single_probe(item, tokenizer, reasoning_effort=reasoning_effort))
    return probes


def _normalize_single_probe(
    item: dict[str, Any],
    tokenizer: Any | None,
    *,
    reasoning_effort: str,
) -> dict[str, Any]:
    turn = int(item.get("turn") or item.get("turn_idx") or 1)
    input_ids = item.get("input_ids")
    messages = item.get("messages")
    if input_ids is None and messages is not None and tokenizer is not None:
        tok_out = tokenizer.apply_chat_template(
            messages,
            tools=item.get("tools"),
            tokenize=True,
            add_generation_prompt=bool(item.get("add_generation_prompt", False)),
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
        )
        input_ids = list(tok_out["input_ids"]) if hasattr(tok_out, "get") else [int(x) for x in tok_out]
    context_tokens = int(item.get("context_tokens") or (len(input_ids) if input_ids is not None else 0))
    eval_positions = item.get("eval_positions")
    if eval_positions is None and input_ids is not None and len(input_ids) >= 2:
        tail_n = int(item.get("tail_eval_tokens") or min(16, len(input_ids) - 1))
        eval_positions = list(range(max(0, len(input_ids) - 1 - tail_n), len(input_ids) - 1))
    item["turn"] = turn
    item["context_tokens"] = context_tokens
    if input_ids is not None:
        item["input_ids"] = [int(x) for x in input_ids]
    if eval_positions is not None:
        item["eval_positions"] = [int(p) for p in eval_positions]
    return item


def _text_execution_device(model: torch.nn.Module) -> torch.device:
    """Resolve active text execution device (ignoring CPU-resident `visual` / `ngram_embedding`)."""
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            emb = get_emb()
            if emb is not None and hasattr(emb, "weight") and isinstance(emb.weight, torch.Tensor):
                return emb.weight.device
        except Exception:
            pass
    for _, p in model.named_parameters():
        if p.device.type != "cpu":
            return p.device
    return next(model.parameters()).device


def _resolve_inner_and_head(model: torch.nn.Module) -> tuple[torch.nn.Module | None, torch.nn.Module | None]:
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = getattr(unwrapped, "lm_head", None)
    if lm_head is None:
        return None, None
    if hasattr(unwrapped, "model"):
        inner = unwrapped.model.language_model if hasattr(unwrapped.model, "language_model") else unwrapped.model
        return inner, lm_head
    if hasattr(unwrapped, "backbone"):
        return unwrapped.backbone, lm_head
    return None, None


def _logits_at_positions(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    positions: Sequence[int],
) -> torch.Tensor:
    """Compute float32 logits only at `positions` without materializing `[T, V]`."""
    pos_list = list(positions)
    inner, lm_head = _resolve_inner_and_head(model)
    if inner is not None and lm_head is not None:
        out = inner(input_ids=input_ids, use_cache=False)
        if hasattr(out, "last_hidden_state"):
            sel_h = out.last_hidden_state[0, pos_list]
            del out
            res = lm_head(sel_h).float()
            del sel_h
            return res
    logits = model(input_ids=input_ids, use_cache=False).logits[0]
    res = logits[pos_list].float()
    del logits
    return res


def _generate_greedy_tokens_pytorch(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    context_limit: int,
    max_probe_tokens: int = GREEDY_PROBE_TOKENS,
    tokenizer: Any | None = None,
    eos_token_id: int | None = None,
) -> list[int]:
    """Greedy generation bounded strictly by `context_limit` and `detect_repetition_loop`."""
    device = _text_execution_device(model)
    cur = input_ids.to(device)
    if cur.ndim == 1:
        cur = cur.unsqueeze(0)
    if cur.shape[1] >= context_limit:
        cur = cur[:, -(context_limit - 1) :]

    headroom = compute_physics_max_tokens(int(cur.shape[1]), context_limit=context_limit)
    steps = min(int(max_probe_tokens), headroom)
    generated: list[int] = []
    eos_id = eos_token_id if eos_token_id is not None else getattr(getattr(model, "config", None), "eos_token_id", None)
    inner, lm_head = _resolve_inner_and_head(model)
    runner = inner if (inner is not None and lm_head is not None) else model
    pkv = None
    use_kv_cache = True
    cache_kwarg: str | None = None

    with torch.no_grad():
        for step in range(steps):
            out = None
            if step == 0:
                try:
                    out = runner(input_ids=cur, use_cache=True)
                    pkv = getattr(out, "past_key_values", None)
                    if pkv is None:
                        pkv = getattr(out, "cache", None)
                    if pkv is None:
                        use_kv_cache = False
                except TypeError:
                    use_kv_cache = False
                    out = runner(input_ids=cur, use_cache=False)
            elif use_kv_cache:
                nxt_t = cur[:, -1:]
                for kw in ((cache_kwarg,) if cache_kwarg else ("past_key_values", "cache")):
                    try:
                        out = runner(input_ids=nxt_t, use_cache=True, **{kw: pkv})
                        cache_kwarg = kw
                        break
                    except TypeError:
                        continue
                if out is not None:
                    new_pkv = getattr(out, "past_key_values", None)
                    if new_pkv is None:
                        new_pkv = getattr(out, "cache", None)
                    if new_pkv is not None:
                        pkv = new_pkv
                else:
                    use_kv_cache = False
                    out = runner(input_ids=cur, use_cache=False)
            else:
                out = runner(input_ids=cur, use_cache=False)

            if runner is inner and lm_head is not None and hasattr(out, "last_hidden_state"):
                next_logits = lm_head(out.last_hidden_state[0, -1:])[0]
            else:
                next_logits = out.logits[0, -1]
            del out
            next_tok = int(next_logits.argmax(dim=-1).item())
            generated.append(next_tok)
            if eos_id is not None and next_tok == int(eos_id):
                break
            if (step + 1) >= 32 and (step + 1) % 16 == 0:
                txt = tokenizer.decode(generated, skip_special_tokens=False) if tokenizer is not None else ""
                hit, _ = detect_repetition_loop(txt, token_ids=generated)
                if hit:
                    break
            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=cur.dtype, device=device)], dim=1)
    return generated


def cache_teacher_outputs(
    teacher_model: torch.nn.Module,
    probes: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    topk: int = 20,
    max_seq_len: int = 0,
    model_dir: Path | str | None = None,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Run BF16 Teacher once to cache exact top-K `(token_ids, logprobs)` and 256-token greedy probes."""
    phys_ctx = resolve_physical_context_limit(
        max_seq_len=max_seq_len,
        model_dir=model_dir,
        model_cfg=getattr(teacher_model, "config", None),
    )
    teacher_model.eval()
    device = _text_execution_device(teacher_model)
    cached_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for raw in probes:
            row = dict(raw)
            ids_list = list(row["input_ids"])
            raw_len = len(ids_list)
            row["context_tokens"] = max(int(row.get("context_tokens") or 0), raw_len)
            drop = 0
            if raw_len > phys_ctx:
                drop = raw_len - phys_ctx
                ids_list = ids_list[-phys_ctx:]
            row["input_ids"] = ids_list
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
            positions = [
                int(p) - drop
                for p in (row.get("eval_positions") or [raw_len - 1])
                if 0 <= (int(p) - drop) < len(ids_list)
            ]
            if not positions:
                positions = [len(ids_list) - 1]
            row["eval_positions"] = positions
            sel_logits = _logits_at_positions(teacher_model, ids_t, positions)
            log_probs = F.log_softmax(sel_logits, dim=-1)
            k_eff = min(topk, log_probs.shape[-1])
            vals, idxs = log_probs.topk(k_eff, dim=-1)
            row["teacher_topk"] = [
                {
                    "pos": int(p),
                    "token_ids": [int(x) for x in idxs[i].tolist()],
                    "logprobs": [float(v) for v in vals[i].tolist()],
                }
                for i, p in enumerate(positions)
            ]
            turn = int(row.get("turn") or 1)
            if row.get("is_deep_probe") or turn in DEEP_PROBE_TURNS:
                row["teacher_greedy_tokens"] = _generate_greedy_tokens_pytorch(
                    teacher_model,
                    ids_t,
                    context_limit=phys_ctx,
                    max_probe_tokens=GREEDY_PROBE_TOKENS,
                    tokenizer=tokenizer,
                )
            cached_rows.append(row)

    write_jsonl(out_path, cached_rows)
    return cached_rows


def quantize_dequantize_nvfp4_kv(x: torch.Tensor) -> torch.Tensor:
    """Mirror Splash `kv_nvfp4.h` E2M1 + per-16 E4M3FN KV cache quantization."""
    if x.shape[-1] % 16 != 0 or x.numel() == 0:
        return x
    orig_dtype = x.dtype
    xf = x.float().reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).float()
    ax = xf.abs()
    mag = torch.zeros_like(ax)
    mag = torch.where(ax > 0.25 * scale, torch.full_like(mag, 0.5), mag)
    mag = torch.where(ax >= 0.75 * scale, torch.full_like(mag, 1.0), mag)
    mag = torch.where(ax > 1.25 * scale, torch.full_like(mag, 1.5), mag)
    mag = torch.where(ax >= 1.75 * scale, torch.full_like(mag, 2.0), mag)
    mag = torch.where(ax > 2.50 * scale, torch.full_like(mag, 3.0), mag)
    mag = torch.where(ax >= 3.50 * scale, torch.full_like(mag, 4.0), mag)
    mag = torch.where(ax > 5.00 * scale, torch.full_like(mag, 6.0), mag)
    return torch.copysign(mag * scale, xf).reshape_as(x).to(orig_dtype)


def attach_qsa_nvfp4_kv_hooks(model: torch.nn.Module) -> list[Any]:
    """Attach forward hooks on QSA `k_proj`/`v_proj` layers to simulate NVFP4 KV cache."""
    handles: list[Any] = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".self_attn." in name and (
            name.endswith(".k_proj") or name.endswith(".v_proj")
        ):
            handles.append(
                mod.register_forward_hook(
                    lambda _m, _in, out: quantize_dequantize_nvfp4_kv(out)
                    if isinstance(out, torch.Tensor)
                    else out
                )
            )
    return handles


def _build_report(
    *,
    mode: str,
    overall_acc: _BucketAccumulator,
    turn_accs: dict[str, _BucketAccumulator],
    ctx_accs: dict[str, _BucketAccumulator],
    greedy_results: list[dict[str, Any]],
    layer_acc: _LayerAccumulator | None,
    phys_ctx: int,
    kv_format: str = "bf16",
) -> dict[str, Any]:
    overall = overall_acc.summarize()
    by_turn = {b: turn_accs[b].summarize() for b in TURN_BUCKETS}
    by_ctx = {b: ctx_accs[b].summarize() for b in CONTEXT_BUCKETS}

    if greedy_results:
        greedy_summary = {
            "probes": len(greedy_results),
            "mean_exact_match_rate": round(
                sum(g["exact_match_rate"] for g in greedy_results) / len(greedy_results), 6
            ),
            "mean_exact_prefix_len": round(
                sum(g["exact_prefix_len"] for g in greedy_results) / len(greedy_results), 2
            ),
            "full_256_match_rate": round(
                sum(1 for g in greedy_results if g["full_match"]) / len(greedy_results), 6
            ),
            "by_turn": greedy_results,
        }
    else:
        greedy_summary = {
            "probes": 0,
            "mean_exact_match_rate": None,
            "mean_exact_prefix_len": None,
            "full_256_match_rate": None,
            "by_turn": [],
        }

    per_layer, diagnosis = layer_acc.summarize() if layer_acc is not None else ({}, {})

    overall_top1 = overall.get("top1_agreement") if int(overall.get("tokens") or 0) > 0 else None
    deep_bucket = by_turn["101-200+"]
    deep_top1 = deep_bucket.get("top1_agreement") if int(deep_bucket.get("tokens") or 0) > 0 else None
    gate_overall = (overall_top1 >= OVERALL_TOP1_TARGET) if overall_top1 is not None else False
    gate_deep = (deep_top1 >= DEEP_TURN_TOP1_TARGET) if deep_top1 is not None else False

    return {
        "mode": mode,
        "kv_format": kv_format,
        "physical_ctx_limit": phys_ctx,
        "overall": overall,
        "by_turn_bucket": by_turn,
        "by_context_bucket": by_ctx,
        "greedy_exact_prefix_match": greedy_summary,
        "per_layer": per_layer,
        "drift_diagnosis": diagnosis,
        "gates": {
            "top1_overall_target": OVERALL_TOP1_TARGET,
            "top1_101_200_target": DEEP_TURN_TOP1_TARGET,
            "top1_overall_ge_99_0": gate_overall,
            "top1_101_200_ge_98_5": gate_deep,
            "passed": bool(gate_overall and gate_deep),
        },
    }


def evaluate_pytorch_models(
    student_model: torch.nn.Module,
    probes: Sequence[Mapping[str, Any]],
    *,
    teacher_model: torch.nn.Module | None = None,
    tokenizer: Any | None = None,
    max_seq_len: int = 0,
    model_dir: Path | str | None = None,
    router_k: int = 8,
    greedy_probe_tokens: int = GREEDY_PROBE_TOKENS,
    student_ngram_fp8: bool = False,
    kv_format: str = "nvfp4",
) -> dict[str, Any]:
    """Evaluate a PyTorch Student against a live BF16 Teacher or cached Teacher top-K probes."""
    if student_ngram_fp8:
        simulate_ngram_fp8_(student_model)
    norm_probes = _normalize_probe_rows(probes, tokenizer)
    phys_ctx = resolve_physical_context_limit(
        max_seq_len=max_seq_len,
        model_dir=model_dir,
        model_cfg=getattr(student_model, "config", None),
    )

    student_model.eval()
    kv_handles = attach_qsa_nvfp4_kv_hooks(student_model) if kv_format == "nvfp4" else []
    s_device = _text_execution_device(student_model)
    if teacher_model is not None:
        teacher_model.eval()
        t_device = _text_execution_device(teacher_model)
    else:
        t_device = s_device

    overall_acc = _BucketAccumulator()
    turn_accs = {b: _BucketAccumulator() for b in TURN_BUCKETS}
    ctx_accs = {b: _BucketAccumulator() for b in CONTEXT_BUCKETS}
    greedy_results: list[dict[str, Any]] = []
    layer_acc = _LayerAccumulator() if teacher_model is not None else None

    s_diag = LayerDiagnosticsCollector(student_model, router_k=router_k)
    t_diag = LayerDiagnosticsCollector(teacher_model, router_k=router_k) if teacher_model is not None else None

    s_diag.attach()
    if t_diag is not None:
        t_diag.attach()

    try:
        with torch.no_grad():
            for probe in norm_probes:
                turn = int(probe["turn"])
                ctx_tokens = int(probe["context_tokens"])
                stats: dict[str, Any] | None = None
                while True:
                    ids_list = list(probe["input_ids"])
                    drop = 0
                    if len(ids_list) > phys_ctx:
                        drop = len(ids_list) - phys_ctx
                        ids_list = ids_list[-phys_ctx:]
                    positions = [
                        int(p) - drop
                        for p in (probe.get("eval_positions") or [len(ids_list) + drop - 1])
                        if 0 <= (int(p) - drop) < len(ids_list)
                    ]
                    if not positions:
                        positions = [len(ids_list) - 1]

                    s_diag.clear()
                    s_ids = torch.tensor([ids_list], dtype=torch.long, device=s_device)
                    try:
                        if teacher_model is not None and t_diag is not None:
                            s_pos_logits = _logits_at_positions(student_model, s_ids, positions)
                            t_diag.clear()
                            t_ids = torch.tensor([ids_list], dtype=torch.long, device=t_device)
                            t_pos_logits = _logits_at_positions(teacher_model, t_ids, positions).to(s_pos_logits.device)
                            stats = compute_distribution_metrics(t_pos_logits, s_pos_logits)
                            layer_acc.add_pair(t_diag, s_diag, eval_positions=positions, router_k=router_k)  # type: ignore[union-attr]
                        elif probe.get("teacher_topk"):
                            tk = probe["teacher_topk"]
                            valid_tk = [
                                (int(x["pos"]) - drop, x["token_ids"], x["logprobs"])
                                for x in tk
                                if 0 <= (int(x["pos"]) - drop) < len(ids_list)
                                and x.get("token_ids")
                                and x.get("logprobs")
                            ]
                            if not valid_tk:
                                stats = None
                                break
                            pos_list = [p_adj for p_adj, _, _ in valid_tk]
                            s_pos_logits = _logits_at_positions(student_model, s_ids, pos_list)
                            t_top_ids = torch.tensor([tids for _, tids, _ in valid_tk], dtype=torch.long, device=s_pos_logits.device)
                            t_top_lps = torch.tensor([tlps for _, _, tlps in valid_tk], dtype=torch.float32, device=s_pos_logits.device)
                            stats = compute_topk_distribution_metrics(t_top_ids, t_top_lps, s_pos_logits)
                        else:
                            raise ValueError(f"Probe {probe.get('episode_id')} turn {turn} lacks teacher_model and teacher_topk")
                        break
                    except torch.OutOfMemoryError:
                        s_diag.clear()
                        if t_diag is not None:
                            t_diag.clear()
                        if s_ids.is_cuda:
                            torch.cuda.empty_cache()
                        if phys_ctx <= 2048:
                            raise
                        phys_ctx = max(2048, phys_ctx // 2)
                if stats is None:
                    continue

                tb = turn_bucket_of(turn)
                cb = context_bucket_of(ctx_tokens)
                overall_acc.add(stats)
                turn_accs[tb].add(stats)
                ctx_accs[cb].add(stats)

                is_deep = bool(probe.get("is_deep_probe") or turn in DEEP_PROBE_TURNS)
                if is_deep and (teacher_model is not None or probe.get("teacher_greedy_tokens") is not None):
                    if probe.get("teacher_greedy_tokens") is not None:
                        t_gen = [int(x) for x in probe["teacher_greedy_tokens"]]
                    else:
                        t_gen = _generate_greedy_tokens_pytorch(
                            teacher_model,  # type: ignore[arg-type]
                            torch.tensor([ids_list], dtype=torch.long, device=t_device),
                            context_limit=phys_ctx,
                            max_probe_tokens=greedy_probe_tokens,
                            tokenizer=tokenizer,
                        )
                    s_gen = _generate_greedy_tokens_pytorch(
                        student_model,
                        s_ids,
                        context_limit=phys_ctx,
                        max_probe_tokens=greedy_probe_tokens,
                        tokenizer=tokenizer,
                    )
                    gm = compute_greedy_prefix_match(t_gen, s_gen, max_tokens=greedy_probe_tokens)
                    gm["episode_id"] = probe.get("episode_id")
                    gm["turn"] = turn
                    gm["context_tokens"] = ctx_tokens
                    greedy_results.append(gm)
    finally:
        for h in kv_handles:
            h.remove()
        s_diag.detach()
        if t_diag is not None:
            t_diag.detach()

    return _build_report(
        mode="pytorch",
        overall_acc=overall_acc,
        turn_accs=turn_accs,
        ctx_accs=ctx_accs,
        greedy_results=greedy_results,
        layer_acc=layer_acc,
        phys_ctx=phys_ctx,
        kv_format=kv_format,
    )


def _parse_vllm_token_str(tok_str: str) -> int | None:
    if isinstance(tok_str, str) and tok_str.startswith("token_id:"):
        try:
            return int(tok_str.split(":", 1)[1])
        except ValueError:
            return None
    return None


def _token_key_from_logprob(entry: Mapping[str, Any]) -> str:
    raw = str(entry.get("token") or "")
    tid = _parse_vllm_token_str(raw)
    return str(tid) if tid is not None else raw


def _http_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    context_limit: int,
    prompt_tokens: int,
    temperature: float = 0.0,
    top_logprobs: int = 20,
    reasoning_effort: str = "high",
    stream: bool = True,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Send an OpenAI chat completion request with Natural Thinking ON and physics max_tokens."""
    max_tokens = compute_physics_max_tokens(prompt_tokens, context_limit=context_limit)

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "return_tokens_as_token_ids": True,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )

    think_parts: list[str] = []
    ans_parts: list[str] = []
    gen_ids: list[int] = []
    token_top_maps: list[dict[str, float]] = []
    loop_hit = False
    loop_reason = ""

    with urllib.request.urlopen(req, timeout=300) as resp:
        if not stream:
            data = json.loads(resp.read().decode("utf-8"))
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            think_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            ans_txt = str(msg.get("content") or "")
            lp_items = (ch.get("logprobs") or {}).get("content") or []
            for it in lp_items:
                tid = _parse_vllm_token_str(str(it.get("token") or ""))
                if tid is not None:
                    gen_ids.append(tid)
                tmap: dict[str, float] = {}
                for top in it.get("top_logprobs") or []:
                    tmap[_token_key_from_logprob(top)] = float(top["logprob"])
                if not tmap and it.get("token") is not None and it.get("logprob") is not None:
                    tmap[_token_key_from_logprob(it)] = float(it["logprob"])
                token_top_maps.append(tmap)
            if not gen_ids and tokenizer is not None and (think_txt or ans_txt):
                gen_ids = list(tokenizer.encode(think_txt + ans_txt, add_special_tokens=False))
            loop_hit, loop_reason = detect_repetition_loop(
                think_txt + "\n</think>\n" + ans_txt, token_ids=gen_ids or None
            )
            return {
                "think_text": think_txt,
                "assistant_text": ans_txt,
                "gen_ids": gen_ids,
                "top_maps": token_top_maps,
                "loop_detected": loop_hit,
                "loop_reason": loop_reason,
            }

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

            for it in (ch.get("logprobs") or {}).get("content") or []:
                tid = _parse_vllm_token_str(str(it.get("token") or ""))
                if tid is not None:
                    gen_ids.append(tid)
                tmap = {}
                for top in it.get("top_logprobs") or []:
                    tmap[_token_key_from_logprob(top)] = float(top["logprob"])
                if not tmap and it.get("token") is not None and it.get("logprob") is not None:
                    tmap[_token_key_from_logprob(it)] = float(it["logprob"])
                token_top_maps.append(tmap)

            if len(gen_ids) >= 32 and len(gen_ids) % 16 == 0:
                comb = "".join(think_parts)[-4000:] + "\n</think>\n" + "".join(ans_parts)[-4000:]
                hit, why = detect_repetition_loop(comb, token_ids=gen_ids or None)
                if hit:
                    loop_hit = True
                    loop_reason = why
                    break

    think_txt = "".join(think_parts)
    ans_txt = "".join(ans_parts)
    if not gen_ids and tokenizer is not None and (think_txt or ans_txt):
        gen_ids = list(tokenizer.encode(think_txt + ans_txt, add_special_tokens=False))
    return {
        "think_text": think_txt,
        "assistant_text": ans_txt,
        "gen_ids": gen_ids,
        "top_maps": token_top_maps,
        "loop_detected": loop_hit,
        "loop_reason": loop_reason,
    }


def evaluate_http(
    student_url: str,
    student_model: str,
    probes: Sequence[Mapping[str, Any]],
    *,
    teacher_url: str | None = None,
    teacher_model: str | None = None,
    max_seq_len: int = 0,
    model_dir: Path | str | None = None,
    tokenizer: Any | None = None,
    reasoning_effort: str = "high",
    top_logprobs: int = 20,
    greedy_probe_tokens: int = GREEDY_PROBE_TOKENS,
    kv_format: str = "nvfp4",
) -> dict[str, Any]:
    """Evaluate Student OpenAI-compatible HTTP endpoint against live Teacher HTTP or cached Teacher top-K."""
    phys_ctx = resolve_physical_context_limit(
        max_seq_len=max_seq_len,
        model_dir=model_dir,
        server_url=student_url,
    )
    norm_probes = _normalize_probe_rows(probes, tokenizer, reasoning_effort=reasoning_effort)

    overall_acc = _BucketAccumulator()
    turn_accs = {b: _BucketAccumulator() for b in TURN_BUCKETS}
    ctx_accs = {b: _BucketAccumulator() for b in CONTEXT_BUCKETS}
    greedy_results: list[dict[str, Any]] = []

    for probe in norm_probes:
        turn = int(probe["turn"])
        ctx_tokens = int(probe.get("context_tokens") or 0)
        messages = probe.get("messages")
        if not messages:
            raise ValueError(f"HTTP eval requires 'messages' on probe {probe.get('episode_id')} turn {turn}")
        prompt_tokens = ctx_tokens or sum(len(str(m.get("content") or "")) // 4 + 4 for m in messages)

        s_resp = _http_chat_completion(
            student_url,
            student_model,
            messages,
            context_limit=phys_ctx,
            prompt_tokens=prompt_tokens,
            temperature=0.0,
            top_logprobs=top_logprobs,
            reasoning_effort=reasoning_effort,
            stream=True,
            tokenizer=tokenizer,
        )

        if teacher_url:
            t_resp = _http_chat_completion(
                teacher_url,
                teacher_model or student_model,
                messages,
                context_limit=phys_ctx,
                prompt_tokens=prompt_tokens,
                temperature=0.0,
                top_logprobs=top_logprobs,
                reasoning_effort=reasoning_effort,
                stream=True,
                tokenizer=tokenizer,
            )
            t_maps = t_resp["top_maps"]
            t_gen = t_resp["gen_ids"]
        elif probe.get("teacher_topk"):
            t_maps = [
                {str(tid): float(lp) for tid, lp in zip(entry["token_ids"], entry["logprobs"])}
                for entry in probe["teacher_topk"]
            ]
            t_gen = [int(x) for x in (probe.get("teacher_greedy_tokens") or [])]
        else:
            raise ValueError(f"Probe {probe.get('episode_id')} turn {turn} requires teacher_url or teacher_topk")

        s_maps = s_resp["top_maps"]
        n_cmp = min(len(t_maps), len(s_maps))
        stats = compute_sparse_topk_metrics(t_maps[:n_cmp], s_maps[:n_cmp])
        tb = turn_bucket_of(turn)
        cb = context_bucket_of(prompt_tokens)
        overall_acc.add(stats)
        turn_accs[tb].add(stats)
        ctx_accs[cb].add(stats)

        if (probe.get("is_deep_probe") or turn in DEEP_PROBE_TURNS) and t_gen:
            gm = compute_greedy_prefix_match(t_gen, s_resp["gen_ids"], max_tokens=greedy_probe_tokens)
            gm["episode_id"] = probe.get("episode_id")
            gm["turn"] = turn
            gm["context_tokens"] = prompt_tokens
            greedy_results.append(gm)

    return _build_report(
        mode="http",
        overall_acc=overall_acc,
        turn_accs=turn_accs,
        ctx_accs=ctx_accs,
        greedy_results=greedy_results,
        layer_acc=None,
        phys_ctx=phys_ctx,
        kv_format=kv_format,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier-1 Long-Horizon 100-200+ Turn Agreement & Drift Eval")
    ap.add_argument("--mode", choices=("pytorch", "http", "cache-teacher"), required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="Path to long_horizon_eval_100_200t.jsonl[.gz]")
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--teacher-model", type=str, default=None, help="HF model dir/name or served model name")
    ap.add_argument("--student-model", type=str, default=None, help="HF model dir/name or served model name")
    ap.add_argument("--teacher-url", type=str, default=None, help="OpenAI-compatible Teacher base URL")
    ap.add_argument("--student-url", type=str, default=None, help="OpenAI-compatible Student base URL")
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = auto-physics via compute_physical_context_limit")
    ap.add_argument("--reasoning-effort", choices=("high", "low"), default="high")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--student-ptq-dir", type=Path, default=None, help="Optional NVFP4/FP8 PTQ/QAD state (.pt or dir) for pytorch eval")
    ap.add_argument("--quant-kind", choices=("none", "nvfp4", "fp8"), default="none", help="Quantized student wrapper for pytorch eval")
    ap.add_argument(
        "--student-ngram-fp8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simulate Splash 1.7.7 F8_E4M3 quantization on student ngram_embedding in pytorch mode (default: True)",
    )
    ap.add_argument(
        "--kv-format",
        choices=("bf16", "nvfp4"),
        default="nvfp4",
        help="QSA KV cache format simulated/reported during eval (default: nvfp4)",
    )
    args = ap.parse_args(argv)

    rows = read_jsonl(args.dataset)

    if args.mode == "http":
        if not args.student_url or not args.student_model:
            raise SystemExit("--student-url and --student-model are required in http mode")
        report = evaluate_http(
            args.student_url,
            args.student_model,
            rows,
            teacher_url=args.teacher_url,
            teacher_model=args.teacher_model,
            max_seq_len=args.max_seq_len,
            model_dir=args.student_model if Path(args.student_model).exists() else None,
            reasoning_effort=args.reasoning_effort,
            top_logprobs=args.topk,
            kv_format=args.kv_format,
        )
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["overall"], indent=2))
        return 0 if report["gates"]["passed"] else 1

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    tok_src = args.student_model or args.teacher_model
    if not tok_src:
        raise SystemExit("--student-model or --teacher-model must be provided")

    if str(_QAD_DIR) not in sys.path:
        sys.path.insert(0, str(_QAD_DIR))
    ctl = None
    try:
        import cache_teacher_logits as _ctl
        ctl = _ctl
    except Exception:
        pass

    if ctl is not None and Path(tok_src).is_dir():
        tok = ctl.load_qwen4_tokenizer(Path(tok_src))
    else:
        tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.mode == "cache-teacher":
        if not args.teacher_model:
            raise SystemExit("--teacher-model is required for cache-teacher mode")
        if ctl is not None and Path(args.teacher_model).is_dir():
            t_model, _ = ctl.load_qwen4_bf16_teacher(Path(args.teacher_model), device=dev_str)
            eff_max_seq = args.max_seq_len
            if eff_max_seq <= 0 and dev_str.startswith("cuda"):
                free_b, _ = torch.cuda.mem_get_info(0)
                eff_max_seq = ctl.compute_eager_forward_context_limit(Path(args.teacher_model), free_b)
        else:
            t_model = AutoModelForCausalLM.from_pretrained(
                args.teacher_model, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
            )
            eff_max_seq = args.max_seq_len
        probes = _normalize_probe_rows(rows, tok, reasoning_effort=args.reasoning_effort)
        cached = cache_teacher_outputs(
            t_model,
            probes,
            args.out_file,
            topk=args.topk,
            max_seq_len=eff_max_seq,
            model_dir=args.teacher_model if Path(args.teacher_model).exists() else None,
            tokenizer=tok,
        )
        print(json.dumps({"cached_probes": len(cached), "out_file": str(args.out_file), "eff_max_seq": eff_max_seq}, indent=2))
        return 0

    if not args.student_model:
        raise SystemExit("--student-model is required for pytorch mode")

    eff_max_seq = args.max_seq_len
    if args.quant_kind == "nvfp4" and Path(args.student_model).is_dir():
        import train_qad_nvfp4 as qnv4
        s_model = qnv4.load_qwen4_bf16_cpu(Path(args.student_model))
        ptq_state = qnv4.load_ptq_state(args.student_ptq_dir)
        qnv4.setup_qad_student_and_place(
            s_model,
            mode="eval",
            active_layers=set(),
            ptq_state=ptq_state,
            device=dev_str,
            student_ngram_fp8=args.student_ngram_fp8,
        )
        if eff_max_seq <= 0 and ctl is not None and dev_str.startswith("cuda"):
            free_b, _ = torch.cuda.mem_get_info(0)
            eff_max_seq = ctl.compute_eager_forward_context_limit(Path(args.student_model), free_b)
    elif args.quant_kind == "fp8" and Path(args.student_model).is_dir():
        import train_qad_fp8 as qfp8
        s_model = qfp8.load_qwen4_bf16_cpu(Path(args.student_model), student_ngram_fp8=args.student_ngram_fp8)
        ptq_state = qfp8.load_fp8_ptq_state(args.student_ptq_dir)
        qfp8.setup_fp8_qad_student(
            s_model,
            mode="eval",
            active_layers=set(),
            ptq_state=ptq_state,
            device=dev_str,
            student_ngram_fp8=False,
        )
        if eff_max_seq <= 0 and ctl is not None and dev_str.startswith("cuda"):
            free_b, _ = torch.cuda.mem_get_info(0)
            eff_max_seq = ctl.compute_eager_forward_context_limit(Path(args.student_model), free_b)
    elif ctl is not None and Path(args.student_model).is_dir():
        s_model, _ = ctl.load_qwen4_bf16_teacher(Path(args.student_model), device=dev_str)
        if args.student_ngram_fp8:
            simulate_ngram_fp8_(s_model)
        if eff_max_seq <= 0 and dev_str.startswith("cuda"):
            free_b, _ = torch.cuda.mem_get_info(0)
            eff_max_seq = ctl.compute_eager_forward_context_limit(Path(args.student_model), free_b)
    else:
        s_model = AutoModelForCausalLM.from_pretrained(
            args.student_model, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
        )
        if args.student_ngram_fp8:
            simulate_ngram_fp8_(s_model)

    t_model = None
    if args.teacher_model:
        if ctl is not None and Path(args.teacher_model).is_dir():
            t_model, _ = ctl.load_qwen4_bf16_teacher(Path(args.teacher_model), device=dev_str)
        else:
            t_model = AutoModelForCausalLM.from_pretrained(
                args.teacher_model, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
            )

    report = evaluate_pytorch_models(
        s_model,
        rows,
        teacher_model=t_model,
        tokenizer=tok,
        max_seq_len=eff_max_seq,
        model_dir=args.student_model if Path(args.student_model).exists() else None,
        student_ngram_fp8=False,
        kv_format=args.kv_format,
    )
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "gates": report["gates"]}, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
