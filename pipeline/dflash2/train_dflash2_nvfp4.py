#!/usr/bin/env python3
"""Train Qwen4-35B-NVFP4 DFlash2 drafter directly against W4A16_NVFP4 + PEFT LoRA on Colab.

Fixes the three causes of low NVFP4 speculative acceptance:
1. Captures `layers[lid + 1].attn_hyper_connection` `out[0]` (`next_layer_mix`, `[B, T, 2048]`)
   matching `qwen4-mac` `Qwen4ExpTarget.cpp` (`draftReadsNextMix=true`).
2. Extracts target hidden states & top-K distributions directly from `balllvin/Qwen4-35B-NVFP4`
   with `adapters/peft` toggled `80% LoRA / 20% base`.
3. Trains with multi-temperature MAL + tree top-4/top-16 recall/KL, STE `af4g64` QAT matching
   `DraftCheckpoint.cpp`, validation split, and EMA (`0.995`).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
QAD_DIR = SCRIPT_DIR.parent / "qad"
if str(QAD_DIR) not in sys.path:
    sys.path.insert(0, str(QAD_DIR))

from contextlib import contextmanager, nullcontext
from dflash2_model import DFlash2DraftModel
from nvfp4_target_loader import load_nvfp4_qwen4_with_optional_lora, set_lora_enabled

TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
BLOCK_SIZE = 8
TOPK_SAVE = 64
SELECTOR_TOP_K = 16
DEFAULT_TARGET_REPO = "balllvin/Qwen4-35B-NVFP4"
DEFAULT_STATE_DATASET = "balllvin/qwen4-bscode-rl-state"

# Parameter names on DFlash2DraftModel quantized to af4g64 by DraftCheckpoint.cpp
QAT_PARAM_NAMES = (
    "fc",
    "selector_hidden",
    "attn_conv_proj",
    "mlp_conv_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@contextmanager
def af4g64_qat_context(draft: nn.Module, *, active: bool = True):
    """Apply STE af4g64 fake quantization to all DraftCheckpoint.cpp projection parameters."""
    if not active:
        yield
        return
    qat_ids: set[int] = set()
    for pname, param in draft.named_parameters():
        leaf = pname.rsplit(".", 1)[-1]
        if leaf in QAT_PARAM_NAMES and param.ndim == 2:
            qat_ids.add(id(param))
    orig_linear = F.linear

    def _qat_linear(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if id(weight) in qat_ids:
            weight = fake_quant_af4g64(weight)
        return orig_linear(inp, weight, bias)

    F.linear = _qat_linear
    try:
        yield
    finally:
        F.linear = orig_linear


def resolve_compute_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def resolve_draft_dtype() -> torch.dtype:
    # DFlash2 SwiGLU + SDPA overflows in float16 on T4; run draft in float32 when bf16 is unavailable.
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32


def load_draft_model(
    model_dir: Path,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float32,
) -> DFlash2DraftModel:
    cfg = json.loads((model_dir / "config.json").read_text())
    draft = DFlash2DraftModel(cfg).to(device=device, dtype=dtype)
    draft.load_safetensors(str(model_dir / "model.safetensors"), dtype=dtype)
    return draft


def detect_repetition_loop(token_ids: list[int], min_gram: int = 32, max_repeats: int = 3) -> bool:
    """Stop runaway generation only via genuine n-gram repetition-loop detection."""
    n = len(token_ids)
    if n < min_gram * max_repeats:
        return False
    tail = token_ids[-min_gram:]
    count = 0
    pos = n - min_gram
    while pos >= 0:
        if token_ids[pos : pos + min_gram] == tail:
            count += 1
            if count >= max_repeats:
                return True
            pos -= min_gram
        else:
            pos -= 1
    return False


def fake_quant_af4g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """STE affine 4-bit group-64 fake quantization matching DraftCheckpoint.cpp."""
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        return w
    out, in_dim = w.shape
    wg = w.float().reshape(out, in_dim // group_size, group_size)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    scale = ((wmax - wmin) / 15.0).clamp_min(1e-8)
    q = ((wg - wmin) / scale).round().clamp(0.0, 15.0)
    dq = (q * scale + wmin).reshape(out, in_dim).to(w.dtype)
    return w + (dq - w).detach()


def attach_af4g64_qat_unused():
    return []


def read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def register_next_mix_hooks(model: nn.Module) -> tuple[dict[int, np.ndarray], list[Any]]:
    layers = model.model.layers
    captured: dict[int, np.ndarray] = {}
    hooks: list[Any] = []
    for lid in TARGET_LAYER_IDS:
        ahc = getattr(layers[lid + 1], "attn_hyper_connection", None)
        if ahc is None:
            raise RuntimeError(f"Layer {lid + 1} missing attn_hyper_connection")

        def _make(layer_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.ndim == 4:
                    hs = hs.float().mean(dim=2)
                captured[layer_idx] = hs[0].detach().to(torch.float16).cpu().numpy()
            return _hook

        hooks.append(ahc.register_forward_hook(_make(lid)))
    return captured, hooks


def two_distinct_windows(ids: list[int], mask: list[int] | None, win: int = 2048) -> list[tuple[list[int], list[int] | None]]:
    """For long multi-turn episodes > 3584 tokens, return up to 2 high-assistant windows."""
    if len(ids) <= 3584 or mask is None:
        return [crop_to_assistant_window(ids, mask, win)]
    n = len(ids)
    mid = n // 2
    first_end = min(n, max(win + 256, mid + 256))
    second_beg = max(0, min(n - win, mid - 256))
    w1 = crop_to_assistant_window(ids[:first_end], mask[:first_end], win)
    w2 = crop_to_assistant_window(ids[second_beg:], mask[second_beg:], win)
    out = [w1]
    if w2[1] is None or sum(w2[1]) >= 24:
        out.append(w2)
    return out


def crop_to_assistant_window(
    ids: list[int],
    mask: list[int] | None,
    max_ctx: int,
) -> tuple[list[int], list[int] | None]:
    """Keep up to `max_ctx` tokens while preserving assistant turns (`mask > 0`) when prompts exceed `max_ctx`."""
    if len(ids) <= max_ctx:
        return ids, mask
    if mask is None:
        return ids[-max_ctx:], None
    nz = [i for i, m in enumerate(mask) if m > 0]
    if not nz:
        return ids[:max_ctx], mask[:max_ctx]
    first_a, last_a = nz[0], nz[-1]
    if last_a < max_ctx:
        return ids[:max_ctx], mask[:max_ctx]
    # Center/anchor so assistant tokens fit inside max_ctx with prompt context before them
    start = max(0, min(first_a - 256, len(ids) - max_ctx))
    end = start + max_ctx
    return ids[start:end], mask[start:end]


@torch.no_grad()
def forward_and_extract_one(
    model: nn.Module,
    captured: dict[int, np.ndarray],
    input_ids: list[int],
    max_ctx: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Run target forward in natural sequence chunks up to physical VRAM limit and return feats + topk."""
    if len(input_ids) < 32:
        return None
    if len(input_ids) > max_ctx:
        input_ids = input_ids[:max_ctx]
    t_len = len(input_ids)
    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)

    captured.clear()
    # Compute transformer hidden states cleanly without allocating full [T, V] lm_head logits at once
    base_out = model.model(input_ids=ids_t, use_cache=False, return_dict=True)
    if len(captured) != len(TARGET_LAYER_IDS):
        raise RuntimeError(f"Captured {len(captured)} / {len(TARGET_LAYER_IDS)} layers")
    feats = np.concatenate([captured[lid] for lid in TARGET_LAYER_IDS], axis=-1).astype(np.float16)

    # Chunked lm_head projection: row s holds log_softmax(logits[s]) predicting ids[s + 1].
    hidden = base_out.last_hidden_state[0]  # [T, 2048]
    lm_w = model.lm_head.weight
    topk_vals = np.zeros((t_len, TOPK_SAVE), dtype=np.float16)
    topk_idx = np.zeros((t_len, TOPK_SAVE), dtype=np.int32)
    chunk = 128
    for s in range(0, t_len - 1, chunk):
        e = min(t_len - 1, s + chunk)
        logits = F.linear(hidden[s:e].to(device=lm_w.device, dtype=lm_w.dtype), lm_w).float()
        log_probs = F.log_softmax(logits, dim=-1)
        vals, idx = torch.topk(log_probs, k=TOPK_SAVE, dim=-1)
        topk_vals[s:e] = vals.to(torch.float16).cpu().numpy()
        topk_idx[s:e] = idx.to(torch.int32).cpu().numpy()

    return (
        np.asarray(input_ids, dtype=np.int32),
        feats,
        topk_vals,
        topk_idx,
    )


@torch.no_grad()
def evaluate_draft_acceptance(
    draft: DFlash2DraftModel,
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    docs: list[dict[str, Any]],
    *,
    device: torch.device,
    compute_dtype: torch.dtype | None = None,
    temperature: float = 0.7,
    anchors_per_doc: int = 8,
    max_ctx: int = 1024,
) -> tuple[float, float, float]:
    """Measure draft token acceptance (`acc`), expected accepted length (`mal`), and top-16 recall
    matching `train_dflash2.py` & Splash `candidate_selector`.
    """
    draft.eval()
    mask_id = int(draft.mask_token_id)
    total_acc = 0.0
    total_mal = 0.0
    total_rec16 = 0.0
    count = 0
    rng = random.Random(1234)
    offs = np.arange(BLOCK_SIZE - 1, dtype=np.int64)
    cdtype = compute_dtype or resolve_draft_dtype()

    ew = embed_weight.to(device=device, dtype=cdtype)
    lw = lm_head_weight.to(device=device, dtype=cdtype)

    for doc in docs:
        ids = doc["ids"]
        feats = doc["feats"]
        topk_vals = doc["topk_vals"]
        topk_idx = doc["topk_idx"]
        t_len = int(ids.shape[0])
        if t_len <= BLOCK_SIZE + 8:
            continue
        loss_mask = doc.get("loss_mask")
        valid_anchors = [
            a for a in range(8, t_len - BLOCK_SIZE + 1)
            if (loss_mask is None or int(loss_mask[a]) == 1)
        ]
        if not valid_anchors:
            valid_anchors = list(range(8, t_len - BLOCK_SIZE + 1))
        chosen = sorted(rng.sample(valid_anchors, min(anchors_per_doc, len(valid_anchors))))

        c0 = max(0, chosen[0] - max_ctx)
        c_end = int(chosen[-1])
        ctx_feat = torch.from_numpy(feats[c0:c_end]).to(device=device, dtype=cdtype)
        ctx_pos = torch.arange(c0, c_end, device=device, dtype=torch.long)
        anchor_pos = torch.tensor(chosen, device=device, dtype=torch.long)

        blk_ids = torch.tensor(
            [[int(ids[a])] + [mask_id] * (BLOCK_SIZE - 1) for a in chosen],
            device=device,
            dtype=torch.long,
        )
        blk_emb = F.embedding(blk_ids, ew)

        ac_ctx = torch.amp.autocast("cuda", dtype=cdtype) if cdtype == torch.bfloat16 else nullcontext()
        with ac_ctx:
            hidden_out = draft.forward_hidden(
                feats=ctx_feat,
                ctx_pos=ctx_pos,
                anchor_pos=anchor_pos,
                block_emb=blk_emb,
            )[:, 1:, :]  # [M, S, 2048]

        unary_all = F.linear(hidden_out.to(lw.dtype), lw).float()
        unary_vals, cands = torch.topk(unary_all, k=SELECTOR_TOP_K, dim=-1)

        idx_teacher = np.asarray(chosen, dtype=np.int64)[:, None] + offs[None, :]  # [M, S]
        prev_toks = torch.from_numpy(ids[idx_teacher].astype(np.int64)).to(device)
        tgt_idx = torch.from_numpy(topk_idx[idx_teacher].astype(np.int64)).to(device)
        tgt_logp = torch.from_numpy(topk_vals[idx_teacher].astype(np.float32)).to(device)

        scores = draft.selector_scores(hidden_out, unary_vals, cands, prev_toks)
        q = torch.softmax(scores / max(temperature, 1e-4), dim=-1)
        p_t = torch.softmax(tgt_logp / max(temperature, 1e-4), dim=-1)

        match = (cands.unsqueeze(-1) == tgt_idx.unsqueeze(-2)).float()
        p_at = (match * p_t.unsqueeze(-2)).sum(dim=-1)
        acc = torch.minimum(p_at, q).sum(dim=-1)  # [M, S]
        cum_acc = torch.cumprod(acc, dim=-1)
        mal = 1.0 + cum_acc.sum(dim=-1)

        total_acc += float(acc.mean()) * len(chosen)
        total_mal += float(mal.mean()) * len(chosen)
        total_rec16 += float(p_at.sum(dim=-1).mean()) * len(chosen)
        count += len(chosen)

    denom = max(1, count)
    return total_acc / denom, total_mal / denom, total_rec16 / denom


def compute_multi_regime_loss(
    draft: DFlash2DraftModel,
    hidden_out: torch.Tensor,   # [M, S, H]
    lm_weight: torch.Tensor,    # [V, H]
    prev_toks: torch.Tensor,    # [M, S]
    tgt_idx: torch.Tensor,      # [M, S, K]
    tgt_logp: torch.Tensor,     # [M, S, K]
    gamma: float = 4.0,
    unary_kl_weight: float = 0.50,
    selector_kl_weight: float = 0.40,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-temperature accept_mal + full-vocab unary KL + top-16 selector tree KL."""
    m_blk, s_len, _ = hidden_out.shape
    device = hidden_out.device
    pos_w = torch.exp(-torch.arange(s_len, device=device, dtype=torch.float32) / gamma)
    pos_w = pos_w / pos_w.sum()

    unary_all = F.linear(hidden_out.to(lm_weight.dtype), lm_weight)  # [M, S, V] bf16
    unary_all_f = unary_all.float()
    unary_vals, cands = torch.topk(unary_all_f, SELECTOR_TOP_K, dim=-1)  # [M, S, 16]
    scores = draft.selector_scores(hidden_out, unary_vals, cands, prev_toks)  # [M, S, 16]

    match = (cands.unsqueeze(-1) == tgt_idx.unsqueeze(-2)).float()  # [M, S, 16, K]
    loss_total = torch.tensor(0.0, device=device, dtype=torch.float32)
    metrics: dict[str, float] = {}

    for weight, temp, tag in ((0.55, 0.7, "t07"), (0.25, 0.15, "t015"), (0.20, 1.0, "t10")):
        p_raw = torch.softmax(tgt_logp, dim=-1)
        if tag == "t07":
            # Truncate tail matching served min_p=0.08 before T=0.7 scaling
            p_max = p_raw.amax(dim=-1, keepdim=True)
            keep = p_raw >= 0.08 * p_max
            p_t = torch.softmax(torch.where(keep, tgt_logp / 0.7, torch.full_like(tgt_logp, -1e9)), dim=-1)
        else:
            p_t = torch.softmax(tgt_logp / temp, dim=-1)

        log_q_sel = F.log_softmax(scores / temp, dim=-1)
        q_t = torch.exp(log_q_sel)
        p_at = (match * p_t.unsqueeze(-2)).sum(dim=-1)
        acc_t = torch.minimum(p_at, q_t).sum(dim=-1)  # [M, S]
        cum_acc_t = torch.cumprod(acc_t, dim=-1)
        mal_loss_t = -cum_acc_t.mean()

        # Full-248k-vocab unary KL pulling missed teacher tokens into candidate set
        z_scaled = unary_all_f / temp
        logZ = torch.logsumexp(z_scaled, dim=-1, keepdim=True)
        z_tgt = torch.gather(z_scaled, -1, tgt_idx.clamp(min=0))
        logq_u = z_tgt - logZ
        u_ce = -(p_t * logq_u).sum(dim=-1)
        u_ent = -(p_t * torch.log(p_t.clamp(min=1e-9))).sum(dim=-1)
        unary_kl_t = ((u_ce - u_ent).clamp(min=0.0) * pos_w[None, :]).sum(dim=-1).mean()

        # Top-16 selector tree KL calibrating secondary candidate branches
        hit_mass = p_at.sum(dim=-1, keepdim=True)
        valid_sel = (hit_mass.squeeze(-1) > 1e-6).float()
        p_cand = p_at / hit_mass.clamp_min(1e-9)
        sel_ce = -(p_cand * log_q_sel).sum(dim=-1)
        sel_ent = -(p_cand * torch.log(p_cand.clamp(min=1e-9))).sum(dim=-1)
        sel_kl_t = ((sel_ce - sel_ent).clamp(min=0.0) * valid_sel * pos_w[None, :]).sum(dim=-1).mean()

        loss_total = loss_total + weight * (mal_loss_t + unary_kl_weight * unary_kl_t + selector_kl_weight * sel_kl_t)
        if tag == "t07":
            metrics["acc"] = float(acc_t.detach().mean())
            metrics["mal"] = float(1.0 + cum_acc_t.detach().sum(dim=-1).mean())
            metrics["recall16"] = float(p_at.detach().sum(dim=-1).mean())

    metrics["loss"] = float(loss_total.detach())
    return loss_total, metrics


def run_parity_gate(args: argparse.Namespace) -> int:
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    dev = torch.device("cuda:0")
    t0 = time.perf_counter()
    nvfp4_dir = Path(snapshot_download(
        args.target_repo,
        ignore_patterns=["model-vision.safetensors"],
    ))
    print(f"[parity] Target snapshot ready at {nvfp4_dir} in {time.perf_counter()-t0:.1f}s", flush=True)

    model, meta = load_nvfp4_qwen4_with_optional_lora(
        nvfp4_dir,
        lora_dir=nvfp4_dir / "adapters" / "peft",
        gpu_expert_layers=args.gpu_expert_layers,
        cpu_embed=args.cpu_embed,
        device="cuda:0",
    )
    compute_dtype = meta["dtype"]
    tok = AutoTokenizer.from_pretrained(str(nvfp4_dir))
    captured, hooks = register_next_mix_hooks(model)

    # Load 6 diverse pre-existing docs (3 multi-turn BSD episodes + 3 QAD train_p2 docs -> ~30s parity gate)
    docs_raw: list[tuple[str, list[int], list[int] | None]] = []
    if args.episodes:
        eps = read_jsonl_any(Path(args.episodes))
        for ep in eps[:3]:
            ids_w, mask_w = crop_to_assistant_window(list(ep["input_ids"]), list(ep["loss_mask"]), args.max_ctx)
            docs_raw.append((ep["id"], ids_w, mask_w))
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(DEFAULT_STATE_DATASET, repo_type="dataset")
        pt_files = sorted(f for f in files if f.startswith("qad_teacher_cache/train_p2/") and f.endswith(".pt"))
        if pt_files:
            lp = hf_hub_download(DEFAULT_STATE_DATASET, pt_files[0], repo_type="dataset")
            obj = torch.load(lp, map_location="cpu", weights_only=False)
            items = obj if isinstance(obj, list) else obj.get("samples", obj.get("windows", obj.get("items", [])))
            for idx, it in enumerate(items[:3]):
                ids = it["input_ids"] if "input_ids" in it else it.get("ids")
                if ids is None:
                    continue
                if isinstance(ids, torch.Tensor):
                    ids = ids.tolist()
                mask = it.get("loss_mask")
                if isinstance(mask, torch.Tensor):
                    mask = mask.tolist()
                ids_w, mask_w = crop_to_assistant_window(
                    [int(x) for x in ids],
                    [int(x) for x in mask] if mask is not None else None,
                    args.max_ctx,
                )
                docs_raw.append((f"qad_p2_{idx}", ids_w, mask_w))
    except Exception as e:
        print(f"[parity] Note: train_p2 fallback ({e})", flush=True)

    extracted_docs: list[dict[str, Any]] = []
    set_lora_enabled(meta, True)
    t_ext = time.perf_counter()
    for doc_id, ids, mask in docs_raw:
        res = forward_and_extract_one(model, captured, ids, args.max_ctx, dev)
        if res is not None:
            d_ids, feats, topk_vals, topk_idx = res
            extracted_docs.append({
                "id": doc_id,
                "ids": d_ids,
                "feats": feats,
                "topk_vals": topk_vals,
                "topk_idx": topk_idx,
                "loss_mask": np.asarray(mask[: len(d_ids)], dtype=np.uint8) if mask else None,
            })
    dt_ext = time.perf_counter() - t_ext
    print(
        f"[parity] Extracted {len(extracted_docs)} docs in {dt_ext:.2f}s ({dt_ext / max(1, len(extracted_docs)):.2f}s/doc) "
        f"feat_std={np.mean([float(d['feats'].astype(np.float32).std()) for d in extracted_docs]):.4f}",
        flush=True,
    )

    embed_w = model.model.embed_tokens.weight.detach().clone()
    lm_w = model.lm_head.weight.detach().clone()
    del model
    torch.cuda.empty_cache()

    draft_dtype = resolve_draft_dtype()
    for label, repo_id, sub in (
        ("NVFP4-existing-dflash2", args.target_repo, "dflash2"),
        ("RadixArk-Qwen4-Dflash2", "RadixArk/Qwen4-35B-A3B-Dflash2", None),
    ):
        try:
            if sub:
                cfg_p = Path(hf_hub_download(repo_id, f"{sub}/config.json"))
                _wt_p = Path(hf_hub_download(repo_id, f"{sub}/model.safetensors"))
                d_dir = cfg_p.parent
            else:
                d_dir = Path(snapshot_download(repo_id))
            draft = load_draft_model(d_dir, device=dev, dtype=draft_dtype)
            with af4g64_qat_context(draft, active=False):
                acc, mal, rec16 = evaluate_draft_acceptance(
                    draft, embed_w, lm_w, extracted_docs, device=dev, compute_dtype=draft_dtype
                )
            with af4g64_qat_context(draft, active=True):
                qacc, qmal, qrec16 = evaluate_draft_acceptance(
                    draft, embed_w, lm_w, extracted_docs, device=dev, compute_dtype=draft_dtype
                )
            print(
                f"[PARITY GATE] {label} ({draft_dtype}): bf16/fp32(acc={acc:.4f}, mal={mal:.3f}, r16={rec16:.4f}) "
                f"af4g64(acc={qacc:.4f}, mal={qmal:.3f}, r16={qrec16:.4f})",
                flush=True,
            )
            del draft
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[PARITY GATE] {label} skipped/error: {e}", flush=True)

    return 0


def extract_jobs_features(model, meta, captured, jobs: list[dict[str, Any]], feat_dir: Path, max_ctx: int, dev: torch.device) -> list[dict[str, Any]]:
    manifest_rows = []
    t_start = time.perf_counter()
    for i, job in enumerate(jobs):
        fp = feat_dir / f"{job['id']}.npz"
        if fp.exists():
            manifest_rows.append({"id": job["id"], "domain": job["domain"], "path": str(fp)})
            continue
        set_lora_enabled(meta, job["use_lora"])
        res = forward_and_extract_one(model, captured, job["ids"], min(max_ctx, len(job["ids"])), dev)
        if res is None:
            continue
        d_ids, feats, topk_vals, topk_idx = res
        mask_arr = (
            np.asarray(job["mask"][: len(d_ids)], dtype=np.uint8)
            if job["mask"] is not None
            else np.ones((len(d_ids),), dtype=np.uint8)
        )
        np.savez(
            fp,
            ids=d_ids,
            feats=feats,
            topk_vals=topk_vals,
            topk_idx=topk_idx,
            loss_mask=mask_arr,
        )
        manifest_rows.append({"id": job["id"], "domain": job["domain"], "path": str(fp)})
        if (i + 1) % 20 == 0 or (i + 1) == len(jobs):
            elapsed = time.perf_counter() - t_start
            print(f"  extracted {i + 1}/{len(jobs)} docs ({elapsed:.1f}s elapsed)", flush=True)
    return manifest_rows


def train_dflash2_stage(
    args: argparse.Namespace,
    out_dir: Path,
    init_dir: Path,
    embed_w: torch.Tensor,
    lm_w: torch.Tensor,
    manifest_rows: list[dict[str, Any]],
    total_steps: int,
    stage_tag: str,
    push_every: int,
    oversample_open: int = 1,
) -> tuple[float, float, Path]:
    from huggingface_hub import HfApi

    dev = torch.device("cuda:0")
    rng = random.Random(42)
    docs = []
    for m in manifest_rows:
        z = np.load(m["path"])
        docs.append({
            "id": m["id"],
            "domain": m["domain"],
            "ids": z["ids"],
            "feats": z["feats"],
            "topk_vals": z["topk_vals"],
            "topk_idx": z["topk_idx"],
            "loss_mask": z["loss_mask"],
        })
    rng.shuffle(docs)
    n_val = max(12, min(40, len(docs) // 10))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]
    weighted_pool = list(train_docs)
    if oversample_open > 1:
        open_docs = [d for d in train_docs if d["domain"] in ("open_onpolicy", "open_sft", "train_p2")]
        for _ in range(oversample_open - 1):
            weighted_pool.extend(open_docs)
    print(f"[{stage_tag}] Train docs={len(train_docs)} (pool={len(weighted_pool)}), Val docs={len(val_docs)}", flush=True)

    draft_dtype = resolve_draft_dtype()
    draft = load_draft_model(init_dir, device=dev, dtype=draft_dtype)
    draft.train()

    ew_cuda = embed_w.to(device=dev, dtype=draft_dtype)
    lw_cuda = lm_w.to(device=dev, dtype=draft_dtype)

    with af4g64_qat_context(draft, active=True):
        acc0, mal0, rec0 = evaluate_draft_acceptance(
            draft, ew_cuda, lw_cuda, val_docs, device=dev, compute_dtype=draft_dtype
        )
    print(f"[{stage_tag} val step 0 af4g64 ({draft_dtype})] acc={acc0:.4f}, mal={mal0:.3f}, recall16={rec0:.4f}", flush=True)

    ema_params = {k: v.detach().float().clone() for k, v in draft.state_dict().items()}
    opt = torch.optim.AdamW(draft.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    qat_start = total_steps // 2
    mask_id = int(draft.mask_token_id)
    np_rng = np.random.default_rng(42 if stage_tag == "stageA" else 1337)
    best_mal = mal0
    best_dir = out_dir / "best"

    def lr_at(s: int) -> float:
        warm = min(100, max(1, total_steps // 10))
        if s < warm:
            return args.lr * (s + 1) / warm
        prog = (s - warm) / max(1, total_steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    t_train = time.perf_counter()
    for step in range(1, total_steps + 1):
        qat_on = step >= qat_start
        cur_lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        doc = weighted_pool[int(np_rng.integers(0, len(weighted_pool)))]
        ids = doc["ids"]
        feats = doc["feats"]
        topk_vals = doc["topk_vals"]
        topk_idx = doc["topk_idx"]
        mask = doc["loss_mask"]
        t_len = len(ids)
        c_end = min(t_len - BLOCK_SIZE, args.max_ctx)
        if c_end <= 16:
            continue

        valid = np.where(mask[8:c_end] > 0)[0] + 8
        if len(valid) < args.n_anchors:
            valid = np.arange(8, c_end)
        anchors = np.sort(np_rng.choice(valid, size=min(args.n_anchors, len(valid)), replace=len(valid) < args.n_anchors))

        ctx_feat_t = torch.from_numpy(feats[:c_end]).to(dev, dtype=draft_dtype)
        ctx_pos_t = torch.arange(c_end, device=dev, dtype=torch.long)
        anchor_pos_t = torch.tensor(anchors, device=dev, dtype=torch.long)

        blk_ids_list = [[int(ids[a])] + [mask_id] * (BLOCK_SIZE - 1) for a in anchors]
        blk_ids_t = torch.tensor(blk_ids_list, device=dev, dtype=torch.long)
        blk_emb_t = F.embedding(blk_ids_t, ew_cuda)

        offs = np.arange(BLOCK_SIZE - 1, dtype=np.int64)
        idx_teacher = anchors[:, None] + offs[None, :]
        prev_toks_t = torch.from_numpy(ids[idx_teacher].astype(np.int64)).to(dev)
        tgt_idx_t = torch.from_numpy(topk_idx[idx_teacher].astype(np.int64)).to(dev)
        tgt_logp_t = torch.from_numpy(topk_vals[idx_teacher].astype(np.float32)).to(dev)

        ac_ctx = torch.amp.autocast("cuda", dtype=draft_dtype) if draft_dtype == torch.bfloat16 else nullcontext()
        with af4g64_qat_context(draft, active=qat_on):
            with ac_ctx:
                hidden_all = draft.forward_hidden(
                    feats=ctx_feat_t,
                    ctx_pos=ctx_pos_t,
                    anchor_pos=anchor_pos_t,
                    block_emb=blk_emb_t,
                )
                hidden_out = hidden_all[:, 1:, :]
                loss, metrics = compute_multi_regime_loss(
                    draft,
                    hidden_out,
                    lw_cuda,
                    prev_toks_t,
                    tgt_idx_t,
                    tgt_logp_t,
                    unary_kl_weight=getattr(args, "unary_kl_weight", 0.50),
                    selector_kl_weight=getattr(args, "selector_kl_weight", 0.40),
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for k, v in draft.state_dict().items():
                ema_params[k].mul_(0.995).add_(v.detach().float(), alpha=0.005)

        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t_train
            print(
                f"[{stage_tag}] step {step:4d}/{total_steps} lr={cur_lr:.2e} qat={int(qat_on)} loss={float(loss):.4f} "
                f"acc={metrics['acc']:.4f} mal={metrics['mal']:.3f} r16={metrics['recall16']:.4f} dt={dt:.0f}s",
                flush=True,
            )

        if step % 200 == 0 or step == total_steps:
            orig_sd = copy.deepcopy(draft.state_dict())
            draft.load_state_dict({k: v.to(dtype=draft_dtype) for k, v in ema_params.items()})
            with af4g64_qat_context(draft, active=True):
                vacc, vmal, vrec = evaluate_draft_acceptance(
                    draft, ew_cuda, lw_cuda, val_docs, device=dev, compute_dtype=draft_dtype
                )
            print(f"[{stage_tag} VAL EMA+af4g64 step {step}] acc={vacc:.4f}, mal={vmal:.3f}, recall16={vrec:.4f}", flush=True)
            if vmal >= best_mal or not (best_dir / "model.safetensors").exists():
                best_mal = max(best_mal, vmal)
                best_dir.mkdir(parents=True, exist_ok=True)
                draft.save_safetensors(str(best_dir))
                (best_dir / "metrics.json").write_text(json.dumps({
                    "stage": stage_tag,
                    "step": step,
                    "acc": vacc,
                    "mal": vmal,
                    "recall16": vrec,
                    "step0_acc": acc0,
                    "step0_mal": mal0,
                    "step0_recall16": rec0,
                    "train_docs": len(train_docs),
                    "val_docs": len(val_docs),
                }, indent=2))
                print(f"  -> Saved new best EMA checkpoint to {best_dir} (mal={vmal:.3f})", flush=True)
            if args.push_repo and (step % push_every == 0 or step == total_steps) and (best_dir / "model.safetensors").exists():
                try:
                    HfApi().upload_folder(
                        repo_id=args.push_repo,
                        repo_type="dataset",
                        folder_path=str(best_dir),
                        path_in_repo=args.push_subdir,
                        commit_message=f"DFlash2 NVFP4 v5 {stage_tag} step {step} best_mal={best_mal:.3f}",
                    )
                    print(f"  -> Pushed {best_dir} to {args.push_repo}/{args.push_subdir}", flush=True)
                except Exception as exc:
                    print(f"  [warn] HF push skipped (checkpoint saved locally at {best_dir}): {exc}", flush=True)
            draft.load_state_dict(orig_sd)
            draft.train()

    del draft, ew_cuda, lw_cuda, opt, ema_params
    torch.cuda.empty_cache()
    return mal0, best_mal, best_dir


def run_extract_and_train(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    dev = torch.device("cuda:0")
    out_dir = Path(args.work_dir)
    feat_dir = out_dir / "feats"
    feat_dir.mkdir(parents=True, exist_ok=True)
    corpus_meta_path = out_dir / "manifest.jsonl"
    stage_b_meta_path = out_dir / "manifest_stage_b.jsonl"

    nvfp4_dir = Path(snapshot_download(args.target_repo, ignore_patterns=["model-vision.safetensors"]))
    tok = AutoTokenizer.from_pretrained(str(nvfp4_dir))

    # Stage A: fast high-signal code + QAD feature extraction (guaranteed HF push in ~15-20 min)
    if not corpus_meta_path.exists() or args.force_extract:
        model, meta = load_nvfp4_qwen4_with_optional_lora(
            nvfp4_dir,
            lora_dir=nvfp4_dir / "adapters" / "peft",
            gpu_expert_layers=args.gpu_expert_layers,
            cpu_embed=args.cpu_embed,
            device="cuda:0",
        )
        compute_dtype = meta["dtype"]
        captured, hooks = register_next_mix_hooks(model)

        jobs_a: list[dict[str, Any]] = []
        if args.episodes:
            ep_rows = read_jsonl_any(Path(args.episodes))
            if args.episodes_limit > 0:
                ep_rows = ep_rows[: args.episodes_limit]
            for ep in ep_rows:
                ids_w, mask_w = crop_to_assistant_window(list(ep["input_ids"]), list(ep["loss_mask"]), args.max_ctx)
                jobs_a.append({
                    "id": ep["id"],
                    "domain": "bscode",
                    "ids": ids_w,
                    "mask": mask_w,
                    "use_lora": random.Random(ep["id"]).random() < 0.80,
                })

        if getattr(args, "include_waves", False):
            import hashlib
            sealed_ids: set[str] = set()
            sealed_hashes: set[str] = set()
            for sfn in ("tasks/all_sealed_eval.jsonl", "tasks/ultraterminal_sealed_eval.jsonl", "tasks/custom_sealed_eval.jsonl"):
                try:
                    sp = Path(hf_hub_download(DEFAULT_STATE_DATASET, sfn, repo_type="dataset"))
                    for sl in sp.read_text(encoding="utf-8").splitlines():
                        if not sl.strip():
                            continue
                        sr = json.loads(sl)
                        for k in ("task_id", "raw_task_id"):
                            if sr.get(k):
                                sealed_ids.add(str(sr[k]))
                        if sr.get("prompt"):
                            sealed_hashes.add(hashlib.sha256(str(sr["prompt"]).strip().encode("utf-8")).hexdigest())
                except Exception:
                    pass
            for wfn in ("shards/wave3_shaped.jsonl.gz", "shards/wave2_shaped.jsonl.gz", "shards/wave1_shaped.jsonl.gz", "shards/wave1_cyber_raw.jsonl.gz"):
                try:
                    wp = Path(hf_hub_download(DEFAULT_STATE_DATASET, wfn, repo_type="dataset"))
                    with gzip.open(wp, "rt", encoding="utf-8") as wfh:
                        for idx, line in enumerate(wfh):
                            if not line.strip():
                                continue
                            wr = json.loads(line)
                            if wr.get("loop_detected"):
                                continue
                            if wr.get("task_id") in sealed_ids:
                                continue
                            ptxt = str(wr.get("prompt_text") or "").strip()
                            if ptxt and hashlib.sha256(ptxt.encode("utf-8")).hexdigest() in sealed_hashes:
                                continue
                            turns = wr.get("turns") or []
                            if not turns or not isinstance(turns[-1], dict) or "prompt_ids" not in turns[-1]:
                                continue
                            last_seq = list(turns[-1]["prompt_ids"]) + list(turns[-1]["gen_ids"])
                            wmask = [0] * len(last_seq)
                            for tr in turns:
                                p0, g0 = len(tr["prompt_ids"]), len(tr["gen_ids"])
                                for k in range(p0, min(len(wmask), p0 + g0)):
                                    wmask[k] = 1
                            if sum(wmask) < 24:
                                continue
                            for wi, (iw, mw) in enumerate(two_distinct_windows(last_seq, wmask, args.max_ctx)):
                                jobs_a.append({
                                    "id": f"wave_{Path(wfn).stem}_{idx}_{wi}",
                                    "domain": "ut_open_prose" if wr.get("category") in ("ut_knowledge_work", "ut_business_automation") else "bscode_ut_hard",
                                    "ids": iw,
                                    "mask": mw,
                                    "use_lora": True if getattr(args, "lora_only", False) else (idx % 5) != 0,
                                })
                except Exception as exc:
                    print(f"[warn] skipped {wfn}: {exc}", flush=True)

        files = HfApi().list_repo_files(DEFAULT_STATE_DATASET, repo_type="dataset")
        for cache_dir in ("qad_teacher_cache/bscode_polish", "qad_teacher_cache/train_p2"):
            pt_files = sorted(f for f in files if f.startswith(cache_dir + "/") and f.endswith(".pt"))
            collected = 0
            for pf in pt_files[: (4 if cache_dir.endswith("train_p2") else 2)]:
                if collected >= args.qad_per_shard:
                    break
                lp = hf_hub_download(DEFAULT_STATE_DATASET, pf, repo_type="dataset")
                obj = torch.load(lp, map_location="cpu", weights_only=False)
                items = obj if isinstance(obj, list) else obj.get("samples", obj.get("windows", obj.get("items", [])))
                random.Random(42).shuffle(items)
                for idx, it in enumerate(items):
                    if collected >= args.qad_per_shard:
                        break
                    ids = it["input_ids"] if "input_ids" in it else it.get("ids")
                    if ids is None:
                        continue
                    if isinstance(ids, torch.Tensor):
                        ids = ids.tolist()
                    mask = it.get("loss_mask")
                    if isinstance(mask, torch.Tensor):
                        mask = mask.tolist()
                    ids_w, mask_w = crop_to_assistant_window(
                        [int(x) for x in ids],
                        [int(x) for x in mask] if mask is not None else None,
                        args.max_ctx,
                    )
                    jobs_a.append({
                        "id": f"qad_{Path(pf).stem}_{idx}",
                        "domain": cache_dir.split("/")[-1],
                        "ids": ids_w,
                        "mask": mask_w,
                        "use_lora": (collected % 5) != 0,
                    })
                    collected += 1

        if args.ultrachat_count > 0:
            try:
                from datasets import load_dataset

                ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
                added = 0
                for row_idx, row in enumerate(ds):
                    if added >= args.ultrachat_count:
                        break
                    msgs = row.get("messages") or []
                    if len(msgs) < 2:
                        continue
                    ids_u: list[int] = []
                    mask_u: list[int] = []
                    built: list[dict[str, str]] = []
                    for msg in msgs:
                        role = msg.get("role", "")
                        if role == "assistant":
                            prefix = tok.apply_chat_template(
                                built, tokenize=False, add_generation_prompt=True, enable_thinking=True
                            )
                            p_len = len(tok.encode(prefix, add_special_tokens=False))
                            built.append(msg)
                            full = tok.apply_chat_template(
                                built, tokenize=False, add_generation_prompt=False, enable_thinking=True
                            )
                            f_ids = tok.encode(full, add_special_tokens=False)
                            if len(f_ids) > len(ids_u):
                                mask_u.extend([0] * max(0, p_len - len(mask_u)))
                                mask_u.extend([1] * max(0, len(f_ids) - len(mask_u)))
                                ids_u = f_ids
                        else:
                            built.append(msg)
                            full = tok.apply_chat_template(
                                built, tokenize=False, add_generation_prompt=False, enable_thinking=True
                            )
                            f_ids = tok.encode(full, add_special_tokens=False)
                            if len(f_ids) > len(ids_u):
                                mask_u.extend([0] * max(0, len(f_ids) - len(mask_u)))
                                ids_u = f_ids
                        if len(ids_u) >= args.max_ctx:
                            break
                    if len(ids_u) >= 64 and sum(mask_u[: len(ids_u)]) >= 24:
                        ids_w, mask_w = crop_to_assistant_window(ids_u, mask_u[: len(ids_u)], args.max_ctx)
                        jobs_a.append({
                            "id": f"ultrachat_{row_idx}",
                            "domain": "open_sft",
                            "ids": ids_w,
                            "mask": mask_w,
                            "use_lora": (added % 5) != 0,
                        })
                        added += 1
                print(f"[stageA] Loaded {added} open-ended SFT conversations from HuggingFaceH4/ultrachat_200k", flush=True)
            except Exception as exc:
                print(f"[warn] ultrachat_200k fallback skipped: {exc}", flush=True)

        print(f"[stageA extract] Extracting features for {len(jobs_a)} docs (max_ctx={args.max_ctx})...", flush=True)
        manifest_a = extract_jobs_features(model, meta, captured, jobs_a, feat_dir, args.max_ctx, dev)
        with corpus_meta_path.open("w") as f:
            for m in manifest_a:
                f.write(json.dumps(m) + "\n")

        embed_w = model.model.embed_tokens.weight.detach().to(dtype=compute_dtype, device="cpu").clone()
        lm_w = model.lm_head.weight.detach().to(dtype=compute_dtype, device="cpu").clone()
        torch.save({"embed_w": embed_w, "lm_w": lm_w}, out_dir / "target_tables.pt")
        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()
    else:
        manifest_a = [json.loads(l) for l in corpus_meta_path.read_text().splitlines() if l.strip()]
        tbl = torch.load(out_dir / "target_tables.pt", map_location="cpu", weights_only=False)
        embed_w, lm_w = tbl["embed_w"], tbl["lm_w"]

    init_dir = Path(snapshot_download(args.init_repo))
    if args.init_subdir:
        init_dir = init_dir / args.init_subdir
    elif not (init_dir / "model.safetensors").exists() and (init_dir / "dflash2" / "model.safetensors").exists():
        init_dir = init_dir / "dflash2"
    print(f"[train] Initializing Stage A from {init_dir}", flush=True)

    if args.skip_stage_a and (out_dir / "best" / "model.safetensors").exists():
        best_dir = out_dir / "best"
        print(f"[train] Skipping Stage A; reusing checkpoint at {best_dir}", flush=True)
    else:
        oversample = 2 if args.ultrachat_count > 0 and args.open_count == 0 else 1
        _, _, best_dir = train_dflash2_stage(
            args, out_dir, init_dir, embed_w, lm_w, manifest_a, args.stage_a_steps, "stageA", push_every=args.stage_a_steps, oversample_open=oversample
        )

    # Stage B: on-policy open-ended rollouts + mixed continuation training
    if args.open_prompts and args.open_count > 0:
        if not stage_b_meta_path.exists() or args.force_extract:
            model, meta = load_nvfp4_qwen4_with_optional_lora(
                nvfp4_dir,
                lora_dir=nvfp4_dir / "adapters" / "peft",
                gpu_expert_layers=args.gpu_expert_layers,
                cpu_embed=args.cpu_embed,
                device="cuda:0",
            )
            captured, hooks = register_next_mix_hooks(model)
            prompts = read_jsonl_any(Path(args.open_prompts))[: args.open_count]
            bsz = max(1, int(args.open_batch_size))
            pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
            print(f"[stageB extract] Generating {len(prompts)} on-policy open-ended responses (batch={bsz}, open_max_ctx={args.open_max_ctx}, T=0.7, loop-stop)...", flush=True)
            lm_w_dev = model.lm_head.weight
            jobs_b: list[dict[str, Any]] = []
            for b0 in range(0, len(prompts), bsz):
                batch_prompts = prompts[b0 : b0 + bsz]
                use_lora = (b0 // bsz) % 5 != 0
                set_lora_enabled(meta, use_lora)
                p_ids_list: list[list[int]] = []
                for r in batch_prompts:
                    text = tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                    p_ids_list.append(tok.encode(text, add_special_tokens=False))
                max_p = max(len(p) for p in p_ids_list)
                cur_rows = [[pad_id] * (max_p - len(p)) + p for p in p_ids_list]
                attn_rows = [[0] * (max_p - len(p)) + [1] * len(p) for p in p_ids_list]
                cur_t = torch.tensor(cur_rows, dtype=torch.long, device=dev)
                attn_t = torch.tensor(attn_rows, dtype=torch.long, device=dev)
                pos_t = (attn_t.cumsum(dim=-1) - 1).clamp(min=0)
                budget = max(96, args.open_max_ctx - max_p)
                gen_lists: list[list[int]] = [[] for _ in batch_prompts]
                done = [False] * len(batch_prompts)
                with torch.no_grad():
                    out = model.model(input_ids=cur_t, attention_mask=attn_t, position_ids=pos_t, use_cache=True, return_dict=True)
                    pkv = out.past_key_values
                    logits = F.linear(out.last_hidden_state[:, -1].to(device=lm_w_dev.device, dtype=lm_w_dev.dtype), lm_w_dev).float()
                    for _ in range(budget):
                        probs = F.softmax(logits / 0.7, dim=-1)
                        nxt_t = torch.multinomial(probs, 1)
                        nxt_vals = nxt_t.squeeze(-1).tolist()
                        for bi, nv in enumerate(nxt_vals):
                            if not done[bi]:
                                gen_lists[bi].append(int(nv))
                                if nv == tok.eos_token_id or detect_repetition_loop(gen_lists[bi]):
                                    done[bi] = True
                        if all(done):
                            break
                        attn_t = torch.cat([attn_t, torch.ones((len(batch_prompts), 1), dtype=torch.long, device=dev)], dim=1)
                        pos_t = (attn_t[:, -1:] + pos_t[:, -1:])
                        out = model.model(
                            input_ids=nxt_t,
                            attention_mask=attn_t,
                            position_ids=pos_t,
                            past_key_values=pkv,
                            use_cache=True,
                            return_dict=True,
                        )
                        pkv = out.past_key_values
                        logits = F.linear(out.last_hidden_state[:, -1].to(device=lm_w_dev.device, dtype=lm_w_dev.dtype), lm_w_dev).float()
                for bi, p_ids in enumerate(p_ids_list):
                    idx = b0 + bi
                    full_ids = p_ids + gen_lists[bi]
                    mask = [0] * len(p_ids) + [1] * len(gen_lists[bi])
                    jobs_b.append({
                        "id": f"open_onpolicy_{idx}",
                        "domain": "open_onpolicy",
                        "ids": full_ids,
                        "mask": mask,
                        "use_lora": use_lora,
                    })
                print(f"  open rollouts {min(b0 + bsz, len(prompts))}/{len(prompts)} done", flush=True)

            manifest_b = extract_jobs_features(model, meta, captured, jobs_b, feat_dir, args.open_max_ctx, dev)
            with stage_b_meta_path.open("w") as f:
                for m in manifest_b:
                    f.write(json.dumps(m) + "\n")
            for h in hooks:
                h.remove()
            del model
            torch.cuda.empty_cache()
        else:
            manifest_b = [json.loads(l) for l in stage_b_meta_path.read_text().splitlines() if l.strip()]

        all_manifest = manifest_a + manifest_b
        train_dflash2_stage(
            args, out_dir, best_dir, embed_w, lm_w, all_manifest, args.steps, "stageB", push_every=400, oversample_open=2
        )

    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("parity-gate", "extract-train"))
    ap.add_argument("--target-repo", default=DEFAULT_TARGET_REPO)
    ap.add_argument("--init-repo", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--init-subdir", default="")
    ap.add_argument("--episodes", default="")
    ap.add_argument("--episodes-limit", type=int, default=100)
    ap.add_argument("--open-prompts", default="")
    ap.add_argument("--open-count", type=int, default=32)
    ap.add_argument("--open-batch-size", type=int, default=8)
    ap.add_argument("--qad-per-shard", type=int, default=80)
    ap.add_argument("--ultrachat-count", type=int, default=0)
    ap.add_argument("--gpu-expert-layers", type=int, default=22)
    ap.add_argument("--cpu-embed", action="store_true")
    ap.add_argument("--push-repo", default="balllvin/qwen4-bscode-rl-state")
    ap.add_argument("--push-subdir", default="dflash2_nvfp4_v5")
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--open-max-ctx", type=int, default=896)
    ap.add_argument("--work-dir", default="/content/dflash2_nvfp4_run")
    ap.add_argument("--stage-a-steps", type=int, default=800)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--n-anchors", type=int, default=16)
    ap.add_argument("--unary-kl-weight", type=float, default=0.50)
    ap.add_argument("--selector-kl-weight", type=float, default=0.40)
    ap.add_argument("--include-waves", action="store_true")
    ap.add_argument("--lora-only", action="store_true")
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--skip-stage-a", action="store_true")
    args = ap.parse_args()
    if args.mode == "parity-gate":
        return run_parity_gate(args)
    return run_extract_and_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
