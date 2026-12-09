#!/usr/bin/env python3
"""Parity verification and acceptance-directed local MPS training for DFlash2 on
Qwen4-35B-A3B-OBLITERATED.

Modes:
  --parity   verify exact numerical parity of dflash2_model.py against extract_dflash2 --parity
  --train    train DFlash2 locally on MPS (bf16) from extracted 5-layer features + top-128 logits
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dflash2_model import DFlash2DraftModel  # noqa: E402

SERVED_TEMP = 0.7
SERVED_TOP_P = 0.95
SERVED_MIN_P = 0.08
N_EMBD = 2048
N_LAYERS_FEAT = 5
N_FEAT = N_LAYERS_FEAT * N_EMBD  # 10240
N_VOCAB = 248320
TOPK_STORED = 128


def teacher_probs(tgt_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply served sampler chain (top_p=0.95, min_p=0.08, T=0.7) to stored top-128 logits."""
    x = tgt_logits.float()
    ids = torch.argsort(-x, dim=-1)
    xs = torch.gather(x, -1, ids)
    p = torch.softmax(xs, dim=-1)
    cum = torch.cumsum(p, dim=-1)
    keep = (cum - p) < SERVED_TOP_P
    keep[..., 0] = True
    mx = torch.where(keep, p, torch.zeros_like(p)).max(dim=-1, keepdim=True).values
    keep = keep & (p >= SERVED_MIN_P * mx)
    pt = torch.exp((xs - xs[..., :1]) / SERVED_TEMP)
    pt = torch.where(keep, pt, torch.zeros_like(pt))
    pt = pt / pt.sum(dim=-1, keepdim=True)
    return ids, pt


def load_target_tables(device: str, dtype=torch.bfloat16):
    emb = np.load(os.path.join(HERE, "target_tok_embd.npy"))
    lm = np.load(os.path.join(HERE, "target_lm_head.npy"))
    return (
        torch.from_numpy(emb).to(device=device, dtype=dtype),
        torch.from_numpy(lm).to(device=device, dtype=dtype),
    )


def run_parity(args) -> int:
    pdir = args.parity_dir
    meta = dict(line.split(" ", 1) for line in open(os.path.join(pdir, "parity_meta.txt")).read().splitlines())
    n_ctx = int(meta["n_ctx_toks"])
    B = int(meta["block_size"])
    blk_toks = [int(x) for x in open(os.path.join(pdir, "parity_block_tokens.txt")).read().split()]

    feats = np.fromfile(os.path.join(pdir, "parity_feats.f32"), dtype=np.float32).reshape(n_ctx, N_FEAT)
    ref_enc = np.fromfile(os.path.join(pdir, "parity_inp_g_embeddings.f32"), dtype=np.float32).reshape(n_ctx, N_EMBD)
    ref_norm = np.fromfile(os.path.join(pdir, "parity_result_norm.f32"), dtype=np.float32).reshape(B, N_EMBD)
    ref_logits = np.fromfile(os.path.join(pdir, "parity_result_output.f32"), dtype=np.float32).reshape(B, N_VOCAB)
    ref_lattice = np.fromfile(os.path.join(pdir, "parity_lattice.f32"), dtype=np.float32).reshape(B, N_EMBD)

    cfg = json.load(open(os.path.join(args.base_dir, "config.json")))
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    dev = args.device
    model = DFlash2DraftModel(cfg).load_safetensors(os.path.join(args.base_dir, "model.safetensors"), dtype=dtype).to(device=dev, dtype=dtype)
    tok_emb, lm_head = load_target_tables(dev, dtype=dtype)

    with torch.no_grad():
        feats_t = torch.from_numpy(feats).to(dev, dtype=dtype)
        inp_g = model.encode_context(feats_t).float().cpu().numpy()
        d_enc = np.abs(inp_g - ref_enc)
        print(f"enc inp_g:    max|d|={d_enc.max():.5f} mean={d_enc.mean():.6f} corr={np.corrcoef(inp_g.ravel(), ref_enc.ravel())[0,1]:.6f}")

        ctx_pos = torch.arange(n_ctx, device=dev)
        anchor_pos = torch.tensor([n_ctx], device=dev)
        blk_ids = torch.tensor(blk_toks, device=dev, dtype=torch.long)
        blk_emb = tok_emb[blk_ids].unsqueeze(0)  # [1, B, H]

        h_final = model.forward_hidden(feats_t, ctx_pos, anchor_pos, blk_emb)  # [1, B, H]
        hf_np = h_final[0].float().cpu().numpy()
        d_norm = np.abs(hf_np - ref_norm)
        print(f"result_norm:  max|d|={d_norm.max():.5f} mean={d_norm.mean():.6f} corr={np.corrcoef(hf_np.ravel(), ref_norm.ravel())[0,1]:.6f}")

        logits = F.linear(h_final[0], lm_head).float().cpu().numpy()  # [B, V]
        d_log = np.abs(logits - ref_logits)
        print(f"logits:       max|d|={d_log.max():.5f} mean={d_log.mean():.6f} corr={np.corrcoef(logits.ravel(), ref_logits.ravel())[0,1]:.6f}")

        # Compare selector lattice at pos 1 (anchor predecessor) and pos 2..7
        K = model.selector_top_k
        all_ok = True
        for pos in range(1, B):
            ref_row = ref_lattice[pos]
            ref_cands = ref_row[:K].astype(np.int64)
            # check pos=1 scores (predecessor = anchor)
            if pos == 1:
                ref_scores = ref_row[K:2 * K]
                # evaluate our selector on ref_cands so ordering matches exactly
                cands_t = torch.tensor(ref_cands, device=dev, dtype=torch.long).view(1, 1, K)
                unary_t = torch.tensor(logits[pos, ref_cands], device=dev, dtype=torch.float32).view(1, 1, K)
                prev_t = torch.tensor([[blk_toks[0]]], device=dev, dtype=torch.long)
                our_scores = model.selector_scores(h_final[:, pos:pos + 1, :], unary_t, cands_t, prev_t)[0, 0].cpu().numpy()
                ds = np.abs(our_scores - ref_scores)
                my_top = np.argsort(-logits[pos])[:K]
                overlap = len(set(my_top.tolist()) & set(ref_cands.tolist()))
                print(f"selector pos=1: cand_overlap={overlap}/{K}, score max|d|={ds.max():.5f} mean={ds.mean():.6f} top1_match={np.argmax(our_scores)==np.argmax(ref_scores)}")
                if ds.max() > 0.25 or overlap < K - 1:
                    all_ok = False
            else:
                # check predecessor k=0 from pos-1
                prev_cands = ref_lattice[pos - 1, :K].astype(np.int64)
                ref_scores = ref_row[K:2 * K]  # predecessor idx 0
                cands_t = torch.tensor(ref_cands, device=dev, dtype=torch.long).view(1, 1, K)
                unary_t = torch.tensor(logits[pos, ref_cands], device=dev, dtype=torch.float32).view(1, 1, K)
                prev_t = torch.tensor([[prev_cands[0]]], device=dev, dtype=torch.long)
                our_scores = model.selector_scores(h_final[:, pos:pos + 1, :], unary_t, cands_t, prev_t)[0, 0].cpu().numpy()
                ds = np.abs(our_scores - ref_scores)
                my_top = np.argsort(-logits[pos])[:K]
                overlap = len(set(my_top.tolist()) & set(ref_cands.tolist()))
                print(f"selector pos={pos}: cand_overlap={overlap}/{K}, score max|d|={ds.max():.5f} mean={ds.mean():.6f}")
                if ds.max() > 0.25 or overlap < K - 1:
                    all_ok = False

        print("PARITY:", "PASS" if all_ok and d_log.mean() < 0.05 else "FAIL")
    return 0


class DocDataset:
    """Lazy-memmap dataset of full docs with reply start indices, 5-layer fp16 features, and top-128 logits."""

    def __init__(self, corpus_jsonls: str, feat_dirs: str, topk_dirs: str, meta_dirs: List[str],
                 reply_only: bool = True, max_docs: int = 0):
        metas = {}
        for md in meta_dirs:
            mp = os.path.join(md, "meta.json")
            if os.path.exists(mp):
                metas[os.path.basename(md.rstrip("/"))] = {e["id"]: e for e in json.load(open(mp))}

        c_list = [s.strip() for s in corpus_jsonls.split(",") if s.strip()]
        f_list = [s.strip() for s in feat_dirs.split(",") if s.strip()]
        t_list = [s.strip() for s in topk_dirs.split(",") if s.strip()]
        assert len(c_list) == len(f_list) == len(t_list), "corpus/feat-dir/topk-dir count mismatch"

        self.docs = []
        for corpus_jsonl, feat_dir, topk_dir in zip(c_list, f_list, t_list):
          for line in open(corpus_jsonl):
            if not line.strip():
                continue
            d = json.loads(line)
            did = d["id"]
            fpath = os.path.join(feat_dir, did + ".dflash.f16")
            if not os.path.exists(fpath):
                continue
            # topk files may be named <did>.topk.* (from extract_dflash2) or <did>.h.f32.topk.* (from corpus-1m/raw)
            ti_path = os.path.join(topk_dir, did + ".topk.i32")
            tl_path = os.path.join(topk_dir, did + ".topk.f32")
            if not os.path.exists(ti_path):
                ti_path = os.path.join(topk_dir, did + ".h.f32.topk.i32")
                tl_path = os.path.join(topk_dir, did + ".h.f32.topk.f32")
            if not (os.path.exists(ti_path) and os.path.exists(tl_path)):
                continue

            tokens = d["tokens"]
            n = len(tokens)
            n_prompt = d.get("n_prompt", 0)
            if not n_prompt:
                parts = did.rsplit("-corpus-", 1)
                if len(parts) == 2:
                    base, src = parts[0], "corpus-" + parts[1]
                else:
                    base, src = did, "corpus"
                entry = metas.get(src, {}).get(base)
                if entry and entry.get("n_prompt"):
                    n_prompt = int(entry["n_prompt"])

            reply_beg = max(1, n_prompt - 1) if (reply_only and n_prompt > 0) else 1
            if n - reply_beg < 16:
                continue
            self.docs.append({
                "id": did,
                "tokens": np.asarray(tokens, dtype=np.int64),
                "n": n,
                "reply_beg": reply_beg,
                "fpath": fpath,
                "ti_path": ti_path,
                "tl_path": tl_path,
            })
            if max_docs > 0 and len(self.docs) >= max_docs:
                break

        tot_tok = sum(d["n"] for d in self.docs)
        tot_rep = sum(d["n"] - d["reply_beg"] for d in self.docs)
        rep_lens = np.array([max(1, d["n"] - d["reply_beg"]) for d in self.docs], dtype=np.float64)
        self.doc_probs = rep_lens / rep_lens.sum()
        print(f"dataset: {len(self.docs)} docs, {tot_tok:,} total tokens, {tot_rep:,} draftable reply positions", flush=True)

    def sample_doc_batch(self, rng: np.random.Generator, n_anchors: int, block_size: int, max_ctx: int = 2048,
                         proportional: bool = True):
        """Sample one document (proportional to reply length by default), crop to <= max_ctx, pick n_anchors."""
        idx = int(rng.choice(len(self.docs), p=self.doc_probs)) if proportional else int(rng.integers(0, len(self.docs)))
        d = self.docs[idx]
        n = d["n"]
        rb = d["reply_beg"]
        # Valid anchors a satisfy rb <= a <= n - block_size (so a+1..a+block_size-1 exist)
        a_hi = n - block_size
        if a_hi < rb:
            rb = max(1, n - block_size - 16)
        # Choose a reply window if doc is longer than max_ctx
        if n > max_ctx:
            # pick an anchor center in [rb, a_hi], take up to max_ctx tokens ending around it
            win_end = min(n, max(rb + 256, int(rng.integers(rb + 32, n + 1))))
            win_beg = max(0, win_end - max_ctx)
        else:
            win_beg, win_end = 0, n

        a_lo = max(rb, win_beg + 1)
        a_hi = min(win_end - block_size, n - block_size)
        if a_hi < a_lo:
            a_lo = win_beg + 1
            a_hi = win_end - block_size

        avail = np.arange(a_lo, a_hi + 1)
        m = min(n_anchors, len(avail))
        anchors = np.sort(rng.choice(avail, size=m, replace=False))

        feats_mm = np.memmap(d["fpath"], dtype=np.float16, mode="r").reshape(n, N_FEAT)
        ti_mm = np.memmap(d["ti_path"], dtype=np.int32, mode="r").reshape(n, TOPK_STORED)
        tl_mm = np.memmap(d["tl_path"], dtype=np.float32, mode="r").reshape(n, TOPK_STORED)

        # Slice context [win_beg : max_anchor]
        ctx_end = int(anchors[-1])
        feats = np.array(feats_mm[win_beg:ctx_end], dtype=np.float16)
        ctx_pos = np.arange(win_beg, ctx_end, dtype=np.int64)

        # Target tokens & teacher top-128 for each anchor's 7 draft slots (i = 1..B-1):
        # slot i predicts tokens[a + i], teacher logits live at index a + i - 1, prev token is tokens[a + i - 1]
        S = block_size - 1
        offs = np.arange(S, dtype=np.int64)[None, :]  # 0..6
        idx_teacher = anchors[:, None] + offs         # [M, 7]
        anchor_toks = d["tokens"][anchors]            # [M]
        prev_toks = d["tokens"][idx_teacher]          # [M, 7]
        tgt_toks = d["tokens"][idx_teacher + 1]       # [M, 7]
        ti = np.array(ti_mm[idx_teacher], dtype=np.int64)     # [M, 7, 128]
        tl = np.array(tl_mm[idx_teacher], dtype=np.float32)   # [M, 7, 128]

        return feats, ctx_pos, anchors, anchor_toks, prev_toks, tgt_toks, ti, tl


def export_gguf(
    model: DFlash2DraftModel,
    ckpt_dir: str,
    gguf_path: str,
    selector_top_k: int,
    *,
    convert_script: str = "",
    target_model_dir: str = "",
):
    model.save_safetensors(ckpt_dir, selector_top_k=selector_top_k)
    conv = convert_script or os.environ.get("LLAMA_CPP_CONVERT_GGUF", "convert_hf_to_gguf.py")
    tgt_dir = target_model_dir or os.environ.get("QWEN4_TOKENIZER_DIR", "")
    cmd = [
        sys.executable,
        conv,
        ckpt_dir,
        *(["--target-model-dir", tgt_dir] if tgt_dir else []),
        "--outtype", "bf16",
        "--outfile", gguf_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"exported GGUF -> {gguf_path} (selector_top_k={selector_top_k})", flush=True)


def compute_dflash2_loss(
    model: DFlash2DraftModel,
    h_final: torch.Tensor,      # [M, B, H]
    lm_head: torch.Tensor,      # [V, H]
    prev_toks: torch.Tensor,    # [M, S]
    ti: torch.Tensor,           # [M, S, 128]
    tl: torch.Tensor,           # [M, S, 128]
    selector_top_k: int,
    loss_mode: str = "accept_mal",
    unary_kl_weight: float = 0.05,
    gamma: float = 5.0,
):
    """Acceptance-directed loss for DFlash2 (both candidate recall and selector calibration).

    Computes:
      1. unary_logits = h_final[:, 1:] @ lm_head.T  ([M, S, V])
      2. candidates = topk(unary_logits, selector_top_k)  ([M, S, K])
      3. scores = selector_scores(h_final[:, 1:], unary, candidates, prev_toks)  ([M, S, K])
      4. q = softmax(scores / SERVED_TEMP)  ([M, S, K])
      5. acc[m, s] = sum_k min(p(candidates[m,s,k]), q[m,s,k])
      6. Expected accepted length = sum_{j=0}^{S-1} prod_{i=0}^{j} acc[:, i]
      7. Optional small unary KL on teacher top-128 so high-p tokens missed by top-K get pulled in!
    """
    M, B, H = h_final.shape
    S = B - 1
    hs = h_final[:, 1:, :]  # [M, S, H]

    # Full-vocab unary logits in bf16 -> fp32 for topk + optional unary KL
    unary_all = F.linear(hs.to(lm_head.dtype), lm_head)  # [M, S, V] bf16

    # Teacher served distribution on top-128 support
    t_ord, t_p = teacher_probs(tl)                      # [M, S, 128]
    t_ids = torch.gather(ti, -1, t_ord)                 # [M, S, 128]

    # Top-K candidates for selector (exact match to dflash2.cpp)
    unary_vals, cands = torch.topk(unary_all.float(), selector_top_k, dim=-1)  # [M, S, K]
    scores = model.selector_scores(hs, unary_vals, cands, prev_toks)           # [M, S, K] fp32
    q = torch.softmax(scores / SERVED_TEMP, dim=-1)                            # [M, S, K]

    # Match candidate ids against teacher support (top-32 covers >99.98% of served mass)
    t_ids_s = t_ids[..., :48]
    t_p_s = t_p[..., :48]
    match = (cands.unsqueeze(-1) == t_ids_s.unsqueeze(-2))                     # [M, S, K, 48]
    p_at = (match.float() * t_p_s.unsqueeze(-2)).sum(dim=-1)                   # [M, S, K]

    cand_recall = p_at.sum(dim=-1)                                             # [M, S]
    acc = torch.minimum(p_at, q).sum(dim=-1)                                   # [M, S]

    # Differentiable expected accepted length: sum_{j=0}^{S-1} prod_{i=0}^j acc_i
    cum_acc = torch.cumprod(acc, dim=-1)                                       # [M, S]
    exp_mal = 1.0 + cum_acc.sum(dim=-1).mean()

    # Position decay weights
    pos_w = torch.exp(-torch.arange(S, device=acc.device, dtype=torch.float32) / gamma)
    pos_w = pos_w / pos_w.sum()

    if loss_mode == "accept_mal":
        # Direct expected accepted length (normalized by S so scale is ~[-1, 0])
        main_loss = -cum_acc.mean()
    elif loss_mode == "accept_decay":
        main_loss = -(acc * pos_w[None, :]).sum(dim=-1).mean()
    elif loss_mode == "accept_flat":
        main_loss = -acc.mean()
    else:
        raise ValueError(loss_mode)

    # Unary teacher-KL on top-48 (pulls any missed teacher tokens into top-K candidates)
    if unary_kl_weight > 0.0:
        z_scaled = unary_all.float() / SERVED_TEMP
        logZ = torch.logsumexp(z_scaled, dim=-1)                               # [M, S]
        z_tgt = torch.gather(z_scaled, -1, t_ids_s.clamp(min=0))               # [M, S, 48]
        logq_u = z_tgt - logZ.unsqueeze(-1)
        # Forward KL(p || q_unary) = sum p * (log p - log q); omit constant H(p)
        u_ce = -(t_p_s * logq_u).sum(dim=-1)                                   # [M, S]
        u_ent = -(t_p_s * torch.log(t_p_s.clamp(min=1e-9))).sum(dim=-1)
        u_kl = (u_ce - u_ent).clamp(min=0.0)
        unary_loss = (u_kl * pos_w[None, :]).sum(dim=-1).mean()
        total_loss = main_loss + unary_kl_weight * unary_loss
    else:
        unary_loss = torch.zeros((), device=acc.device)
        total_loss = main_loss

    stats = {
        "loss": float(total_loss.detach()),
        "main_loss": float(main_loss.detach()),
        "unary_kl": float(unary_loss.detach()),
        "acc_mean": float(acc.detach().mean()),
        "exp_mal": float(exp_mal.detach()),
        "cand_recall": float(cand_recall.detach().mean()),
        "per_pos": [round(float(x), 4) for x in cum_acc.detach().mean(dim=0).cpu().tolist()],
        "cond_pos": [round(float(x), 4) for x in acc.detach().mean(dim=0).cpu().tolist()],
    }
    return total_loss, stats


def run_train(args) -> int:
    dev = args.device
    use_amp = (args.dtype == "bfloat16" and dev in ("mps", "cuda"))
    table_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    cfg = json.load(open(os.path.join(args.base_dir, "config.json")))
    # Keep master weights in float32 so small AdamW steps never underflow bfloat16 ULP; run forward under bf16 autocast.
    init_dir = args.init_from or args.base_dir
    model = DFlash2DraftModel(cfg).load_safetensors(os.path.join(init_dir, "model.safetensors"), dtype=torch.float32).to(device=dev, dtype=torch.float32)
    print(f"initialized weights from {init_dir}", flush=True)
    tok_emb, lm_head = load_target_tables(dev, dtype=table_dtype)
    mask_emb = tok_emb[model.mask_token_id]  # [H]

    if args.train_subset:
        pats = [s.strip() for s in args.train_subset.split(",") if s.strip()]
        n_tr = 0
        for name, p in model.named_parameters():
            keep = any(pat in name for pat in pats)
            p.requires_grad_(keep)
            if keep:
                n_tr += p.numel()
        print(f"trainable subset {pats}: {n_tr/1e6:.2f}M params", flush=True)
    else:
        print(f"training all {sum(p.numel() for p in model.parameters())/1e6:.2f}M params", flush=True)

    meta_dirs = [os.path.join(args.meta_root, d) for d in os.listdir(args.meta_root)
                 if d.startswith("corpus") and os.path.isdir(os.path.join(args.meta_root, d))]
    ds = DocDataset(args.corpus, args.feat_dir, args.topk_dir, meta_dirs,
                    reply_only=not args.all_positions, max_docs=args.max_docs)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    def lr_for_step(s: int) -> float:
        if args.warmup > 0 and s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_frac + 0.5 * (1.0 - args.min_lr_frac) * (1.0 + math.cos(math.pi * min(1.0, prog))))

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    hist = []
    B = model.block_size

    # Step 0 baseline measurement (no grad)
    with torch.no_grad():
        b_stats = []
        for _ in range(8):
            feats, ctx_pos, anchors, anchor_toks, prev_toks, tgt_toks, ti, tl = ds.sample_doc_batch(
                rng, args.anchors, B, args.max_ctx)
            M = len(anchors)
            blk_emb = mask_emb.view(1, 1, -1).expand(M, B, -1).clone()
            blk_emb[:, 0, :] = tok_emb[torch.from_numpy(anchor_toks).to(dev)]
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                h_f = model.forward_hidden(
                    torch.from_numpy(feats).to(dev, dtype=table_dtype),
                    torch.from_numpy(ctx_pos).to(dev),
                    torch.from_numpy(anchors).to(dev),
                    blk_emb,
                )
            _, st = compute_dflash2_loss(
                model, h_f, lm_head,
                torch.from_numpy(prev_toks).to(dev),
                torch.from_numpy(ti).to(dev),
                torch.from_numpy(tl).to(dev),
                args.selector_top_k, args.loss_mode, args.unary_kl_weight, args.gamma,
            )
            b_stats.append(st)
        print(f"step    0 (init): acc={np.mean([s['acc_mean'] for s in b_stats]):.4f} "
              f"mal={np.mean([s['exp_mal'] for s in b_stats]):.3f} "
              f"recall={np.mean([s['cand_recall'] for s in b_stats]):.4f} "
              f"u_kl={np.mean([s['unary_kl'] for s in b_stats]):.3f} "
              f"per_pos={[round(float(np.mean([s['per_pos'][i] for s in b_stats])), 3) for i in range(B-1)]}",
              flush=True)

    def ukl_for_step(s: int) -> float:
        if args.unary_kl_end < 0:
            return args.unary_kl_weight
        prog = s / max(1, args.steps)
        return args.unary_kl_end + 0.5 * (args.unary_kl_weight - args.unary_kl_end) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for step in range(1, args.steps + 1):
        cur_lr = lr_for_step(step - 1)
        cur_ukl = ukl_for_step(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_stats = []
        for _ in range(args.grad_accum):
            feats, ctx_pos, anchors, anchor_toks, prev_toks, tgt_toks, ti, tl = ds.sample_doc_batch(
                rng, args.anchors, B, args.max_ctx, proportional=not args.uniform_docs)
            M = len(anchors)
            blk_emb = mask_emb.view(1, 1, -1).expand(M, B, -1).clone()
            blk_emb[:, 0, :] = tok_emb[torch.from_numpy(anchor_toks).to(dev)]
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                h_f = model.forward_hidden(
                    torch.from_numpy(feats).to(dev, dtype=table_dtype),
                    torch.from_numpy(ctx_pos).to(dev),
                    torch.from_numpy(anchors).to(dev),
                    blk_emb,
                )
            loss, st = compute_dflash2_loss(
                model, h_f, lm_head,
                torch.from_numpy(prev_toks).to(dev),
                torch.from_numpy(ti).to(dev),
                torch.from_numpy(tl).to(dev),
                args.selector_top_k, args.loss_mode, cur_ukl, args.gamma,
            )
            (loss / args.grad_accum).backward()
            step_stats.append(st)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip)
        opt.step()

        avg = {
            "step": step,
            "lr": cur_lr,
            "loss": float(np.mean([s["loss"] for s in step_stats])),
            "acc_mean": float(np.mean([s["acc_mean"] for s in step_stats])),
            "exp_mal": float(np.mean([s["exp_mal"] for s in step_stats])),
            "cand_recall": float(np.mean([s["cand_recall"] for s in step_stats])),
            "unary_kl": float(np.mean([s["unary_kl"] for s in step_stats])),
            "per_pos": [round(float(np.mean([s["per_pos"][i] for s in step_stats])), 4) for i in range(B - 1)],
        }
        hist.append(avg)

        if step % args.log_every == 0 or step == 1:
            win = hist[-args.log_every:]
            mem_gb = torch.mps.current_allocated_memory() / 2**30 if dev == "mps" else 0.0
            print(f"step {step:4d}/{args.steps} lr={cur_lr:.2e} "
                  f"acc={np.mean([x['acc_mean'] for x in win]):.4f} "
                  f"mal={np.mean([x['exp_mal'] for x in win]):.3f} "
                  f"recall={np.mean([x['cand_recall'] for x in win]):.4f} "
                  f"u_kl={np.mean([x['unary_kl'] for x in win]):.3f} "
                  f"pos0..2={[round(float(np.mean([x['per_pos'][i] for x in win])), 3) for i in range(3)]} "
                  f"mem={mem_gb:.1f}G dt={time.time()-t0:.0f}s", flush=True)

        if args.save_every > 0 and step % args.save_every == 0:
            cdir = os.path.join(args.out, f"step{step:04d}")
            gguf_out = os.path.join(args.gguf_dir, f"{args.run_name}-step{step:04d}.gguf")
            export_gguf(
                model,
                cdir,
                gguf_out,
                args.selector_top_k,
                convert_script=args.convert_gguf_script,
                target_model_dir=args.target_tokenizer_dir,
            )

    cdir = os.path.join(args.out, "final")
    gguf_out = os.path.join(args.gguf_dir, f"{args.run_name}-final.gguf")
    export_gguf(
        model,
        cdir,
        gguf_out,
        args.selector_top_k,
        convert_script=args.convert_gguf_script,
        target_model_dir=args.target_tokenizer_dir,
    )
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--parity-dir", default=os.path.join(HERE, "parity"))
    ap.add_argument("--base-dir", default=os.environ.get("DFLASH2_BASE_DIR", os.path.join(HERE, "dflash2_base")))
    ap.add_argument("--init-from", default="")
    ap.add_argument("--uniform-docs", action="store_true")
    ap.add_argument("--unary-kl-end", type=float, default=-1.0)
    ap.add_argument("--corpus", default=os.environ.get("DFLASH2_CORPUS", os.path.join(HERE, "data", "corpus.jsonl")))
    ap.add_argument("--feat-dir", default=os.path.join(HERE, "feats-1m"))
    ap.add_argument("--topk-dir", default=os.environ.get("DFLASH2_TOPK_DIR", os.path.join(HERE, "data", "raw")))
    ap.add_argument("--meta-root", default=os.environ.get("DFLASH2_META_ROOT", os.path.join(HERE, "data")))
    ap.add_argument("--out", default=os.path.join(HERE, "runs/run1"))
    ap.add_argument("--gguf-dir", default=os.environ.get("DFLASH2_GGUF_DIR", os.path.join(HERE, "runs/gguf")))
    ap.add_argument("--convert-gguf-script", default=os.environ.get("LLAMA_CPP_CONVERT_GGUF", ""))
    ap.add_argument("--target-tokenizer-dir", default=os.environ.get("QWEN4_TOKENIZER_DIR", ""))
    ap.add_argument("--run-name", default="dflash2-OBL-r1")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--anchors", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--selector-top-k", type=int, default=16)
    ap.add_argument("--loss-mode", choices=["accept_mal", "accept_decay", "accept_flat"], default="accept_mal")
    ap.add_argument("--unary-kl-weight", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--train-subset", default="")
    ap.add_argument("--all-positions", action="store_true")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return run_parity(args) if args.parity else run_train(args)


if __name__ == "__main__":
    sys.exit(main())
