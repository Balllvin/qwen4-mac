#!/usr/bin/env python3
"""Extract 5-layer BS v2 features/top-128 logits and train DFlash2 on Colab CUDA A100."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_COLAB_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _COLAB_DIR.parent
_QAD_DIR = _PIPELINE_DIR / "qad"

for _p in (_COLAB_DIR, _QAD_DIR, _PIPELINE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cache_teacher_logits import (  # noqa: E402
    load_qwen4_bf16_teacher,
    load_qwen4_tokenizer,
    read_jsonl_any,
    resolve_context_limit,
    tokenize_chat_row,
    window_sequence,
)
from dflash2_model import DFlash2DraftModel  # noqa: E402
from train_dflash2 import compute_dflash2_loss  # noqa: E402


TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
TOPK_STORED = 128


def _resolve_layers_module(model: torch.nn.Module):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model"):
        inner = base.model.language_model if hasattr(base.model, "language_model") else base.model
        lm_head = base.lm_head
        return inner, inner.layers, inner.embed_tokens, lm_head
    raise RuntimeError("Could not resolve Qwen4 layers/lm_head from model")


def extract_features_and_topk(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    feat_dir = out_dir / "feats"
    topk_dir = out_dir / "topk"
    feat_dir.mkdir(parents=True, exist_ok=True)
    topk_dir.mkdir(parents=True, exist_ok=True)

    tok_dir = args.tokenizer_dir or args.model_dir
    tok = load_qwen4_tokenizer(tok_dir, args.chat_template)
    model, device = load_qwen4_bf16_teacher(args.model_dir, lora_dir=args.lora_dir, device="auto")
    model.eval()
    context_limit = resolve_context_limit(args.model_dir, device, args.max_seq_len)
    inner, layers, embed_tokens, lm_head = _resolve_layers_module(model)

    emb_path = out_dir / "target_tok_embd.npy"
    lm_path = out_dir / "target_lm_head.npy"
    if not emb_path.is_file():
        np.save(emb_path, embed_tokens.weight.detach().to(torch.float16).cpu().numpy())
    if not lm_path.is_file():
        np.save(lm_path, lm_head.weight.detach().to(torch.float16).cpu().numpy())
    print(f"[dflash2-extract] Saved target embeddings/lm_head to {out_dir} (ctx_limit={context_limit})", flush=True)

    captured: dict[int, np.ndarray] = {}
    hooks = []
    # Splash (`draftReadsNextMix=true` / `Qwen4ExpTarget.cpp:240`) captures the
    # mixed single-stream input to layer `lid + 1` (`out[0]`, `[B, T, 2048]`)
    # from `attn_hyper_connection`, not the post-layer 4-stream mean.
    for lid in TARGET_LAYER_IDS:
        if lid + 1 >= len(layers):
            raise RuntimeError(f"Target layer {lid + 1} out of range for model with {len(layers)} layers")
        ahc = getattr(layers[lid + 1], "attn_hyper_connection", None)
        if ahc is None:
            raise RuntimeError(f"Layer {lid + 1} missing attn_hyper_connection module")

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.ndim == 4:
                    mean_h = hs.float().mean(dim=2).to(torch.float16)
                elif hs.ndim == 3 and hs.shape[-1] == 2048:
                    mean_h = hs.to(torch.float16)
                else:
                    b, t, d_total = hs.shape
                    hc = max(1, d_total // 2048)
                    mean_h = hs.reshape(b, t, hc, 2048).float().mean(dim=2).to(torch.float16)
                captured[layer_idx] = mean_h[0].detach().cpu().numpy()
            return _hook
        hooks.append(ahc.register_forward_hook(_make_hook(lid)))

    rows: list[dict[str, Any]] = []
    for p in args.input:
        rows.extend(read_jsonl_any(Path(p)))
    if args.max_docs > 0:
        rows = rows[: args.max_docs]

    corpus_path = out_dir / "corpus.jsonl"
    corpus_rows: list[dict[str, Any]] = []
    t0 = time.time()
    n_written = 0
    oom_floor = context_limit + 1
    stop_early = False

    def _flush_corpus() -> None:
        tmp = corpus_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for cr in corpus_rows:
                fh.write(json.dumps(cr) + "\n")
        tmp.replace(corpus_path)

    try:
        for r_idx, row in enumerate(rows):
            if stop_early:
                break
            try:
                ids, mask, _eff = tokenize_chat_row(row, tok)
            except Exception:
                continue
            if not any(mask):
                continue
            cur_lim = min(context_limit, max(2048, oom_floor - 1024))
            w_list = window_sequence(ids, mask, context_limit=cur_lim)
            indexed_w = list(enumerate(w_list))
            if args.max_windows_per_row > 0 and len(indexed_w) > args.max_windows_per_row:
                if args.max_windows_per_row == 1:
                    indexed_w = [indexed_w[-1]]
                else:
                    picks = sorted(set(
                        int(round(i * (len(indexed_w) - 1) / (args.max_windows_per_row - 1)))
                        for i in range(args.max_windows_per_row)
                    ))
                    indexed_w = [indexed_w[p] for p in picks]

            for w_idx, (w_ids, w_mask) in indexed_w:
                if len(w_ids) >= oom_floor:
                    continue
                first_asst = next((i for i, m in enumerate(w_mask) if m), 1)
                if len(w_ids) - first_asst < 16:
                    continue
                did = f"doc_{r_idx:05d}_w{w_idx}"
                fpath = feat_dir / f"{did}.dflash.f16"
                ti_path = topk_dir / f"{did}.topk.i32"
                tl_path = topk_dir / f"{did}.topk.f32"
                if args.resume and fpath.is_file() and ti_path.is_file() and tl_path.is_file():
                    corpus_rows.append({"id": did, "tokens": w_ids, "n_prompt": int(first_asst)})
                    n_written += 1
                    if args.max_windows > 0 and n_written >= args.max_windows:
                        print(f"[dflash2-extract] Reached --max-windows {args.max_windows}; stopping early", flush=True)
                        stop_early = True
                        break
                    continue

                if args.max_windows > 0 and n_written >= args.max_windows:
                    print(f"[dflash2-extract] Reached --max-windows {args.max_windows}; stopping early", flush=True)
                    stop_early = True
                    break
                free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
                if free_gb < args.min_free_gb:
                    print(f"[dflash2-extract] Free disk {free_gb:.2f} GiB < {args.min_free_gb:.2f} GiB; stopping cleanly", flush=True)
                    stop_early = True
                    break

                captured.clear()
                inp_t = torch.tensor(w_ids, dtype=torch.long, device=device).unsqueeze(0)
                try:
                    with torch.no_grad():
                        out = inner(input_ids=inp_t, use_cache=False)
                        last_h = out.last_hidden_state[0]  # [T, 2048]
                        del out
                        T = last_h.shape[0]
                        ti_arr = np.empty((T, TOPK_STORED), dtype=np.int32)
                        tl_arr = np.empty((T, TOPK_STORED), dtype=np.float32)
                        cs = max(64, int(args.token_chunk_size))
                        for s0 in range(0, T, cs):
                            s1 = min(T, s0 + cs)
                            lg = lm_head(last_h[s0:s1])
                            vals, idxs = torch.topk(lg.float(), TOPK_STORED, dim=-1)
                            ti_arr[s0:s1] = idxs.cpu().numpy().astype(np.int32)
                            tl_arr[s0:s1] = vals.cpu().numpy().astype(np.float32)
                            del lg, vals, idxs
                        del last_h
                except torch.OutOfMemoryError:
                    oom_floor = min(oom_floor, len(w_ids))
                    captured.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"[dflash2-extract] OOM at len={len(w_ids)}; skipping >= {oom_floor}", flush=True)
                    continue
                finally:
                    del inp_t

                if len(captured) != len(TARGET_LAYER_IDS):
                    raise RuntimeError(f"Expected {len(TARGET_LAYER_IDS)} hook captures, got {len(captured)}")
                feats = np.concatenate([captured[lid] for lid in TARGET_LAYER_IDS], axis=-1).astype(np.float16)
                captured.clear()
                feats.tofile(fpath)
                ti_arr.tofile(ti_path)
                tl_arr.tofile(tl_path)
                corpus_rows.append({"id": did, "tokens": w_ids, "n_prompt": int(first_asst)})
                n_written += 1
                if n_written % 25 == 0:
                    _flush_corpus()
                    print(f"[dflash2-extract] wrote {n_written} docs ({r_idx+1}/{len(rows)} rows) in {time.time()-t0:.1f}s", flush=True)
                if args.max_windows > 0 and n_written >= args.max_windows:
                    print(f"[dflash2-extract] Reached --max-windows {args.max_windows}; stopping early", flush=True)
                    stop_early = True
                    break
    finally:
        for h in hooks:
            h.remove()
        _flush_corpus()

    print(f"[dflash2-extract] DONE docs={n_written} corpus={corpus_path} elapsed_s={time.time()-t0:.1f}", flush=True)
    return 0


class ExtractedDataset:
    def __init__(self, corpus_path: Path, feat_dir: Path, topk_dir: Path, *, max_docs: int = 0):
        self.docs: list[dict[str, Any]] = []
        n_feat = len(TARGET_LAYER_IDS) * 2048
        with corpus_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                did = d["id"]
                fp = feat_dir / f"{did}.dflash.f16"
                ti_p = topk_dir / f"{did}.topk.i32"
                tl_p = topk_dir / f"{did}.topk.f32"
                if not (fp.is_file() and ti_p.is_file() and tl_p.is_file()):
                    continue
                toks = np.asarray(d["tokens"], dtype=np.int64)
                n = len(toks)
                rb = max(1, int(d.get("n_prompt", 1)) - 1)
                if n - rb < 16 or fp.stat().st_size != n * n_feat * 2:
                    continue
                self.docs.append({"id": did, "tokens": toks, "n": n, "reply_beg": rb, "fp": str(fp), "ti": str(ti_p), "tl": str(tl_p)})
                if max_docs > 0 and len(self.docs) >= max_docs:
                    break
        assert self.docs, f"No valid extracted docs found in {corpus_path}"
        rep_lens = np.array([max(1, d["n"] - d["reply_beg"]) for d in self.docs], dtype=np.float64)
        self.doc_probs = rep_lens / rep_lens.sum()
        print(f"[dflash2-train] loaded {len(self.docs)} docs ({int(rep_lens.sum()):,} draftable tokens)", flush=True)

    def sample_doc_batch(self, rng: np.random.Generator, n_anchors: int, block_size: int, max_ctx: int):
        idx = int(rng.choice(len(self.docs), p=self.doc_probs))
        d = self.docs[idx]
        n = d["n"]
        rb = min(d["reply_beg"], max(1, n - block_size - 16))
        if n > max_ctx:
            win_end = min(n, max(rb + 256, int(rng.integers(max(rb + 32, 1), n + 1))))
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
        n_feat = len(TARGET_LAYER_IDS) * 2048
        feats_mm = np.memmap(d["fp"], dtype=np.float16, mode="r").reshape(n, n_feat)
        ti_mm = np.memmap(d["ti"], dtype=np.int32, mode="r").reshape(n, TOPK_STORED)
        tl_mm = np.memmap(d["tl"], dtype=np.float32, mode="r").reshape(n, TOPK_STORED)

        ctx_end = int(anchors[-1])
        feats = np.array(feats_mm[win_beg:ctx_end], dtype=np.float16)
        ctx_pos = np.arange(win_beg, ctx_end, dtype=np.int64)
        offs = np.arange(block_size - 1, dtype=np.int64)[None, :]
        idx_teacher = anchors[:, None] + offs
        return (
            feats,
            ctx_pos,
            anchors,
            d["tokens"][anchors],
            d["tokens"][idx_teacher],
            np.array(ti_mm[idx_teacher], dtype=np.int64),
            np.array(tl_mm[idx_teacher], dtype=np.float32),
        )


def train_dflash2_cuda(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (dev == "cuda")
    table_dtype = torch.bfloat16 if use_amp else torch.float32

    cfg = json.loads((Path(args.base_dir) / "config.json").read_text(encoding="utf-8"))
    model = DFlash2DraftModel(cfg).load_safetensors(str(Path(args.base_dir) / "model.safetensors"), dtype=torch.float32).to(device=dev, dtype=torch.float32)
    tok_emb = torch.from_numpy(np.load(data_dir / "target_tok_embd.npy")).to(device=dev, dtype=table_dtype)
    lm_head = torch.from_numpy(np.load(data_dir / "target_lm_head.npy")).to(device=dev, dtype=table_dtype)
    mask_emb = tok_emb[model.mask_token_id]

    ds = ExtractedDataset(data_dir / "corpus.jsonl", data_dir / "feats", data_dir / "topk", max_docs=args.max_docs)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (p.ndim == 1 or "norm" in name) else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    rng = np.random.default_rng(args.seed)
    B = model.block_size
    hist = []
    t0 = time.time()

    def lr_for_step(s: int) -> float:
        if args.warmup > 0 and s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    for step in range(1, args.steps + 1):
        cur_lr = lr_for_step(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_stats = []
        for _ in range(args.grad_accum):
            feats, ctx_pos, anchors, anchor_toks, prev_toks, ti, tl = ds.sample_doc_batch(rng, args.anchors, B, args.max_ctx)
            M = len(anchors)
            blk_emb = mask_emb.view(1, 1, -1).expand(M, B, -1).clone()
            blk_emb[:, 0, :] = tok_emb[torch.from_numpy(anchor_toks).to(dev)]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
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
                args.selector_top_k, args.loss_mode, args.unary_kl_weight, args.gamma,
            )
            (loss / args.grad_accum).backward()
            step_stats.append(st)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        avg = {
            "step": step,
            "lr": cur_lr,
            "loss": float(np.mean([s["loss"] for s in step_stats])),
            "acc_mean": float(np.mean([s["acc_mean"] for s in step_stats])),
            "exp_mal": float(np.mean([s["exp_mal"] for s in step_stats])),
            "cand_recall": float(np.mean([s["cand_recall"] for s in step_stats])),
        }
        hist.append(avg)
        if step % args.log_every == 0 or step == 1:
            print(
                f"step {step:4d}/{args.steps} lr={cur_lr:.2e} loss={avg['loss']:.4f} "
                f"acc={avg['acc_mean']:.4f} mal={avg['exp_mal']:.3f} recall={avg['cand_recall']:.4f} "
                f"dt={time.time()-t0:.0f}s",
                flush=True,
            )

    final_dir = out_dir / "final"
    model.save_safetensors(str(final_dir), selector_top_k=args.selector_top_k)
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    print(f"[dflash2-train] Saved final safetensors -> {final_dir}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("extract", "train"), required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("/content/models/qwen4_exp"))
    ap.add_argument("--lora-dir", default=None)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--input", type=Path, action="append", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=Path("/content/models/dflash2_base"))
    ap.add_argument("--max-seq-len", type=int, default=0)
    ap.add_argument("--token-chunk-size", type=int, default=512)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-windows", type=int, default=320)
    ap.add_argument("--max-windows-per-row", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--anchors", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--selector-top-k", type=int, default=16)
    ap.add_argument("--loss-mode", choices=("accept_mal", "accept_decay", "accept_flat"), default="accept_mal")
    ap.add_argument("--unary-kl-weight", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "extract":
        assert args.input, "--input required for --mode extract"
        return extract_features_and_topk(args)
    return train_dflash2_cuda(args)


if __name__ == "__main__":
    raise SystemExit(main())
