#!/usr/bin/env python3
"""Colab GRPO LoRA Trainer for OBLITERATUS/Qwen4-35B-A3B-OBLITERATED (qwen4_exp).

Key properties:
  - Keeps frozen 38 GiB n-gram embedding table off GPU VRAM (`device_map` CPU placement).
  - Targets only `q_proj, k_proj, v_proj, o_proj` on the 10 indexed_attention layers
    (`r=32, lora_alpha=64.0, lora_dropout=0.0`), leaving experts, DeltaNet, MTP, vision frozen.
  - Supports `--quant-experts nf4|none` if GPU VRAM < 96 GB (e.g., 80 GB H100/A100).
  - Computes in-place `ref_logprobs` via `model.disable_adapter()` (zero extra model copy!).
  - Uses chunked cross-entropy log-probs (`chunk_size=1024`) to prevent `[T, V]` OOMs.
  - Trains with DAPO asymmetric clipping (`0.2/0.28`), k3 KL (`beta=0.01`), Dr. GRPO
    advantages from `BSD-1.0-Flash`-shaped shards, and LoRA+ (`lr_B = 4 * lr_A`).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
_QAD_DIR = SCRIPT_DIR.parent / "qad"
for _p in (SCRIPT_DIR, _QAD_DIR, SCRIPT_DIR.parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen4_physics import compute_physical_context_limit  # noqa: E402


def _read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def chunked_token_logprobs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Memory-efficient exact log softmax(h @ w.T)[target] without [T, V] allocation."""
    # Hidden is [N, H], lm_head_weight is [V, H], targets is [N]
    n = hidden.shape[0]
    if n == 0:
        return hidden.new_zeros((0,), dtype=torch.float32)
    out_chunks: list[torch.Tensor] = []
    w_t = lm_head_weight.t()
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        hc = hidden[s:e]
        if hc.dtype != w_t.dtype:
            hc = hc.to(w_t.dtype)
        logits = (hc @ w_t).float()
        tc = targets[s:e]
        log_z = torch.logsumexp(logits, dim=-1)
        t_logits = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
        out_chunks.append(t_logits - log_z)
    return torch.cat(out_chunks, dim=0)


def build_lora_plus_optimizer(model: nn.Module, lr: float, lora_plus_ratio: float = 4.0) -> torch.optim.Optimizer:
    a_params, b_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_B" in name:
            b_params.append(p)
        else:
            a_params.append(p)
    groups = []
    if a_params:
        groups.append({"params": a_params, "lr": lr})
    if b_params:
        groups.append({"params": b_params, "lr": lr * lora_plus_ratio})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)


def _attach_cpu_embedding_bridge(table: nn.Embedding) -> None:
    """Bridge CUDA input_ids to CPU ngram_embedding and move output back to the input's device."""
    if getattr(table, "_q4_cpu_bridge_attached", False):
        return

    def _pre_hook(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if not args:
            return args
        x = args[0]
        if isinstance(x, torch.Tensor) and x.device.type != "cpu":
            mod._q4_last_in_device = x.device
            return (x.to("cpu"), *args[1:])
        mod._q4_last_in_device = None
        return args

    def _post_hook(mod: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        dev = getattr(mod, "_q4_last_in_device", None)
        if dev is not None and isinstance(output, torch.Tensor) and output.device != dev:
            return output.to(dev)
        return output

    table.register_forward_pre_hook(_pre_hook)
    table.register_forward_hook(_post_hook)
    table._q4_cpu_bridge_attached = True


def _move_non_ngram_to_cuda(model: nn.Module) -> None:
    """Keep frozen 38 GiB `ngram_embedding` tables and `visual` on CPU; move active text compute to CUDA."""
    cpu_param_ids: set[int] = set()
    cpu_buf_ids: set[int] = set()
    moved_cpu = 0
    for name, module in model.named_modules():
        table = getattr(module, "ngram_embedding", None)
        if isinstance(table, torch.nn.Embedding):
            if table.weight.device.type != "cpu":
                table.to("cpu")
            _attach_cpu_embedding_bridge(table)
            for p in table.parameters():
                cpu_param_ids.add(id(p))
            for b in table.buffers():
                cpu_buf_ids.add(id(b))
            moved_cpu += table.weight.numel() * table.weight.element_size()
        if "ngram_embedding" in name or name == "visual" or name.endswith(".visual") or ".visual." in name:
            module.to("cpu")
            for p in module.parameters():
                cpu_param_ids.add(id(p))
            for b in module.buffers():
                cpu_buf_ids.add(id(b))

    for pname, p in model.named_parameters():
        if id(p) not in cpu_param_ids and "ngram_embedding" not in pname and ".visual." not in pname and p.device.type != "cuda":
            p.data = p.data.to("cuda:0")
    for bname, b in model.named_buffers():
        if id(b) not in cpu_buf_ids and "ngram_embedding" not in bname and ".visual." not in bname and b.device.type != "cuda":
            b.data = b.data.to("cuda:0")
    torch.cuda.empty_cache()
    print(f"[ngram-on-cpu] Kept {moved_cpu / 2**30:.1f} GiB ngram_embedding (+ visual) on CPU; rest on CUDA", flush=True)


def _from_pretrained_qwen4(model_dir: Path, **kwargs: Any) -> Any:
    try:
        return AutoModelForImageTextToText.from_pretrained(str(model_dir), **kwargs)
    except Exception:
        return AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)


def _quantize_3d_param_fp8_chunked(tensor: torch.Tensor, *, chunk_experts: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    from train_qad_fp8 import E4M3_MAX, FP8_SCALE_MIN

    n_exp, out_dim, _ = tensor.shape
    codes = torch.empty(tensor.shape, dtype=torch.float8_e4m3fn, device="cpu")
    scales = torch.empty((n_exp, out_dim, 1), dtype=torch.float32, device="cpu")
    with torch.no_grad():
        for e0 in range(0, n_exp, chunk_experts):
            e1 = min(n_exp, e0 + chunk_experts)
            w = tensor[e0:e1].detach().float()
            peak = w.abs().amax(dim=-1, keepdim=True)
            s = torch.where(peak > 0, (peak / E4M3_MAX).clamp(min=FP8_SCALE_MIN), torch.ones_like(peak))
            codes[e0:e1] = (w / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            scales[e0:e1] = s
    return codes, scales


def _quantize_frozen_experts_fp8_(model: nn.Module) -> int:
    from train_qad_fp8 import FP8Experts

    replaced = 0
    for _name, mod in list(model.named_modules()):
        old_exp = getattr(mod, "experts", None)
        if old_exp is None or isinstance(old_exp, FP8Experts):
            continue
        gu = getattr(old_exp, "gate_up_proj", None)
        dn = getattr(old_exp, "down_proj", None)
        if gu is None or dn is None or gu.ndim != 3 or dn.ndim != 3:
            continue
        gu_c, gu_s = _quantize_3d_param_fp8_chunked(gu)
        dn_c, dn_s = _quantize_3d_param_fp8_chunked(dn)
        mod.experts = FP8Experts(
            "packed",
            act_fn=old_exp.act_fn,
            gu_scale=gu_s,
            dn_scale=dn_s,
            gu_fp8=gu_c,
            dn_fp8=dn_c,
        )
        del old_exp
        replaced += 1
    gc.collect()
    print(f"[trainer] Quantized {replaced} 3D MoE expert modules to packed FP8 (E4M3)", flush=True)
    return replaced


def load_qwen4_policy(
    model_dir: Path,
    *,
    adapter_dir: Path | None = None,
    quant_experts: str = "auto",
    lora_r: int = 32,
    lora_alpha: float = 64.0,
) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    free_b, total_b = torch.cuda.mem_get_info(0)
    use_fp8_experts = (quant_experts in ("fp8", "nf4")) or (quant_experts == "auto" and total_b < 90 * (1024**3))

    base = _from_pretrained_qwen4(
        model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if use_fp8_experts:
        print("[trainer] Using packed FP8 (E4M3) on frozen 3D MoE experts (keeping attention/LoRA/ngram safe)", flush=True)
        _quantize_frozen_experts_fp8_(base)

    for p in base.parameters():
        p.requires_grad_(False)

    try:
        import cache_teacher_logits as ctl
        ctl.place_ngram_and_visual_on_cpu(base, "cuda:0")
    except Exception:
        _move_non_ngram_to_cuda(base)

    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
        print(f"[trainer] Resumed LoRA from {adapter_dir}", flush=True)
    else:
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base, lcfg)
    model.print_trainable_parameters()
    return model, tok


def _get_backbone_and_lm_head(model: Any) -> tuple[Any, torch.Tensor]:
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(unwrapped, "model") and hasattr(unwrapped, "lm_head"):
        # Handle multimodal wrapper (model.language_model + lm_head)
        inner = unwrapped.model.language_model if hasattr(unwrapped.model, "language_model") else unwrapped.model
        return inner, unwrapped.lm_head.weight
    raise RuntimeError("Could not locate backbone and lm_head")


def _run_turn_backward(
    model: Any,
    base_unwrapped: Any,
    lm_head_w: torch.Tensor,
    s: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[float, float, int]:
    pids, gids, old_lps = s["prompt_ids"], s["gen_ids"], s["old_logprobs"]
    full_ids = torch.tensor([pids + gids], dtype=torch.long, device="cuda:0")
    targets = torch.tensor(gids, dtype=torch.long, device="cuda:0")
    old_lp_t = torch.tensor(old_lps, dtype=torch.float32, device="cuda:0")
    adv_t = torch.full((len(gids),), float(s["advantage"]), dtype=torch.float32, device="cuda:0")

    sl_start = len(pids) - 1
    sl_end = sl_start + len(gids)
    backbone = base_unwrapped.model.language_model if hasattr(base_unwrapped.model, "language_model") else base_unwrapped.model

    # 1. Reference logprobs with adapter disabled (free ref tensors before policy forward)
    with torch.no_grad(), model.disable_adapter():
        ref_out = backbone(input_ids=full_ids, use_cache=False)
        ref_h = ref_out.last_hidden_state[0, sl_start:sl_end, :]
        ref_lp_t = chunked_token_logprobs(ref_h, lm_head_w, targets, chunk_size=512).detach()
        del ref_out, ref_h

    # 2. Current policy forward with gradients
    pol_out = backbone(input_ids=full_ids, use_cache=False)
    pol_h = pol_out.last_hidden_state[0, sl_start:sl_end, :]
    del pol_out
    pol_lp_t = chunked_token_logprobs(pol_h, lm_head_w, targets, chunk_size=512)

    ratio = torch.exp(pol_lp_t - old_lp_t)
    s1 = ratio * adv_t
    s2 = torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_t
    pg = -torch.minimum(s1, s2)
    diff = ref_lp_t - pol_lp_t
    kl = torch.exp(diff) - diff - 1.0
    tok_loss = (pg + args.kl_beta * ratio.detach() * kl).sum() / args.norm_tokens
    (tok_loss / args.grad_accum).backward()

    pg_val = float(pg.sum().detach())
    kl_val = float((ratio.detach() * kl).sum().detach())
    return pg_val, kl_val, len(gids)


def train_on_shard(args: argparse.Namespace) -> int:
    rows = _read_jsonl_any(args.shard_jsonl)
    # Flatten turns that have valid prompt_ids, gen_ids, and non-zero advantage
    samples: list[dict[str, Any]] = []
    for ep in rows:
        adv = float(ep.get("advantage") or 0.0)
        if abs(adv) < 1e-6:
            continue
        for turn in ep.get("turns") or []:
            pids = [int(x) for x in (turn.get("prompt_ids") or [])]
            gids = [int(x) for x in (turn.get("gen_ids") or [])]
            lps = [float(x) for x in (turn.get("sampler_logprobs") or [])]
            if not pids or not gids or len(lps) != len(gids):
                continue
            samples.append({"prompt_ids": pids, "gen_ids": gids, "old_logprobs": lps, "advantage": adv})

    if not samples:
        print("[trainer] Zero trainable samples in shard; skipping update.", flush=True)
        return 0

    random.Random(int(args.seed)).shuffle(samples)

    model, _ = load_qwen4_policy(
        args.model_dir,
        adapter_dir=args.resume_adapter,
        quant_experts=args.quant_experts,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    opt = build_lora_plus_optimizer(model, lr=args.lr, lora_plus_ratio=args.lora_plus_ratio)

    _, lm_head_w = _get_backbone_and_lm_head(model)
    base_unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model

    free_b, _ = torch.cuda.mem_get_info(0)
    phys_ctx = compute_physical_context_limit(args.model_dir, free_b, batch_size=1)
    print(f"[trainer] Training on {len(samples)} shuffled turns (phys_ctx={phys_ctx}, grad_accum={args.grad_accum})", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    accum = 0
    oom_skips = 0
    observed_oom_len: int | None = None
    metrics_acc = {"pg": 0.0, "kl": 0.0, "toks": 0}

    for idx, s in enumerate(samples):
        total_len = len(s["prompt_ids"]) + len(s["gen_ids"])
        if total_len > phys_ctx or (observed_oom_len is not None and total_len >= observed_oom_len):
            continue

        try:
            pg_val, kl_val, n_toks = _run_turn_backward(model, base_unwrapped, lm_head_w, s, args)
            metrics_acc["pg"] += pg_val
            metrics_acc["kl"] += kl_val
            metrics_acc["toks"] += n_toks
            accum += 1
        except torch.cuda.OutOfMemoryError as exc:
            exc.__traceback__ = None
            oom_skips += 1
            if observed_oom_len is None or total_len < observed_oom_len:
                observed_oom_len = total_len
            print(f"[trainer] OOM on turn idx={idx} len={total_len} (skip #{oom_skips}, oom_floor={observed_oom_len})", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            continue

        if total_len > 12000:
            torch.cuda.empty_cache()

        if accum >= args.grad_accum or (idx == len(samples) - 1 and accum > 0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            accum = 0
            print(
                f"[trainer] step={step} pg={metrics_acc['pg']/max(1,metrics_acc['toks']):.5f} "
                f"kl={metrics_acc['kl']/max(1,metrics_acc['toks']):.5f} toks={metrics_acc['toks']} oom_skips={oom_skips}",
                flush=True,
            )
            metrics_acc = {"pg": 0.0, "kl": 0.0, "toks": 0}
            if args.save_every > 0 and step % args.save_every == 0:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(args.out_dir))
                print(f"[trainer] Checkpoint saved to {args.out_dir} at step {step}", flush=True)
            if step >= args.max_steps:
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    print(f"[trainer] Saved PEFT adapter to {args.out_dir} after {step} optimizer steps", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--shard-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume-adapter", type=Path, default=None)
    ap.add_argument("--quant-experts", choices=("auto", "fp8", "nf4", "none"), default="auto")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-plus-ratio", type=float, default=4.0)
    ap.add_argument("--eps-low", type=float, default=0.2)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--kl-beta", type=float, default=0.01)
    ap.add_argument("--norm-tokens", type=float, default=4096.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return train_on_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
