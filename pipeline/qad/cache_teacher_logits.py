#!/usr/bin/env python3
"""Cache sparse top-K BF16 teacher logits (+ lumped tail logprob) for Qwen4-35B-A3B QAD.

Loads the BF16 `qwen4_exp` model (with optional `--lora-dir` merged in-memory for
bscode splash caching), keeping `ngram_embedding` and `visual` on CPU and active
layers on CUDA. Tokenizes multi-turn chat trajectories with `chat_template-base.jinja`
(`enable_thinking=True`, `reasoning_effort` `high`/`low`, dict-normalized
`tool_calls[].function.arguments`), respects physics-only context limits
(`compute_physical_context_limit`, `max_seq_len=0`), and writes compact `.pt`
shards containing:
  - `input_ids` (`int32`, `[T]`)
  - `loss_mask` (`bool`, `[T]`, aligned with `assistant_masks`)
  - `topk_ids` (`int32`, `[N_scored, K]`)
  - `topk_logprobs` (`float16`, `[N_scored, K]`)
  - `tail_logprob` (`float16`, `[N_scored]`)
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import os

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent

for _p in (_QAD_DIR, _PIPELINE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen4_physics import compute_physical_context_limit  # noqa: E402

_ENV_TEMPLATE = os.environ.get("QWEN4_CHAT_TEMPLATE", "").strip()
DEFAULT_CHAT_TEMPLATE: Path | None = Path(_ENV_TEMPLATE) if _ENV_TEMPLATE else None


def read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def normalize_messages_for_jinja(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat messages so Qwen4 Jinja `apply_chat_template` always receives dict tool args."""
    norm: list[dict[str, Any]] = []
    for m in messages:
        m2 = dict(m)
        tcs = m2.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            new_tcs = []
            for tc in tcs:
                if not isinstance(tc, Mapping):
                    continue
                tc2 = dict(tc)
                fn = tc2.get("function")
                if isinstance(fn, Mapping):
                    fn2 = dict(fn)
                    args = fn2.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            fn2["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                fn2["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn2["arguments"] = {"_raw": args}
                    elif args is None:
                        fn2["arguments"] = {}
                    tc2["function"] = fn2
                new_tcs.append(tc2)
            m2["tool_calls"] = new_tcs
        norm.append(m2)
    return norm


def load_qwen4_tokenizer(tokenizer_dir: Path, chat_template_path: Path | None = None) -> Any:
    """Load Qwen4 fast tokenizer and apply `chat_template-base.jinja` when present."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tok_compat = tokenizer_dir / "tokenizer-compat"
    if tok_compat.is_dir() and (tok_compat / "tokenizer.json").is_file() and not (tokenizer_dir / "tokenizer.json").is_file():
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_compat / "tokenizer.json"))
    else:
        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    candidates = [
        chat_template_path,
        tokenizer_dir / "chat_template-base.jinja",
        tokenizer_dir / "chat_template.jinja",
        DEFAULT_CHAT_TEMPLATE,
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            tok.chat_template = cand.read_text(encoding="utf-8")
            break
    return tok


def resolve_reasoning_effort(row: Mapping[str, Any], default: str = "high") -> str:
    """Extract valid `reasoning_effort` (`high`/`low`/`xhigh`) while keeping thinking enabled."""
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    eff = str(row.get("reasoning_effort") or meta.get("reasoning_effort") or default).strip().lower()
    if eff not in ("high", "low", "xhigh"):
        return default
    return eff


def tokenize_chat_row(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    default_effort: str = "high",
) -> tuple[list[int], list[int], str]:
    """Tokenize a chat or pre-tokenized row into `(input_ids, loss_mask, reasoning_effort)`."""
    effort = resolve_reasoning_effort(row, default=default_effort)
    if "input_ids" in row and "loss_mask" in row:
        ids = [int(x) for x in row["input_ids"]]
        mask = [int(bool(x)) for x in row["loss_mask"]]
        if len(ids) != len(mask):
            raise ValueError(f"Row {row.get('id')}: input_ids len {len(ids)} != loss_mask len {len(mask)}")
        return ids, mask, effort

    messages = row.get("messages")
    if not isinstance(messages, Sequence) or not messages:
        raise ValueError(f"Row {row.get('id')}: missing non-empty 'messages'")

    norm_msgs = normalize_messages_for_jinja(messages)
    tools = row.get("tools") or None
    out = tokenizer.apply_chat_template(
        norm_msgs,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
        enable_thinking=True,
        reasoning_effort=effort,
    )
    ids = [int(x) for x in out["input_ids"]]
    mask = [int(bool(x)) for x in out["assistant_masks"]]
    return ids, mask, effort


def window_sequence(
    input_ids: Sequence[int],
    loss_mask: Sequence[int],
    context_limit: int,
    *,
    prefix_keep: int = 512,
    stride_overlap: int = 1024,
) -> list[tuple[list[int], list[int]]]:
    """Keep full sequence if <= `context_limit`; otherwise emit prefix-preserving non-overlapping-score windows."""
    n = len(input_ids)
    if n <= context_limit or context_limit <= 0:
        return [(list(input_ids), list(loss_mask))]

    ids = list(input_ids)
    mask = list(loss_mask)
    windows: list[tuple[list[int], list[int]]] = []

    windows.append((ids[:context_limit], mask[:context_limit]))
    scored_end = context_limit

    prefix_len = min(prefix_keep, max(64, context_limit // 4), scored_end)
    tail_budget = context_limit - prefix_len
    if tail_budget <= 0:
        raise ValueError(f"context_limit={context_limit} too small for prefix_len={prefix_len}")
    overlap = min(stride_overlap, tail_budget // 4)

    prefix_ids = ids[:prefix_len]
    prefix_mask = [0] * prefix_len

    while scored_end < n:
        tail_start = max(prefix_len, scored_end - overlap)
        tail_end = min(n, tail_start + tail_budget)
        if tail_end <= scored_end:
            tail_start = scored_end
            tail_end = min(n, tail_start + tail_budget)

        tail_ids = ids[tail_start:tail_end]
        tail_mask = [
            mask[pos] if pos >= scored_end else 0
            for pos in range(tail_start, tail_end)
        ]
        if any(tail_mask[1:]):
            windows.append((prefix_ids + tail_ids, prefix_mask + tail_mask))
        scored_end = tail_end

    return windows


def _attach_cpu_embedding_bridge(table: nn.Embedding) -> None:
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


def place_ngram_and_visual_on_cpu(model: nn.Module, target_device: torch.device | str) -> dict[str, float]:
    """Keep `ngram_embedding` and `visual` on CPU with bridge hooks; move remaining tensors to `target_device`."""
    dev = torch.device(target_device)
    cpu_param_ids: set[int] = set()
    cpu_buf_ids: set[int] = set()
    ngram_param_ids: set[int] = set()
    visual_param_ids: set[int] = set()

    for name, module in model.named_modules():
        table = getattr(module, "ngram_embedding", None)
        if isinstance(table, nn.Embedding):
            if table.weight.device.type != "cpu":
                table.to("cpu")
            _attach_cpu_embedding_bridge(table)
            for p in table.parameters():
                cpu_param_ids.add(id(p))
                ngram_param_ids.add(id(p))
            for b in table.buffers():
                cpu_buf_ids.add(id(b))
        is_ngram_mod = "ngram_embedding" in name or name.endswith(".ngram_embedding")
        is_visual_mod = (
            name == "visual"
            or name.endswith(".visual")
            or ".visual." in name
            or name.startswith("visual.")
        )
        if is_ngram_mod or is_visual_mod:
            if any(p.device.type != "cpu" for p in module.parameters()) or any(b.device.type != "cpu" for b in module.buffers()):
                module.to("cpu")
            for p in module.parameters():
                cpu_param_ids.add(id(p))
                if is_ngram_mod:
                    ngram_param_ids.add(id(p))
                if is_visual_mod:
                    visual_param_ids.add(id(p))
            for b in module.buffers():
                cpu_buf_ids.add(id(b))

    ngram_bytes = 0
    visual_bytes = 0
    gpu_bytes = 0
    for pname, p in model.named_parameters():
        nbytes = p.numel() * p.element_size()
        if id(p) in ngram_param_ids or "ngram_embedding" in pname:
            if p.device.type != "cpu":
                p.data = p.data.to("cpu")
            ngram_bytes += nbytes
        elif id(p) in visual_param_ids or pname == "visual" or pname.startswith("visual.") or ".visual." in pname:
            if p.device.type != "cpu":
                p.data = p.data.to("cpu")
            visual_bytes += nbytes
        elif id(p) not in cpu_param_ids:
            if dev.type == "cuda" and p.device != dev:
                p.data = p.data.to(dev)
            gpu_bytes += nbytes
        else:
            if p.device.type != "cpu":
                p.data = p.data.to("cpu")
            ngram_bytes += nbytes

    gpu_buf_bytes = 0
    for bname, b in model.named_buffers():
        is_cpu_buf = (
            id(b) in cpu_buf_ids
            or "ngram_embedding" in bname
            or bname.startswith("visual.")
            or ".visual." in bname
        )
        if not is_cpu_buf:
            if dev.type == "cuda" and b.device != dev:
                b.data = b.data.to(dev)
            gpu_buf_bytes += b.numel() * b.element_size()

    res: dict[str, float] = {
        "ngram_cpu_gib": ngram_bytes / (2**30),
        "visual_cpu_gib": visual_bytes / (2**30),
        "gpu_weights_gib": gpu_bytes / (2**30),
        "gpu_buffers_gib": gpu_buf_bytes / (2**30),
    }
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_gib = torch.cuda.memory_allocated() / (2**30)
        free_gib = free_b / (2**30)
        total_gib = total_b / (2**30)
        res["alloc_gib"] = alloc_gib
        res["free_gib"] = free_gib
        print(
            f"[place] gpu_weights={gpu_bytes / 2**30:.2f}GiB gpu_buffers={gpu_buf_bytes / 2**30:.2f}GiB "
            f"alloc_gib={alloc_gib:.2f} free_gib={free_gib:.2f}/{total_gib:.2f} "
            f"cpu_ngram={ngram_bytes / 2**30:.2f}GiB cpu_visual={visual_bytes / 2**30:.2f}GiB",
            flush=True,
        )
    return res


def get_backbone_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return `(text_backbone, lm_head)` for `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM`, or toy models."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(unwrapped, "model") and hasattr(unwrapped, "lm_head"):
        inner = unwrapped.model.language_model if hasattr(unwrapped.model, "language_model") else unwrapped.model
        return inner, unwrapped.lm_head
    if hasattr(unwrapped, "backbone") and hasattr(unwrapped, "lm_head"):
        return unwrapped.backbone, unwrapped.lm_head
    raise RuntimeError(f"Unsupported model layout for {type(model).__name__}: expected .model/.lm_head")


def load_qwen4_bf16_teacher(
    model_dir: Path,
    *,
    lora_dir: str | Path | None = None,
    device: str = "auto",
) -> tuple[nn.Module, torch.device]:
    """Load BF16 `qwen4_exp` model (merging optional LoRA in memory) with `ngram_embedding` + `visual` on CPU."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    target = torch.device("cuda:0" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    dtype = torch.bfloat16 if target.type == "cuda" else torch.float32
    load_kw: dict[str, Any] = {"torch_dtype": dtype, "low_cpu_mem_usage": True}

    try:
        model = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kw)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kw)

    if lora_dir:
        from peft import PeftModel

        lora_str = str(lora_dir)
        model = PeftModel.from_pretrained(model, lora_str, is_trainable=False)
        model = model.merge_and_unload()

    place_ngram_and_visual_on_cpu(model, target)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, target


def scored_positions(loss_mask: Sequence[int] | torch.Tensor) -> list[int]:
    """Indices `t` in `[0, T-2]` whose next token `t+1` has `loss_mask[t+1] == 1`."""
    if isinstance(loss_mask, torch.Tensor):
        m = loss_mask.bool().tolist()
    else:
        m = [bool(x) for x in loss_mask]
    return [t for t in range(len(m) - 1) if m[t + 1]]


def _forward_window_topk(
    backbone: nn.Module,
    lm_w: torch.Tensor,
    w_ids: Sequence[int],
    w_mask: Sequence[int],
    pos: Sequence[int],
    dev: torch.device,
    k: int,
    vocab_chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Run teacher backbone forward + vocab-chunked top-K logprob extraction for one window."""
    vocab_size = lm_w.shape[0]
    x = torch.tensor([list(w_ids)], dtype=torch.long, device=dev)
    pos_t = torch.tensor(pos, dtype=torch.long, device=dev)

    out = backbone(input_ids=x, use_cache=False)
    hs = out.last_hidden_state[0, pos_t, :] if hasattr(out, "last_hidden_state") else out[0][0, pos_t, :]
    del out, x, pos_t

    topk_ids_chunks: list[torch.Tensor] = []
    topk_lp_chunks: list[torch.Tensor] = []
    tail_lp_chunks: list[torch.Tensor] = []

    for start in range(0, hs.shape[0], vocab_chunk_size):
        hc = hs[start : start + vocab_chunk_size]
        if hc.dtype != lm_w.dtype:
            hc = hc.to(lm_w.dtype)
        logits = F.linear(hc, lm_w).float()
        log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
        topk_vals, topk_idx = torch.topk(logits, k=k, dim=-1)
        topk_lp = topk_vals - log_z

        if k >= vocab_size:
            tail_lp = torch.full((logits.shape[0],), float("-inf"), dtype=torch.float32, device=logits.device)
        else:
            masked_logits = logits.scatter(-1, topk_idx, float("-inf"))
            tail_lp = torch.logsumexp(masked_logits, dim=-1) - log_z.squeeze(-1)

        topk_ids_chunks.append(topk_idx.to(torch.int32).cpu())
        topk_lp_chunks.append(topk_lp.to(torch.float16).cpu())
        tail_lp_chunks.append(tail_lp.to(torch.float16).cpu())

    return {
        "input_ids": torch.tensor(w_ids, dtype=torch.int32),
        "loss_mask": torch.tensor([bool(m) for m in w_mask], dtype=torch.bool),
        "topk_ids": torch.cat(topk_ids_chunks, dim=0),
        "topk_logprobs": torch.cat(topk_lp_chunks, dim=0),
        "tail_logprob": torch.cat(tail_lp_chunks, dim=0),
    }


@torch.no_grad()
def compute_teacher_topk_logits_for_sequence(
    model: nn.Module,
    input_ids: Sequence[int],
    loss_mask: Sequence[int],
    device: torch.device | str,
    *,
    top_k: int = 128,
    vocab_chunk_size: int = 512,
    prefix_keep: int = 512,
    stride_overlap: int = 1024,
    oom_state: dict[str, int | None] | None = None,
    out_windows: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor] | None:
    """Compute exact sparse top-K logprobs + lumped tail logprob on scored positions with iterative OOM re-windowing."""
    if not scored_positions(loss_mask):
        return None

    dev = torch.device(device)
    backbone, lm_head = get_backbone_and_lm_head(model)
    lm_w = lm_head.weight
    k = min(int(top_k), lm_w.shape[0])

    observed_oom_len: int | None = oom_state.get("observed_oom_len") if oom_state is not None else None
    orig_indices = list(range(len(input_ids)))
    pending: list[tuple[list[int], list[int], list[int]]] = [(list(input_ids), list(loss_mask), orig_indices)]
    succeeded_records: list[dict[str, torch.Tensor]] = []
    succeeded_orig_next_pos: set[int] = set()
    any_skipped = False

    def _rewindow(w_ids: list[int], w_mask: list[int], w_orig: list[int], limit: int) -> list[tuple[list[int], list[int], list[int]]]:
        sub_wins = window_sequence(
            w_ids,
            w_mask,
            limit,
            prefix_keep=prefix_keep,
            stride_overlap=stride_overlap,
        )
        sub_orig = window_sequence(
            w_orig,
            w_mask,
            limit,
            prefix_keep=prefix_keep,
            stride_overlap=stride_overlap,
        )
        return [(s_ids, s_mask, s_orig) for (s_ids, s_mask), (s_orig, _) in zip(sub_wins, sub_orig)]

    while pending:
        w_ids, w_mask, w_orig = pending.pop(0)
        if observed_oom_len is not None and observed_oom_len > 1024 and len(w_ids) >= observed_oom_len:
            cur_limit = max(1024, observed_oom_len // 2)
            sub = _rewindow(w_ids, w_mask, w_orig, cur_limit)
            if sub and all(len(s_ids) < len(w_ids) for s_ids, _, _ in sub):
                pending = sub + pending
                continue

        pos = scored_positions(w_mask)
        if not pos:
            continue

        try:
            rec = _forward_window_topk(backbone, lm_w, w_ids, w_mask, pos, dev, k, vocab_chunk_size)
            succeeded_records.append(rec)
            for p in pos:
                succeeded_orig_next_pos.add(w_orig[p + 1])
        except torch.OutOfMemoryError as exc:
            exc.__traceback__ = None
            del exc
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            n_w = len(w_ids)
            if observed_oom_len is None or n_w < observed_oom_len:
                observed_oom_len = n_w
                if oom_state is not None:
                    oom_state["observed_oom_len"] = observed_oom_len
            if n_w <= 1024:
                any_skipped = True
                print(f"[cache-logits] GPU OOM at len={n_w} <= 1024; skipping window", flush=True)
                continue
            cur_limit = max(1024, n_w // 2)
            print(
                f"[cache-logits] GPU OOM at len={n_w}, halving cur_limit to {cur_limit} and re-windowing (oom_floor={observed_oom_len})",
                flush=True,
            )
            sub = _rewindow(w_ids, w_mask, w_orig, cur_limit)
            if not sub or any(len(s_ids) >= n_w for s_ids, _, _ in sub):
                any_skipped = True
                continue
            pending = sub + pending

    if not succeeded_records:
        return None
    if out_windows is not None:
        out_windows.extend(succeeded_records)
    if len(succeeded_records) == 1 and not any_skipped:
        return succeeded_records[0]

    merged_mask = (
        [bool(m) and (i in succeeded_orig_next_pos) for i, m in enumerate(loss_mask)]
        if any_skipped
        else [bool(m) for m in loss_mask]
    )
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.int32),
        "loss_mask": torch.tensor(merged_mask, dtype=torch.bool),
        "topk_ids": torch.cat([r["topk_ids"] for r in succeeded_records], dim=0),
        "topk_logprobs": torch.cat([r["topk_logprobs"] for r in succeeded_records], dim=0),
        "tail_logprob": torch.cat([r["tail_logprob"] for r in succeeded_records], dim=0),
    }


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_eager_forward_context_limit(
    model_dir: Path | str,
    free_vram_bytes: int,
    *,
    min_ctx: int = 2048,
    safety_frac: float = 0.55,
) -> int:
    """Compute eager-PyTorch BF16 forward context limit bounded by KV limit and `max_position_embeddings`."""
    kv_limit = compute_physical_context_limit(model_dir, free_vram_bytes, batch_size=1)
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    max_pos = int(tc.get("max_position_embeddings") or 1048576)
    hidden_size = int(tc.get("hidden_size") or 2048)
    hc_count = int(tc.get("hc_count") or 4)
    num_experts_per_tok = int(tc.get("num_experts_per_tok") or 8)
    linear_v_dim = int(tc.get("linear_num_value_heads") or 32) * int(tc.get("linear_value_head_dim") or 128)
    bytes_per_tok_eager = (hidden_size * hc_count * 2 + hidden_size * num_experts_per_tok * 2 + linear_v_dim * 4) * 8
    layer_types = tc.get("layer_types") or []
    indexer_n_heads = int(tc.get("indexer_n_heads") or 0)
    indexer_compress_ratio = max(1, int(tc.get("indexer_compress_ratio") or 1))
    budget_bytes = max(0.0, float(free_vram_bytes) * safety_frac)
    if indexer_n_heads > 0 and ("full_attention" in layer_types or "indexed_attention" in layer_types):
        # Indexed attention materializes O(T^2) score tensors across compressed KV positions.
        a = (indexer_n_heads / float(indexer_compress_ratio)) * 16.0
        b = float(max(1, bytes_per_tok_eager))
        raw_limit = int((-b + (b * b + 4.0 * a * budget_bytes) ** 0.5) / (2.0 * a))
    else:
        raw_limit = int(budget_bytes) // max(1, bytes_per_tok_eager)
    eager_limit = max(min_ctx, (raw_limit // 1024) * 1024)
    return min(max_pos, kv_limit, eager_limit)


def resolve_context_limit(model_dir: Path, device: torch.device, max_seq_len: int) -> int:
    """Resolve physics-only context limit (`max_seq_len=0` auto-physics mode)."""
    if max_seq_len > 0:
        return int(max_seq_len)
    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device.index or 0)
        return compute_eager_forward_context_limit(model_dir, free_b)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return int(tc.get("max_position_embeddings") or 1048576)


def _normalize_shard_prefix(shard_prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (shard_prefix or "").strip()).strip("_")
    return cleaned


def cache_rows_to_shards(
    model: nn.Module,
    rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    out_dir: Path,
    device: torch.device | str,
    *,
    context_limit: int,
    top_k: int = 128,
    vocab_chunk_size: int = 512,
    prefix_keep: int = 512,
    stride_overlap: int = 1024,
    shard_max_samples: int = 256,
    shard_max_tokens: int = 2_000_000,
    shard_prefix: str = "",
    row_offset: int = 0,
    resume: bool = False,
    meta_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Tokenize, window if needed, extract sparse teacher logits, and save `.pt` shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = _normalize_shard_prefix(shard_prefix)
    manifest_name = f"manifest_{prefix}.json" if prefix else "manifest.json"
    manifest_path = out_dir / manifest_name
    done_ids: set[str] = set()
    shards_meta: list[dict[str, Any]] = []
    shard_idx = 0

    if resume and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        shards_meta = list(prev.get("shards") or [])
        shard_idx = len(shards_meta)
        for s in shards_meta:
            done_ids.update(s.get("sample_ids") or [])

    cur_samples: list[dict[str, Any]] = []
    cur_ids: list[str] = []
    cur_tokens = 0
    total_samples = 0
    total_windows = 0
    total_scored = 0
    skipped = 0
    t0 = time.time()

    def flush_shard() -> None:
        nonlocal cur_samples, cur_ids, cur_tokens, shard_idx
        if not cur_samples:
            return
        fname = f"shard_{prefix}_{shard_idx:05d}.pt" if prefix else f"shard_{shard_idx:05d}.pt"
        payload = {
            "schema": "brainspa.qwen4_teacher_logits/v1",
            "top_k": int(top_k),
            "samples": cur_samples,
            "meta": dict(meta_extra or {}),
        }
        _atomic_torch_save(payload, out_dir / fname)
        shards_meta.append({
            "file": fname,
            "num_windows": len(cur_samples),
            "total_tokens": cur_tokens,
            "scored_tokens": sum(int(s["topk_ids"].shape[0]) for s in cur_samples),
            "sample_ids": sorted(set(cur_ids)),
        })
        _atomic_json_save(
            {
                "schema": "brainspa.qwen4_teacher_logits_manifest/v1",
                "top_k": int(top_k),
                "context_limit": int(context_limit),
                "shard_prefix": prefix,
                "shards": shards_meta,
                "meta": dict(meta_extra or {}),
            },
            manifest_path,
        )
        shard_idx += 1
        cur_samples = []
        cur_ids = []
        cur_tokens = 0

    oom_state: dict[str, int | None] = {"observed_oom_len": None}
    for idx, row in enumerate(rows):
        sid = str(row.get("id") or f"row_{row_offset + idx}")
        if resume and sid in done_ids:
            continue
        ids, mask, effort = tokenize_chat_row(row, tokenizer)
        if not any(mask[1:]):
            skipped += 1
            continue

        obs_oom = oom_state["observed_oom_len"]
        eff_limit = (
            min(context_limit, max(1024, obs_oom // 2))
            if obs_oom is not None and obs_oom > 1024
            else context_limit
        )
        windows = window_sequence(
            ids,
            mask,
            eff_limit,
            prefix_keep=prefix_keep,
            stride_overlap=stride_overlap,
        )
        total_samples += 1
        row_recs: list[dict[str, torch.Tensor]] = []
        for w_ids, w_mask in windows:
            win_recs: list[dict[str, torch.Tensor]] = []
            rec = compute_teacher_topk_logits_for_sequence(
                model,
                w_ids,
                w_mask,
                device,
                top_k=top_k,
                vocab_chunk_size=vocab_chunk_size,
                prefix_keep=prefix_keep,
                stride_overlap=stride_overlap,
                oom_state=oom_state,
                out_windows=win_recs,
            )
            if win_recs:
                row_recs.extend(win_recs)
            elif rec is not None:
                row_recs.append(rec)

        for w_idx, rec in enumerate(row_recs):
            rec["id"] = sid
            rec["source"] = str(row.get("source") or "")
            rec["reasoning_effort"] = effort
            rec["window_idx"] = w_idx
            rec["num_windows"] = len(row_recs)
            cur_samples.append(rec)
            cur_ids.append(sid)
            cur_tokens += int(rec["input_ids"].numel())
            total_windows += 1
            total_scored += int(rec["topk_ids"].shape[0])

            if len(cur_samples) >= shard_max_samples or cur_tokens >= shard_max_tokens:
                flush_shard()

    flush_shard()
    if not manifest_path.is_file():
        _atomic_json_save(
            {
                "schema": "brainspa.qwen4_teacher_logits_manifest/v1",
                "top_k": int(top_k),
                "context_limit": int(context_limit),
                "shard_prefix": prefix,
                "shards": shards_meta,
                "meta": dict(meta_extra or {}),
            },
            manifest_path,
        )

    return {
        "samples_processed": total_samples,
        "windows_written": total_windows,
        "scored_tokens": total_scored,
        "skipped_no_mask": skipped,
        "shards": len(shards_meta),
        "manifest": manifest_name,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--lora-dir", default=None, help="Optional LoRA adapter dir/repo (e.g. bscode adapter)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--chat-template", type=Path, default=None)
    ap.add_argument("--input", required=True, type=Path, action="append")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--vocab-chunk-size", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = physics-only compute_physical_context_limit")
    ap.add_argument("--prefix-keep", type=int, default=512)
    ap.add_argument("--stride-overlap", type=int, default=1024)
    ap.add_argument("--shard-max-samples", type=int, default=256)
    ap.add_argument("--shard-max-tokens", type=int, default=2_000_000)
    ap.add_argument("--row-start", type=int, default=0, help="0-based inclusive start row index for split caching")
    ap.add_argument("--row-end", type=int, default=0, help="0-based exclusive end row index (0 = until end)")
    ap.add_argument("--shard-prefix", type=str, default="", help="Prefix for parallel shard/manifest files (e.g. 'gpu0')")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    tok_dir = args.tokenizer_dir or args.model_dir
    tok = load_qwen4_tokenizer(tok_dir, args.chat_template)
    model, device = load_qwen4_bf16_teacher(args.model_dir, lora_dir=args.lora_dir, device=args.device)
    context_limit = resolve_context_limit(args.model_dir, device, args.max_seq_len)

    rows: list[dict[str, Any]] = []
    for p in args.input:
        rows.extend(read_jsonl_any(p))
    row_start = max(0, int(args.row_start))
    row_end = int(args.row_end) if args.row_end > 0 else len(rows)
    rows = rows[row_start:row_end]
    if args.limit > 0:
        rows = rows[: args.limit]

    stats = cache_rows_to_shards(
        model,
        rows,
        tok,
        args.out_dir,
        device,
        context_limit=context_limit,
        top_k=args.top_k,
        vocab_chunk_size=args.vocab_chunk_size,
        prefix_keep=args.prefix_keep,
        stride_overlap=args.stride_overlap,
        shard_max_samples=args.shard_max_samples,
        shard_max_tokens=args.shard_max_tokens,
        shard_prefix=args.shard_prefix,
        row_offset=row_start,
        resume=args.resume,
        meta_extra={
            "model_dir": str(args.model_dir),
            "lora_dir": str(args.lora_dir or ""),
            "enable_thinking": True,
            "row_start": row_start,
            "row_end": row_end,
            "shard_prefix": _normalize_shard_prefix(args.shard_prefix),
        },
    )
    print(json.dumps({"event": "cache_done", "context_limit": context_limit, **stats}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
