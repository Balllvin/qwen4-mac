#!/usr/bin/env python3
"""Extract passing and high-quality multi-turn GRPO episodes into QAD teacher-cache chat JSONL.GZ.

Supports UltraTerminal-Hard and Marauder ``bscode`` GRPO rollout logs/shards
(pre-formatted ``messages``, ``turns`` with token IDs, ChatML ``raw_text``, or
``---TURN---`` rollout transcripts), enforces strict sealed-eval leakage filtering
from ``--sealed-locks``, prioritizes long-horizon multi-turn trajectories,
deduplicates by ``(task_id, trajectory_hash)``, and optionally merges with an
existing ``qad_bscode_polish.jsonl.gz``.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import os

_QAD_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _QAD_DIR.parent
if str(_QAD_DIR) not in sys.path:
    sys.path.insert(0, str(_QAD_DIR))

from qwen4_physics import detect_repetition_loop  # noqa: E402


SCHEMA_QAD_CHAT = "brainspa.qwen4_qad_chat/v1"
_ENV_TOK = os.environ.get("QWEN4_TOKENIZER_JSON", "").strip()
DEFAULT_TOKENIZER_CANDIDATES = tuple(
    p
    for p in (
        Path(_ENV_TOK) if _ENV_TOK else None,
        Path("/content/models/qwen4_exp/tokenizer-compat/tokenizer.json"),
        Path("/content/models/qwen4_exp/tokenizer.json"),
    )
    if p is not None
)

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.S)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
_EFFORT_LINE_RE = re.compile(r"Reasoning effort is set to (xhigh|high|low|off)\.")


def _raw_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").lower().split()).encode("utf-8")).hexdigest()


def _casefold_ws_hash(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).casefold().encode("utf-8")).hexdigest()


def _task_content_sha256(prompt: str, files: Mapping[str, Any] | None = None) -> str:
    parts = [" ".join((prompt or "").split()).casefold()]
    if isinstance(files, Mapping):
        for k in sorted(files):
            parts.append(f"{k}:{' '.join(str(files[k]).split())}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _prompt_hashes(text: str) -> set[str]:
    s = (text or "").strip()
    if len(s) < 8:
        return set()
    return {_raw_hash(s), _norm_hash(s), _casefold_ws_hash(s)}


def read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def write_jsonl_any(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    tmp = path.with_name(path.name + ".tmp")
    with opener(tmp, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    tmp.replace(path)


def _expand_input_paths(specs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in specs:
        s = str(raw)
        matches = glob.glob(s, recursive=True) if any(ch in s for ch in "*?[") else [s]
        for m in sorted(matches):
            p = Path(m)
            if p.is_dir():
                candidates = sorted(
                    list(p.glob("*.jsonl")) + list(p.glob("*.jsonl.gz")),
                )
            elif p.is_file():
                candidates = [p]
            else:
                raise FileNotFoundError(f"Input path does not exist: {p}")
            for c in candidates:
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    paths.append(c)
    return paths


def _collect_id_variants(val: Any, out: set[str]) -> None:
    s = str(val or "").strip()
    if not s:
        return
    out.add(s)
    if ":" in s:
        suffix = s.split(":", 1)[1].strip()
        if len(suffix) >= 3:
            out.add(suffix)


def load_sealed_locks(lock_paths: Sequence[str | Path]) -> tuple[set[str], set[str]]:
    """Load sealed task IDs and content SHA-256 hashes from lock JSON or JSONL(.gz) files."""
    sealed_ids: set[str] = set()
    sealed_hashes: set[str] = set()

    def _ingest_row(row: Mapping[str, Any]) -> None:
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        for src in (row, meta):
            for k in ("task_id", "raw_task_id", "source_task_id", "question_id", "oma_id", "oma_root", "problem_id", "id"):
                _collect_id_variants(src.get(k), sealed_ids)
            gk = str(src.get("group_key") or "").strip()
            if "::" in gk:
                _collect_id_variants(gk.split("::", 1)[0], sealed_ids)
            for hk in ("content_sha256", "prompt_sha256", "content_hash"):
                hv = str(src.get(hk) or "").strip().lower()
                if hv:
                    sealed_hashes.add(hv)

        files = row.get("files") if isinstance(row.get("files"), Mapping) else None
        for pk in ("prompt", "prompt_text", "question", "instruction", "oma_decl"):
            pv = row.get(pk)
            if isinstance(pv, str) and pv.strip():
                sealed_hashes.update(_prompt_hashes(pv))
                if files is not None:
                    sealed_hashes.add(_task_content_sha256(pv, files))
        for msg in row.get("messages") or []:
            if isinstance(msg, Mapping) and msg.get("role") == "user":
                sealed_hashes.update(_prompt_hashes(str(msg.get("content") or "")))

    for raw_p in lock_paths:
        p = Path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"Sealed lock file not found: {p}")
        if p.name.endswith((".jsonl", ".jsonl.gz")):
            for row in read_jsonl_any(p):
                if isinstance(row, Mapping):
                    _ingest_row(row)
            continue

        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, Mapping):
                    _ingest_row(item)
                else:
                    _collect_id_variants(item, sealed_ids)
        elif isinstance(data, Mapping):
            for k in ("task_ids", "sealed_ids", "sealed_oma_ids", "sealed_excluded", "ids"):
                for item in data.get(k) or []:
                    _collect_id_variants(item, sealed_ids)
            for hk in ("content_sha256s", "sha256s", "hashes", "sealed_hashes", "prompt_sha256s"):
                for hv in data.get(hk) or []:
                    hs = str(hv or "").strip().lower()
                    if hs:
                        sealed_hashes.add(hs)
            for rk in ("tasks", "items", "rows", "episodes"):
                for item in data.get(rk) or []:
                    if isinstance(item, Mapping):
                        _ingest_row(item)

    return sealed_ids, sealed_hashes


def _episode_candidate_ids_and_hashes(ep: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    hashes: set[str] = set()
    meta = ep.get("meta") if isinstance(ep.get("meta"), Mapping) else {}

    for src in (ep, meta):
        for k in ("task_id", "raw_task_id", "source_task_id", "question_id", "oma_id", "oma_root", "problem_id", "session_id", "id"):
            _collect_id_variants(src.get(k), ids)
        gk = str(src.get("group_key") or "").strip()
        if "::" in gk:
            _collect_id_variants(gk.split("::", 1)[0], ids)
        raw_id = str(src.get("id") or "").strip()
        if raw_id.count(":") >= 2:
            for part in raw_id.split(":"):
                if len(part.strip()) >= 3:
                    ids.add(part.strip())
        for hk in ("content_sha256", "prompt_sha256", "content_hash"):
            hv = str(src.get(hk) or "").strip().lower()
            if hv:
                hashes.add(hv)

    files = ep.get("files") if isinstance(ep.get("files"), Mapping) else None
    for pk in ("prompt_text", "prompt", "instruction", "question"):
        pv = ep.get(pk)
        if isinstance(pv, str) and pv.strip():
            hashes.update(_prompt_hashes(pv))
            if files is not None:
                hashes.add(_task_content_sha256(pv, files))

    for msg in ep.get("messages") or []:
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                hashes.update(_prompt_hashes(content))
                if files is not None:
                    hashes.add(_task_content_sha256(content, files))
    return ids, hashes


def is_episode_sealed(ep: Mapping[str, Any], sealed_ids: set[str], sealed_hashes: set[str]) -> bool:
    if not sealed_ids and not sealed_hashes:
        return False
    ids, hashes = _episode_candidate_ids_and_hashes(ep)
    return bool((ids & sealed_ids) or (hashes & sealed_hashes))


def _coerce_dict_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None:
        return {}
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {"value": raw_args}


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters")
        if not isinstance(params, Mapping):
            params = {"type": "object", "properties": {}}
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": str(fn.get("description") or ""),
                "parameters": dict(params),
            },
        })
    return out


def normalize_messages_for_qwen4(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize chat messages so Qwen4 Jinja apply_chat_template always succeeds."""
    norm: list[dict[str, Any]] = []
    seen_call_ids: set[str] = set()
    call_counter = 0

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip()
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            continue

        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            parts = []
            for part in raw_content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, Mapping):
                    if part.get("type") == "text":
                        parts.append(str(part.get("text") or ""))
                    elif part.get("type") in ("image", "image_url"):
                        parts.append("[image omitted]")
            content = "\n".join(parts)
        elif raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            content = json.dumps(raw_content, ensure_ascii=False)

        if role in ("system", "user"):
            if role == "system" and not content.strip():
                continue
            norm.append({"role": role, "content": content})
            continue

        if role == "tool":
            cid = msg.get("tool_call_id")
            cid_s = str(cid).strip() if cid is not None else ""
            if cid_s and cid_s not in seen_call_ids:
                continue
            item: dict[str, Any] = {"role": "tool", "content": content}
            if cid_s:
                item["tool_call_id"] = cid_s
            norm.append(item)
            continue

        reasoning = msg.get("reasoning_content")
        if reasoning is None:
            reasoning = msg.get("reasoning")
        reasoning_str = str(reasoning).strip() if reasoning is not None else ""

        m_think = _THINK_TAG_RE.search(content)
        if m_think:
            extracted = m_think.group(1).strip()
            if not reasoning_str and extracted:
                reasoning_str = extracted
            content = _THINK_TAG_RE.sub("", content).strip()

        tcs_out: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            call_counter += 1
            cid = str(tc.get("id") or f"call_{call_counter}").strip() or f"call_{call_counter}"
            seen_call_ids.add(cid)
            tcs_out.append({
                "type": "function",
                "id": cid,
                "function": {"name": name, "arguments": _coerce_dict_args(fn.get("arguments"))},
            })

        if not content.strip() and not reasoning_str and not tcs_out:
            continue
        out_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_str:
            out_msg["reasoning_content"] = reasoning_str
        if tcs_out:
            out_msg["tool_calls"] = tcs_out
        norm.append(out_msg)

    while norm and norm[-1]["role"] != "assistant":
        norm.pop()
    return norm


def _parse_tool_calls_from_body(body: str, call_seq_start: int = 0) -> tuple[list[dict[str, Any]], str, int]:
    tool_calls: list[dict[str, Any]] = []
    call_seq = call_seq_start
    for tc_match in _TOOL_CALL_BLOCK_RE.finditer(body):
        inner = tc_match.group(1).strip()
        fn_m = _FUNC_BLOCK_RE.search(inner)
        if fn_m:
            fn_name = fn_m.group(1).strip()
            fn_body = fn_m.group(2)
            args_dict: dict[str, Any] = {}
            for p_m in _PARAM_BLOCK_RE.finditer(fn_body):
                args_dict[p_m.group(1).strip()] = p_m.group(2)
        else:
            try:
                parsed = json.loads(inner)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, Mapping):
                continue
            fn_obj = parsed.get("function") if isinstance(parsed.get("function"), Mapping) else parsed
            fn_name = str(fn_obj.get("name") or "").strip()
            if not fn_name:
                continue
            args_dict = _coerce_dict_args(fn_obj.get("arguments"))
        call_seq += 1
        tool_calls.append({
            "type": "function",
            "id": f"call_{call_seq}",
            "function": {"name": fn_name, "arguments": args_dict},
        })
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", body).strip()
    return tool_calls, cleaned, call_seq


def _parse_chatml_messages(chatml: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    parts = [p for p in chatml.split("<|im_start|>") if p]
    tools: list[dict[str, Any]] = []
    effort: str | None = None
    messages: list[dict[str, Any]] = []
    pending_call_ids: list[str] = []
    call_seq = 0

    for idx, part in enumerate(parts):
        if part.endswith("<|im_end|>\n"):
            part = part[: -len("<|im_end|>\n")]
        elif part.endswith("<|im_end|>"):
            part = part[: -len("<|im_end|>")]
        if "\n" not in part:
            continue
        role, body = part.split("\n", 1)
        role = role.strip()

        if idx == 0 and role == "system" and ("<tools>" in body or "Reasoning effort is set to " in body):
            m_eff = _EFFORT_LINE_RE.search(body)
            if m_eff and m_eff.group(1) in ("high", "low", "xhigh"):
                effort = m_eff.group(1)
            m_tools = re.search(r"<tools>\s*(.*?)\s*</tools>", body, re.S)
            if m_tools:
                for line in m_tools.group(1).splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        tools.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            # Keep any custom system text before "# Tools" if not just boilerplate
            sys_head = body.split("\n\n# Tools", 1)[0]
            sys_head = _EFFORT_LINE_RE.sub("", sys_head).strip()
            if sys_head:
                messages.append({"role": "system", "content": sys_head})
            continue

        if role in ("system", "user"):
            messages.append({"role": role, "content": body})
        elif role == "assistant":
            reasoning = ""
            m_th = _THINK_TAG_RE.search(body)
            if m_th:
                reasoning = m_th.group(1).strip()
                body_wo_think = _THINK_TAG_RE.sub("", body, count=1)
            else:
                body_wo_think = body
            tool_calls, text_content, call_seq = _parse_tool_calls_from_body(body_wo_think, call_seq)
            pending_call_ids = [c["id"] for c in tool_calls]
            amsg: dict[str, Any] = {"role": "assistant", "content": text_content}
            if reasoning:
                amsg["reasoning_content"] = reasoning
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        elif role == "tool":
            tmsg: dict[str, Any] = {"role": "tool", "content": body.rstrip("\n")}
            if pending_call_ids:
                tmsg["tool_call_id"] = pending_call_ids.pop(0)
            messages.append(tmsg)

    return messages, tools, effort


def _parse_rollout_raw_text(ep: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    sys_txt = str(ep.get("system_prompt") or ep.get("system") or "").strip()
    if sys_txt:
        messages.append({"role": "system", "content": sys_txt})
    prompt_txt = str(ep.get("prompt_text") or ep.get("prompt") or ep.get("instruction") or "").strip()
    if prompt_txt:
        messages.append({"role": "user", "content": prompt_txt})

    raw_text = str(ep.get("raw_text") or ep.get("assistant_text") or "").strip()
    if not raw_text:
        return messages

    turn_chunks = [c.strip() for c in raw_text.split("\n---TURN---\n") if c.strip()]
    call_seq = 0
    for chunk in turn_chunks:
        reasoning = ""
        m_th = _THINK_TAG_RE.search(chunk)
        if m_th:
            reasoning = m_th.group(1).strip()
            body_wo_think = _THINK_TAG_RE.sub("", chunk, count=1)
        else:
            body_wo_think = chunk
        tool_calls, text_content, call_seq = _parse_tool_calls_from_body(body_wo_think, call_seq)
        if not text_content and not reasoning and not tool_calls:
            continue
        amsg: dict[str, Any] = {"role": "assistant", "content": text_content}
        if reasoning:
            amsg["reasoning_content"] = reasoning
        if tool_calls:
            amsg["tool_calls"] = tool_calls
        messages.append(amsg)
    return messages


def _load_optional_tokenizer(tokenizer_json: Path | None) -> Any | None:
    candidates = [tokenizer_json, *DEFAULT_TOKENIZER_CANDIDATES]
    target = next((c for c in candidates if c is not None and c.is_file()), None)
    if target is None:
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(str(target))
    except Exception:
        return None


def _extract_bsd_scores(ep: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = ep.get("bsd_scores")
    if isinstance(raw, Mapping) and raw:
        return {
            "quality_score": float(raw.get("quality_score", raw.get("trajectory_quality_score", 2.0))),
            "efficiency_score": float(raw.get("efficiency_score", raw.get("reasoning_efficiency_score", 2.0))),
            "loop_prob": float(raw.get("loop_prob", raw.get("is_looping_or_stuck", 0.0))),
            "dominant_failure_mode": str(raw.get("dominant_failure_mode") or "none_success"),
        }
    qual = ep.get("bsd_quality", ep.get("trajectory_quality_score"))
    if qual is not None:
        return {
            "quality_score": float(qual),
            "efficiency_score": float(ep.get("bsd_efficiency", ep.get("reasoning_efficiency_score", qual))),
            "loop_prob": float(ep.get("bsd_loop_prob", 0.0)),
            "dominant_failure_mode": str(ep.get("dominant_failure_mode") or "none_success"),
        }
    return None


def _resolve_effort(ep: Mapping[str, Any], parsed_effort: str | None = None) -> str:
    meta = ep.get("meta") if isinstance(ep.get("meta"), Mapping) else {}
    raw = str(ep.get("reasoning_effort") or meta.get("reasoning_effort") or parsed_effort or "high").strip().lower()
    return raw if raw in ("high", "low", "xhigh") else "high"


def _count_assistant_turns(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def _count_ptc_calls(messages: Sequence[Mapping[str, Any]]) -> int:
    ptc_names = {"run_code", "code_execution", "execute_code", "ptc"}
    n = 0
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if ((tc.get("function") or {}).get("name") or "").strip() in ptc_names:
                n += 1
    return n


def _estimate_tokens(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], ep: Mapping[str, Any]) -> int:
    turns = ep.get("turns") or []
    if isinstance(turns, list) and turns and isinstance(turns[-1], Mapping):
        pids = turns[-1].get("prompt_ids") or []
        gids = turns[-1].get("gen_ids") or []
        if pids or gids:
            return len(pids) + len(gids)
    meta = ep.get("meta") if isinstance(ep.get("meta"), Mapping) else {}
    for k in ("approx_tokens", "total_tokens"):
        if ep.get(k):
            return int(ep[k])
        if meta.get(k):
            return int(meta[k])
    chars = len(json.dumps({"messages": list(messages), "tools": list(tools)}, ensure_ascii=False))
    return max(1, chars // 4)


def compute_trajectory_hash(row: Mapping[str, Any]) -> str:
    payload = {
        "messages": row.get("messages") or [],
        "tools": row.get("tools") or [],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def episode_to_qad_row(
    ep: Mapping[str, Any],
    *,
    tokenizer: Any | None = None,
    min_turns: int = 6,
    min_tokens: int = 4096,
    min_bsd_quality: float = 2.5,
    min_passing_bsd_quality: float = 2.0,
    enforce_quality_gate: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Convert one GRPO episode or existing QAD row into ``brainspa.qwen4_qad_chat/v1``."""
    meta_in = ep.get("meta") if isinstance(ep.get("meta"), Mapping) else {}
    bsd = _extract_bsd_scores(ep)
    strict_passed = bool(ep.get("strict_passed", ep.get("passed", meta_in.get("strict_passed", False))))

    if enforce_quality_gate:
        if ep.get("loop_detected") or ep.get("unsafe_call") or int(ep.get("unsafe_calls") or 0) > 0:
            return None, "unsafe_or_loop"
        if ep.get("unclosed_think") or ep.get("think_eq_0"):
            return None, "bad_think"
        if bsd is not None:
            if bsd["loop_prob"] >= 0.75 or bsd["dominant_failure_mode"] == "repeated_tool_loop":
                return None, "bsd_loop"
            if strict_passed and bsd["quality_score"] < min_passing_bsd_quality:
                return None, "low_bsd_passing"
            if (not strict_passed) and bsd["quality_score"] < min_bsd_quality:
                return None, "low_bsd_failing"
        elif not strict_passed:
            return None, "not_passing"

    raw_msgs = ep.get("messages") or ep.get("conversation") or ep.get("trajectory") or ep.get("history")
    raw_tools = ep.get("tools") or []
    parsed_effort: str | None = None

    if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes)) and raw_msgs:
        msgs_in = list(raw_msgs)
    else:
        turns = ep.get("turns")
        chatml = ""
        if (
            tokenizer is not None
            and isinstance(turns, Sequence)
            and turns
            and isinstance(turns[-1], Mapping)
            and (turns[-1].get("prompt_ids") or turns[-1].get("gen_ids"))
        ):
            tok_ids = list(turns[-1].get("prompt_ids") or []) + list(turns[-1].get("gen_ids") or [])
            chatml = tokenizer.decode(tok_ids, skip_special_tokens=False)
        elif isinstance(ep.get("raw_text"), str) and "<|im_start|>" in ep["raw_text"]:
            chatml = ep["raw_text"]

        if chatml:
            msgs_in, parsed_tools, parsed_effort = _parse_chatml_messages(chatml)
            if parsed_tools and not raw_tools:
                raw_tools = parsed_tools
        else:
            msgs_in = _parse_rollout_raw_text(ep)

    norm_msgs = normalize_messages_for_qwen4(msgs_in)
    norm_tools = normalize_tools(raw_tools)
    asst_turns = _count_assistant_turns(norm_msgs)
    if asst_turns < 1 or not any(m.get("role") == "user" for m in norm_msgs):
        return None, "empty_chat"

    if enforce_quality_gate:
        joined_asst = "\n".join(
            f"{m.get('reasoning_content', '')}\n{m.get('content', '')}"
            for m in norm_msgs
            if m.get("role") == "assistant"
        )
        loop_hit, _ = detect_repetition_loop(joined_asst)
        if loop_hit:
            return None, "rep_loop"

    effort = _resolve_effort(ep, parsed_effort=parsed_effort)
    approx_toks = _estimate_tokens(norm_msgs, norm_tools, ep)
    task_id = str(
        ep.get("task_id")
        or meta_in.get("task_id")
        or ep.get("raw_task_id")
        or meta_in.get("session_id")
        or ""
    ).strip()
    source = str(ep.get("source") or meta_in.get("source") or ep.get("pool") or "grpo_bscode").strip()
    family = str(ep.get("category") or ep.get("family") or meta_in.get("family") or "bscode").strip()
    is_long = asst_turns >= min_turns or approx_toks >= min_tokens

    meta_out: dict[str, Any] = dict(meta_in)
    meta_out.update({
        "task_id": task_id or None,
        "family": family,
        "reasoning_effort": effort,
        "max_agents": int(ep.get("max_agents") or meta_in.get("max_agents") or 1),
        "strict_passed": strict_passed,
        "tool_calls": int(ep.get("tool_calls") or meta_in.get("tool_calls") or sum(len(m.get("tool_calls") or []) for m in norm_msgs)),
        "tool_errors": int(ep.get("tool_errors") or meta_in.get("tool_errors") or 0),
        "ptc_calls": _count_ptc_calls(norm_msgs),
        "assistant_turns": asst_turns,
        "approx_tokens": approx_toks,
        "is_long_horizon": is_long,
    })

    row: dict[str, Any] = {
        "schema": SCHEMA_QAD_CHAT,
        "id": str(ep.get("id") or ""),
        "source": source,
        "messages": norm_msgs,
        "tools": norm_tools,
        "meta": meta_out,
    }
    if bsd is not None:
        row["bsd_scores"] = bsd
    traj_hash = compute_trajectory_hash(row)
    if not row["id"]:
        row["id"] = f"{source}:{task_id or 'ep'}:{effort}:{traj_hash[:10]}"
    return row, ""


def _priority_key(row: Mapping[str, Any]) -> tuple[int, int, float, int, int]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    bsd = row.get("bsd_scores") if isinstance(row.get("bsd_scores"), Mapping) else {}
    is_long = 1 if meta.get("is_long_horizon") else 0
    strict_ok = 1 if meta.get("strict_passed") else 0
    qual = float(bsd.get("quality_score", 2.5 if strict_ok else 0.0))
    turns = int(meta.get("assistant_turns") or 0)
    toks = int(meta.get("approx_tokens") or 0)
    return (is_long, strict_ok, qual, turns, toks)


def extract_grpo_to_qad(
    input_paths: Sequence[str | Path],
    output_path: Path,
    *,
    sealed_locks: Sequence[str | Path] = (),
    merge_existing: Path | None = None,
    tokenizer_json: Path | None = None,
    min_turns: int = 6,
    min_tokens: int = 4096,
    min_bsd_quality: float = 2.5,
    min_passing_bsd_quality: float = 2.0,
    max_episodes: int = 0,
    strict_fail_on_leak: bool = False,
) -> dict[str, Any]:
    """Extract, filter for sealed leakage, prioritize, deduplicate, and optionally merge QAD trajectories."""
    sealed_ids, sealed_hashes = load_sealed_locks(sealed_locks)
    resolved_inputs = _expand_input_paths(input_paths)
    tokenizer = _load_optional_tokenizer(tokenizer_json)

    drop_reasons: collections.Counter[str] = collections.Counter()
    extracted_rows: list[dict[str, Any]] = []
    episodes_seen = 0
    sealed_drops = 0

    for fp in resolved_inputs:
        for ep in read_jsonl_any(fp):
            episodes_seen += 1
            if is_episode_sealed(ep, sealed_ids, sealed_hashes):
                sealed_drops += 1
                if strict_fail_on_leak:
                    raise ValueError(f"Sealed task leakage detected in {fp}: task_id={ep.get('task_id') or ep.get('id')}")
                continue
            row, reason = episode_to_qad_row(
                ep,
                tokenizer=tokenizer,
                min_turns=min_turns,
                min_tokens=min_tokens,
                min_bsd_quality=min_bsd_quality,
                min_passing_bsd_quality=min_passing_bsd_quality,
                enforce_quality_gate=True,
            )
            if row is None:
                drop_reasons[reason] += 1
                continue
            if is_episode_sealed(row, sealed_ids, sealed_hashes):
                sealed_drops += 1
                if strict_fail_on_leak:
                    raise ValueError(f"Sealed task leakage detected post-parse in {fp}: id={row.get('id')}")
                continue
            extracted_rows.append(row)

    extracted_rows.sort(key=_priority_key, reverse=True)

    merged_existing_rows: list[dict[str, Any]] = []
    existing_sealed_drops = 0
    if merge_existing is not None and merge_existing.is_file():
        for raw_row in read_jsonl_any(merge_existing):
            if is_episode_sealed(raw_row, sealed_ids, sealed_hashes):
                existing_sealed_drops += 1
                if strict_fail_on_leak:
                    raise ValueError(f"Sealed task leakage detected in {merge_existing}: id={raw_row.get('id')}")
                continue
            norm_row, _ = episode_to_qad_row(
                raw_row,
                tokenizer=None,
                min_turns=min_turns,
                min_tokens=min_tokens,
                enforce_quality_gate=False,
            )
            if norm_row is not None:
                merged_existing_rows.append(norm_row)

    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    dup_drops = 0

    for row in [*extracted_rows, *merged_existing_rows]:
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        task_key = str(meta.get("task_id") or row.get("id") or "").strip()
        traj_hash = compute_trajectory_hash(row)
        dkey = (task_key, traj_hash)
        if dkey in seen_keys:
            dup_drops += 1
            continue
        seen_keys.add(dkey)
        deduped.append(row)

    if max_episodes > 0 and len(deduped) > max_episodes:
        deduped = deduped[:max_episodes]

    write_jsonl_any(output_path, deduped)
    long_horizon_count = sum(1 for r in deduped if (r.get("meta") or {}).get("is_long_horizon"))
    return {
        "input_files": [str(p) for p in resolved_inputs],
        "output_path": str(output_path),
        "episodes_seen": episodes_seen,
        "sealed_drops": sealed_drops,
        "existing_sealed_drops": existing_sealed_drops,
        "drop_reasons": dict(drop_reasons),
        "duplicate_drops": dup_drops,
        "existing_merged": len(merged_existing_rows),
        "rows_written": len(deduped),
        "long_horizon_rows": long_horizon_count,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", "-i", action="extend", nargs="+", required=True, help="GRPO episode .jsonl/.jsonl.gz files, globs, or dirs")
    ap.add_argument("--output", "--out-file", "-o", dest="output", required=True, type=Path, help="Output .jsonl.gz/.jsonl path")
    ap.add_argument("--sealed-locks", action="extend", nargs="+", default=[], help="Sealed lock JSON or JSONL(.gz) files")
    ap.add_argument("--merge-existing", type=Path, default=None, help="Optional existing qad_bscode_polish.jsonl.gz to merge")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Optional Qwen4 tokenizer.json for decoding token turns")
    ap.add_argument("--min-turns", type=int, default=6)
    ap.add_argument("--min-tokens", type=int, default=4096)
    ap.add_argument("--min-bsd-quality", type=float, default=2.5)
    ap.add_argument("--min-passing-bsd-quality", type=float, default=2.0)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--strict-fail-on-leak", action="store_true")
    args = ap.parse_args(argv)

    summary = extract_grpo_to_qad(
        args.input,
        args.output,
        sealed_locks=args.sealed_locks,
        merge_existing=args.merge_existing,
        tokenizer_json=args.tokenizer_json,
        min_turns=args.min_turns,
        min_tokens=args.min_tokens,
        min_bsd_quality=args.min_bsd_quality,
        min_passing_bsd_quality=args.min_passing_bsd_quality,
        max_episodes=args.max_episodes,
        strict_fail_on_leak=args.strict_fail_on_leak,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
