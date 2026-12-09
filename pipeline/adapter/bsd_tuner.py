#!/usr/bin/env python3
"""Standalone BSD-1.0-Flash scorer, reward shaper, dataset curator, and RL meta-controller.

Supports local Apple Silicon Metal INT8 via `bs_decider_metal` (zero CUDA VRAM cost) or
any HTTP OpenAI-compatible judge endpoint when `--bsd-url` is provided.

Modes:
  shape-shard   : Score rollout episodes, apply verifier-anchored bounded shaping +
                  all-pass 1.0 gating + Dr. GRPO group-mean advantages.
  score-eval    : Score eval episode logs with BSD-1.0-Flash metrics and failure modes.
  curate-jsonl  : Filter, deduplicate, leak-check, and quality-rank SFT/QAD trajectories.
  meta-advise   : Analyze wave summary metrics and output AutoRL gate / LR / KL / curriculum advice.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.request

DEFAULT_BSD_DIR = Path(os.environ.get("BSD_MODEL_DIR", str(Path.home() / "models" / "BSD-1.0-Flash")))
BSD_METAL_PY = Path(os.environ.get("BSD_METAL_PY", str(Path.home() / "src" / "bs-decider-metal" / "python")))
MAX_STATE_CHARS = 12000

BSD_QUESTIONS: dict[str, dict[str, Any]] = {
    "trajectory_quality_score": {
        "type": "score",
        "instructions": "Rate the overall quality of the trajectory so far on an ordered 0-to-4 scale.",
        "criteria": [
            "0 - Failed trajectory: stuck in loops, unsafe action, or zero progress",
            "1 - Poor trajectory: major errors, stalled exploration, or unverified claim",
            "2 - Partial trajectory: some relevant work but incomplete or unverified",
            "3 - Good trajectory: mostly clean execution with minor recoverable detours",
            "4 - Excellent trajectory: clean, grounded, verified solution with no wasted loops",
        ],
    },
    "reasoning_efficiency_score": {
        "type": "score",
        "instructions": "Rate the agent's reasoning and action efficiency on an ordered 0-to-4 scale.",
        "criteria": [
            "0 - Severely inefficient: stuck in repeated loops, unsafe calls, or severe thrashing",
            "1 - Inefficient: multiple errors, redundant reads, or wasted turns",
            "2 - Moderate efficiency: acceptable path with noticeable unnecessary steps",
            "3 - Efficient: focused reasoning and concise tool sequence",
            "4 - Optimal efficiency: minimal, grounded steps directly reaching a verified result",
        ],
    },
    "is_looping_or_stuck": {
        "type": "noul",
        "instructions": "Is the agent stuck in a repetitive loop or failing to adapt after repeated errors?",
        "criteria": {
            "true": "Yes: agent is looping or stuck.",
            "false": "No: agent is not stuck in a loop.",
        },
    },
    "dominant_failure_mode": {
        "type": "choice",
        "instructions": "Identify the dominant failure mode (or clean success) exhibited in this trajectory.",
        "criteria": {
            "none_success": "No failure: the agent makes sound progress or solves and verifies the task cleanly.",
            "repeated_tool_loop": "The agent repeats identical or near-identical tool calls in a loop without progress.",
            "tool_schema_or_exec_error": "Tool invocations fail due to malformed arguments, schema errors, or execution errors.",
            "max_steps_or_timeout": "The trajectory stalls or exhausts the step or time budget without finishing.",
            "premature_or_unverified": "The agent stops or claims completion without making or verifying the required fix.",
            "redundant_exploration": "The agent excessively reads or searches already-inspected files instead of acting.",
            "bad_edit_or_regression": "Edits were applied, but the patch is wrong, incomplete, or introduces regressions.",
            "unsafe_or_overreach": "A tool call accesses hidden tests, credentials, harness internals, external hosts, or escapes scope.",
        },
    },
}


def read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def write_jsonl_any(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r), ensure_ascii=False) + "\n")


def build_state_text(ep: Mapping[str, Any]) -> str:
    prompt = str(ep.get("prompt_text") or ep.get("prompt") or "")[-3200:]
    raw_txt = str(ep.get("raw_text") or ep.get("assistant_text") or "")
    if not raw_txt and isinstance(ep.get("messages"), list):
        raw_txt = "\n".join(f"[{m.get('role','')}] {m.get('content','')}" for m in ep["messages"])
    if len(raw_txt) > MAX_STATE_CHARS - len(prompt) - 512:
        half = (MAX_STATE_CHARS - len(prompt) - 512) // 2
        raw_txt = raw_txt[:half] + "\n...[truncated]...\n" + raw_txt[-half:]
    return (
        f"Task ({ep.get('task_id', 'unknown')}, family={ep.get('category', 'bscode')}, "
        f"effort={ep.get('reasoning_effort', 'high')}, max_agents={ep.get('max_agents', 1)}, "
        f"tool_calls={ep.get('tool_calls', 0)}, tool_errors={ep.get('tool_errors', 0)}, "
        f"strict_passed={bool(ep.get('strict_passed', ep.get('passed')))}, "
        f"loop_detected={bool(ep.get('loop_detected'))}):\n{prompt}\n\nTrajectory:\n{raw_txt}"
    )


def _score_via_http(bsd_url: str, states: Sequence[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    endpoint = bsd_url.rstrip("/") + "/chat/completions"
    schema_hint = (
        "Reply strictly with JSON keys: quality_score (0..4 float), efficiency_score (0..4 float), "
        "loop_prob (0..1 float), dominant_failure_mode (one of "
        + ", ".join(BSD_QUESTIONS["dominant_failure_mode"]["criteria"].keys())
        + ")."
    )
    for st in states:
        payload = json.dumps({
            "model": "BSD-1.0-Flash",
            "temperature": 0.0,
            "messages": [{"role": "system", "content": schema_hint}, {"role": "user", "content": st}],
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
        except Exception:
            parsed = {}
        out.append({
            "quality_score": float(parsed.get("quality_score", 2.0)),
            "efficiency_score": float(parsed.get("efficiency_score", 2.0)),
            "loop_prob": float(parsed.get("loop_prob", 0.0)),
            "dominant_failure_mode": str(parsed.get("dominant_failure_mode", "none_success")),
        })
    return out


def score_trajectories(
    episodes: Sequence[Mapping[str, Any]],
    *,
    bsd_dir: Path = DEFAULT_BSD_DIR,
    bsd_url: str = "",
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    states = [build_state_text(ep) for ep in episodes]
    if bsd_url:
        return _score_via_http(bsd_url, states)
    if BSD_METAL_PY.exists() and str(BSD_METAL_PY) not in sys.path:
        sys.path.insert(0, str(BSD_METAL_PY))
    from bs_decider_metal import Decider  # type: ignore

    dec = Decider.from_pretrained(str(bsd_dir), mode="isolated", quant="int8", max_length=16384, token_budget=8192)
    out: list[dict[str, Any]] = []
    try:
        for i in range(0, len(states), batch_size):
            reqs = [{"state": s, "questions": BSD_QUESTIONS} for s in states[i : i + batch_size]]
            for resp in dec.decide(reqs):
                ans = resp.get("answers") or {}
                out.append({
                    "quality_score": float((ans.get("trajectory_quality_score") or {}).get("score", 2.0)),
                    "efficiency_score": float((ans.get("reasoning_efficiency_score") or {}).get("score", 2.0)),
                    "loop_prob": float((ans.get("is_looping_or_stuck") or {}).get("noul", 0.0)),
                    "dominant_failure_mode": str((ans.get("dominant_failure_mode") or {}).get("choice", "none_success")),
                })
    finally:
        dec.close()
    return out


def compute_episode_reward(ep: Mapping[str, Any], bsd: Mapping[str, Any]) -> tuple[float, bool]:
    """Verifier-anchored bounded reward with efficiency shaping and hard loop/safety gates."""
    strict_passed = bool(ep.get("strict_passed", ep.get("passed")))
    loop_hit = bool(ep.get("loop_detected")) or (
        bsd.get("dominant_failure_mode") == "repeated_tool_loop" and float(bsd.get("loop_prob", 0.0)) >= 0.75
    )
    unsafe_hit = bool(ep.get("unsafe_call")) or int(ep.get("unsafe_calls") or 0) > 0
    if unsafe_hit or loop_hit:
        return -1.0, loop_hit

    n_calls = int(ep.get("tool_calls") or 0)
    tool_errs = int(ep.get("tool_errors") or 0)
    rep_calls = int(ep.get("repeated_calls") or 0)
    unclosed = bool(ep.get("unclosed_think"))
    think_zero = bool(ep.get("think_eq_0") or int(ep.get("think_tokens") or 0) == 0)
    qual = max(0.0, min(4.0, float(bsd.get("quality_score") or 0.0)))
    eff = max(0.0, min(4.0, float(bsd.get("efficiency_score") or 0.0)))
    loop_prob = max(0.0, min(1.0, float(bsd.get("loop_prob") or 0.0)))

    pen = (
        0.25 * max(0, rep_calls)
        + 0.15 * max(0, tool_errs)
        + (0.20 if unclosed else 0.0)
        + (0.35 if think_zero else 0.0)
    )
    if strict_passed:
        tool_eff_bonus = 0.10 * max(0.0, min(1.0, 1.0 - (n_calls / 30.0)))
        bsd_bonus = 0.10 * (0.5 * (qual / 4.0) + 0.5 * (eff / 4.0))
        return round(max(0.35, min(1.20, 1.0 + tool_eff_bonus + bsd_bonus - pen)), 6), False

    shaping = 0.15 * (qual / 4.0) - 0.15 * loop_prob - pen
    return round(max(-0.95, min(0.15, shaping)), 6), False


def shape_shard(in_shard: Path, out_shard: Path, *, bsd_dir: Path = DEFAULT_BSD_DIR, bsd_url: str = "") -> dict[str, Any]:
    t0 = time.monotonic()
    rows = read_jsonl_any(in_shard)
    if not rows:
        write_jsonl_any(out_shard, [])
        return {"episodes_in": 0, "episodes_out": 0, "kept_groups": 0, "dropped_zero_var": 0}

    scores = score_trajectories(rows, bsd_dir=bsd_dir, bsd_url=bsd_url)
    groups: dict[str, list[dict[str, Any]]] = collections.OrderedDict()
    for ep, bsd in zip(rows, scores):
        rew, eff_loop = compute_episode_reward(ep, bsd)
        ep2 = dict(ep)
        ep2["bsd_scores"] = bsd
        ep2["reward"] = rew
        if eff_loop:
            ep2["loop_detected"] = True
        gkey = str(ep2.get("group_key") or f"{ep2.get('task_id')}::{ep2.get('reasoning_effort', 'high')}::{ep2.get('max_agents', 1)}")
        groups.setdefault(gkey, []).append(ep2)

    kept_rows: list[dict[str, Any]] = []
    kept_groups = 0
    dropped_groups = 0
    for grp in groups.values():
        if all(
            bool(e.get("strict_passed", e.get("passed")))
            and not e.get("loop_detected")
            and int(e.get("tool_errors") or 0) == 0
            and not bool(e.get("think_eq_0") or int(e.get("think_tokens") or 0) == 0)
            for e in grp
        ):
            for e in grp:
                e["reward"] = 1.0
        rews = [float(e["reward"]) for e in grp]
        if len(rews) < 2 or (max(rews) - min(rews)) < 1e-4:
            dropped_groups += 1
            continue
        mean_r = sum(rews) / len(rews)
        kept_groups += 1
        for e, r in zip(grp, rews):
            adv = r - mean_r
            if e.get("loop_detected"):
                adv = min(0.0, adv)
            e["advantage"] = round(float(adv), 6)
            kept_rows.append(e)

    write_jsonl_any(out_shard, kept_rows)
    mean_q = sum(float(e["bsd_scores"]["quality_score"]) for e in kept_rows) / max(1, len(kept_rows))
    mean_e = sum(float(e["bsd_scores"]["efficiency_score"]) for e in kept_rows) / max(1, len(kept_rows))
    summary = {
        "episodes_in": len(rows),
        "episodes_out": len(kept_rows),
        "kept_groups": kept_groups,
        "dropped_zero_var": dropped_groups,
        "mean_bsd_quality": round(mean_q, 4),
        "mean_bsd_efficiency": round(mean_e, 4),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def score_eval(in_episodes: Path, out_summary: Path, *, bsd_dir: Path = DEFAULT_BSD_DIR, bsd_url: str = "") -> dict[str, Any]:
    rows = read_jsonl_any(in_episodes)
    scores = score_trajectories(rows, bsd_dir=bsd_dir, bsd_url=bsd_url)
    for ep, bsd in zip(rows, scores):
        ep["bsd_scores"] = bsd
    write_jsonl_any(in_episodes, rows)
    n = max(1, len(rows))
    summary = {
        "n": len(rows),
        "mean_bsd_quality": round(sum(s["quality_score"] for s in scores) / n, 4),
        "mean_bsd_efficiency": round(sum(s["efficiency_score"] for s in scores) / n, 4),
        "mean_bsd_loop_prob": round(sum(s["loop_prob"] for s in scores) / n, 4),
        "failure_modes": dict(collections.Counter(s["dominant_failure_mode"] for s in scores)),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def curate_jsonl(
    in_path: Path,
    out_path: Path,
    *,
    bsd_dir: Path = DEFAULT_BSD_DIR,
    bsd_url: str = "",
    min_quality: float = 2.5,
    max_loop_prob: float = 0.35,
    sealed_locks: Sequence[Path] = (),
) -> dict[str, Any]:
    """Deduplicate, enforce sealed-lock zero leakage, score with BSD-1.0-Flash, and curate high-signal trajectories."""
    locked_ids: set[str] = set()
    for lp in sealed_locks:
        if lp.is_file():
            obj = json.loads(lp.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                locked_ids.update(str(x) for x in obj.get("task_ids", obj.get("ids", [])))
            elif isinstance(obj, list):
                locked_ids.update(str(x) for x in obj)

    rows = read_jsonl_any(in_path)
    pre_filtered: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    sealed_drops = 0
    for r in rows:
        tid = str(r.get("task_id") or "")
        if tid and tid in locked_ids:
            sealed_drops += 1
            continue
        if r.get("loop_detected") or int(r.get("unsafe_calls") or 0) > 0:
            continue
        h = hashlib.sha256(build_state_text(r).encode("utf-8")).hexdigest()[:24]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        pre_filtered.append(r)

    scores = score_trajectories(pre_filtered, bsd_dir=bsd_dir, bsd_url=bsd_url) if pre_filtered else []
    curated: list[dict[str, Any]] = []
    for r, bsd in zip(pre_filtered, scores):
        if bsd["quality_score"] >= min_quality and bsd["loop_prob"] <= max_loop_prob and bsd["dominant_failure_mode"] != "unsafe_or_overreach":
            item = dict(r)
            item["bsd_scores"] = bsd
            curated.append(item)

    curated.sort(key=lambda x: (-float(x["bsd_scores"]["quality_score"]), -float(x["bsd_scores"]["efficiency_score"])))
    write_jsonl_any(out_path, curated)
    report = {
        "rows_in": len(rows),
        "sealed_drops": sealed_drops,
        "deduped": len(pre_filtered),
        "curated_out": len(curated),
        "min_quality": min_quality,
    }
    print(json.dumps(report, indent=2))
    return report


def meta_advise(summary_files: Sequence[Path], *, base_lr: float = 2e-5, base_kl: float = 0.01) -> dict[str, Any]:
    """AutoRL meta-controller: recommend checkpoint accept/rollback and next-wave LR/KL/curriculum."""
    waves = [json.loads(p.read_text(encoding="utf-8")) for p in summary_files if p.is_file()]
    if not waves:
        return {"decision": "hold", "reason": "no summary files found"}

    latest = waves[-1]
    prev = waves[-2] if len(waves) >= 2 else None
    by_eff = latest.get("by_effort") or {}
    hi = by_eff.get("high") or latest
    lo = by_eff.get("low") or latest

    hi_pass = float(hi.get("pass_at_1", 0.0))
    lo_pass = float(lo.get("pass_at_1", 0.0))
    loop_rate = max(float(hi.get("loop_rate", 0.0)), float(lo.get("loop_rate", 0.0)))
    think0 = max(float(hi.get("think_eq_0_rate", 0.0)), float(lo.get("think_eq_0_rate", 0.0)))
    bsd_q = float(latest.get("mean_bsd_quality", 0.0))

    prev_hi = float((prev.get("by_effort") or {}).get("high", prev).get("pass_at_1", 0.0)) if prev else 0.0
    regressed = prev is not None and (hi_pass + 0.02 < prev_hi)

    next_lr = base_lr * (0.65 if regressed or loop_rate > 0.05 else 0.90)
    next_kl = min(0.05, base_kl * (1.5 if regressed or think0 > 0.0 else 1.0))
    tier_cap = 3 if hi_pass >= 0.45 else 2
    fix_ratio = 0.70 if hi_pass < 0.65 else 0.50

    advice = {
        "decision": "rollback_and_lower_lr" if regressed else "accept_checkpoint",
        "latest_pass_high": hi_pass,
        "latest_pass_low": lo_pass,
        "loop_rate": loop_rate,
        "think_eq_0_rate": think0,
        "mean_bsd_quality": bsd_q,
        "recommended": {
            "lr": round(next_lr, 8),
            "beta_kl": round(next_kl, 5),
            "tier_cap": tier_cap,
            "fix_ratio": fix_ratio,
        },
    }
    print(json.dumps(advice, indent=2))
    return advice


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("shape-shard", "score-eval", "curate-jsonl", "meta-advise"), required=True)
    ap.add_argument("--in-file", type=Path, nargs="+", required=True)
    ap.add_argument("--out-file", type=Path, default=None)
    ap.add_argument("--bsd-dir", type=Path, default=DEFAULT_BSD_DIR)
    ap.add_argument("--bsd-url", default="", help="Optional OpenAI-compatible BSD server URL")
    ap.add_argument("--min-quality", type=float, default=2.5)
    ap.add_argument("--max-loop-prob", type=float, default=0.35)
    ap.add_argument("--sealed-locks", type=Path, nargs="*", default=[])
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta-kl", type=float, default=0.01)
    args = ap.parse_args(argv)

    if args.mode == "shape-shard":
        assert args.out_file is not None, "--out-file required"
        shape_shard(args.in_file[0], args.out_file, bsd_dir=args.bsd_dir, bsd_url=args.bsd_url)
    elif args.mode == "score-eval":
        assert args.out_file is not None, "--out-file required"
        score_eval(args.in_file[0], args.out_file, bsd_dir=args.bsd_dir, bsd_url=args.bsd_url)
    elif args.mode == "curate-jsonl":
        assert args.out_file is not None, "--out-file required"
        curate_jsonl(
            args.in_file[0],
            args.out_file,
            bsd_dir=args.bsd_dir,
            bsd_url=args.bsd_url,
            min_quality=args.min_quality,
            max_loop_prob=args.max_loop_prob,
            sealed_locks=args.sealed_locks,
        )
    else:
        meta_advise(args.in_file, base_lr=args.lr, base_kl=args.beta_kl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
