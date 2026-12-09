#!/usr/bin/env python3
"""Band-filtering & stratified wave sampling for Qwen4-35B-A3B bscode RL."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any

_SCRIPT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SEALED_FILENAMES = (
    "custom_sealed_eval.lock.json",
    "ultraterminal_sealed_eval.lock.json",
    "ultraterminal_hard_dev75.jsonl",
    "ultraterminal_hard_dev75.lock.json",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _norm_sha256(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).casefold().encode("utf-8")).hexdigest()


def _row_hashes(row: dict[str, Any]) -> set[str]:
    hashes: set[str] = set()
    for key in ("norm_content_sha256", "content_sha256"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            hashes.add(val.strip())
    for key in ("prompt", "instruction", "prompt_text"):
        txt = row.get(key)
        if isinstance(txt, str) and txt.strip():
            hashes.add(_norm_sha256(txt))
    return hashes


def _row_ids(row: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    tid = str(row.get("task_id") or "").strip()
    raw = str(row.get("raw_task_id") or tid.removeprefix("ut:")).strip()
    if tid:
        ids.add(tid)
        ids.add(tid.removeprefix("ut:"))
    if raw:
        ids.add(raw)
        ids.add(f"ut:{raw}")
    return ids


def _collect_ids_and_hashes(paths: list[Path]) -> tuple[set[str], set[str]]:
    """Load `(task_ids, norm_hashes)` from `.jsonl`, `.jsonl.gz`, or `.lock.json` files."""
    ids: set[str] = set()
    hashes: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        if path.name.endswith(".json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            items = doc if isinstance(doc, list) else (doc.get("tasks") or doc.get("task_ids") or [])
            rows = [x if isinstance(x, dict) else {"task_id": str(x)} for x in items]
        else:
            rows = _read_jsonl(path)
        for r in rows:
            ids.update(_row_ids(r))
            hashes.update(_row_hashes(r))
    return ids, hashes


def _discover_default_sealed_paths(extra_dirs: list[Path]) -> list[Path]:
    search_dirs: list[Path] = []
    for d in [
        *extra_dirs,
        _SCRIPT_ROOT / "tasks",
        _SCRIPT_ROOT / "tasks" / "ultraterminal",
        _SCRIPT_ROOT / "tasks" / "ultraterminal_hard",
        Path("/content/tasks"),
        Path("/content/ut_hard"),
    ]:
        if d.is_dir() and d not in search_dirs:
            search_dirs.append(d)

    found: list[Path] = []
    for d in search_dirs:
        for fn in _DEFAULT_SEALED_FILENAMES:
            cand = d / fn
            if cand.is_file() and cand not in found:
                found.append(cand)
    return found


def _stratum(t: dict[str, Any]) -> str:
    pool = t.get("pool")
    if pool:
        return f"ut:{pool}"
    mag = int(t.get("max_agents") or 1)
    return f"custom:a{mag}"


def _replay_bucket(t: dict[str, Any]) -> str:
    if t.get("pool"):
        return f"ut:{t['pool']}"
    if t.get("family"):
        return str(t["family"])
    return _stratum(t)


def _is_hard_replay(t: dict[str, Any]) -> bool:
    fam = str(t.get("family") or "")
    pool = str(t.get("pool") or "")
    mag = int(t.get("max_agents") or 1)
    return (
        fam.startswith("custom_hard")
        or fam in ("custom_team3", "custom_team4_audit")
        or pool in ("coding_additions", "cyber_authorization", "mimo_code", "mimo_cyber", "tmax_13k", "mimo_terminal")
        or mag >= 3
    )


def _round_robin_pick(
    rows: list[dict[str, Any]],
    limit: int,
    rng: random.Random,
    *,
    key_fn,
    seen_ids: set[str],
    rotate_keys: int = 0,
    prefer_hard: bool = False,
) -> list[dict[str, Any]]:
    if limit <= 0 or not rows:
        return []
    by_k: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_k[key_fn(r)].append(r)

    keys = sorted(by_k.keys())
    if prefer_hard:
        # Order harder buckets first while still rotating round-robin across all families.
        keys.sort(key=lambda k: (0 if any(_is_hard_replay(x) for x in by_k[k]) else 1, k))
    if keys and rotate_keys:
        shift = rotate_keys % len(keys)
        keys = keys[shift:] + keys[:shift]

    for k in keys:
        if prefer_hard:
            hard = [x for x in by_k[k] if _is_hard_replay(x)]
            rest = [x for x in by_k[k] if not _is_hard_replay(x)]
            rng.shuffle(hard)
            rng.shuffle(rest)
            by_k[k] = hard + rest
        else:
            rng.shuffle(by_k[k])

    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        progressed = False
        for k in keys:
            if len(picked) >= limit:
                break
            if idx < len(by_k[k]):
                cand = by_k[k][idx]
                c_ids = _row_ids(cand)
                if not (c_ids & seen_ids):
                    picked.append(cand)
                    seen_ids.update(c_ids)
                progressed = True
        if not progressed:
            break
        idx += 1
    return picked


def build_pool_96(all_train: Path, out_jsonl: Path, seed: int = 42) -> None:
    rows = _read_jsonl(all_train)
    by_s: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_s[_stratum(r)].append(r)

    rng = random.Random(seed)
    for k in by_s:
        rng.shuffle(by_s[k])

    quotas = {
        "ut:coding_additions": 11,
        "ut:business_automation": 15,
        "ut:knowledge_work": 15,
        "ut:cyber_authorization": 25,
        "custom:a1": 10,
        "custom:a2": 8,
        "custom:a3": 6,
        "custom:a4": 6,
    }
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sk, q in quotas.items():
        for r in by_s.get(sk, [])[:q]:
            if r["task_id"] not in seen:
                picked.append(r)
                seen.add(r["task_id"])
    for r in rows:
        if len(picked) >= 96:
            break
        if r["task_id"] not in seen:
            picked.append(r)
            seen.add(r["task_id"])

    rng.shuffle(picked)
    _write_jsonl(out_jsonl, picked)
    print(json.dumps({"pool_96_count": len(picked), "strata": dict(collections.Counter(_stratum(r) for r in picked))}, indent=2))


def band_filter(all_train: Path, rollout_gz: Path, out_jsonl: Path, *, min_tasks: int = 48, seed: int = 42) -> None:
    tasks = {r["task_id"]: r for r in _read_jsonl(all_train)}
    eps = _read_jsonl(rollout_gz)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in eps:
        by_task[str(e["task_id"])].append(e)

    kept_ids: list[str] = []
    easy_ids: list[str] = []
    hard_keep_ids: list[str] = []
    dead_ids: list[str] = []

    for tid, grp in by_task.items():
        n = len(grp)
        passes = sum(1 for e in grp if e.get("passed"))
        mean_calls = sum(int(e.get("tool_calls") or 0) for e in grp) / max(1, n)
        mean_q = sum(float((e.get("bsd_scores") or {}).get("quality_score") or 0.0) for e in grp) / max(1, n)
        if 0 < passes < n:
            kept_ids.append(tid)
        elif passes == n:
            easy_ids.append(tid)
        else:
            if mean_q >= 1.5 or mean_calls >= 3.0:
                hard_keep_ids.append(tid)
            else:
                dead_ids.append(tid)

    selected_ids = list(kept_ids) + list(hard_keep_ids)
    seen = set(selected_ids) | set(easy_ids) | set(dead_ids)

    unseen = [tid for tid in tasks if tid not in seen]
    rng = random.Random(seed)
    rng.shuffle(unseen)
    for tid in unseen:
        if len(selected_ids) >= min_tasks:
            break
        selected_ids.append(tid)

    out_rows = [tasks[tid] for tid in selected_ids if tid in tasks]
    rng.shuffle(out_rows)
    _write_jsonl(out_jsonl, out_rows)
    summary = {
        "evaluated_tasks": len(by_task),
        "mixed_pass_fail": len(kept_ids),
        "all_pass_dropped": len(easy_ids),
        "zero_pass_partial_kept": len(hard_keep_ids),
        "zero_pass_dead_dropped": len(dead_ids),
        "unseen_topped_up": max(0, len(out_rows) - len(kept_ids) - len(hard_keep_ids)),
        "total_filtered": len(out_rows),
        "strata": dict(collections.Counter(_stratum(r) for r in out_rows)),
    }
    print(json.dumps(summary, indent=2))


def sample_wave(
    pool_jsonl: Path,
    out_jsonl: Path,
    *,
    n: int = 24,
    wave: int = 2,
    ut_hard_jsonl: Path | None = None,
    ut_hard_ratio: float = 0.75,
    exclude_jsonl: list[Path] | None = None,
    sealed_locks: list[Path] | None = None,
) -> dict[str, Any]:
    if not (0.0 <= ut_hard_ratio <= 1.0):
        raise ValueError(f"--ut-hard-ratio must be in [0.0, 1.0], got {ut_hard_ratio}")

    extra_dirs = [pool_jsonl.parent]
    if ut_hard_jsonl is not None:
        extra_dirs.append(ut_hard_jsonl.parent)
    sealed_paths = list(sealed_locks) if sealed_locks else _discover_default_sealed_paths(extra_dirs)
    sealed_ids, sealed_hashes = _collect_ids_and_hashes(sealed_paths)
    excl_ids, excl_hashes = _collect_ids_and_hashes(list(exclude_jsonl or []))

    def _is_sealed(row: dict[str, Any]) -> bool:
        return (
            row.get("pool") == "dev_panel_100"
            or bool(_row_ids(row) & sealed_ids)
            or bool(_row_hashes(row) & sealed_hashes)
        )

    def _is_excluded(row: dict[str, Any]) -> bool:
        return bool(_row_ids(row) & excl_ids) or bool(_row_hashes(row) & excl_hashes)

    replay_rows = [r for r in _read_jsonl(pool_jsonl) if not _is_sealed(r)]

    if ut_hard_jsonl is None:
        # Backwards-compatible path: stratified round-robin across --pool-jsonl only.
        rng = random.Random(1000 + wave)
        seen_ids: set[str] = set()
        fresh_replay = [r for r in replay_rows if not _is_excluded(r)]
        fallback_replay = [r for r in replay_rows if _is_excluded(r)]
        picked = _round_robin_pick(fresh_replay, n, rng, key_fn=_stratum, seen_ids=seen_ids)
        if len(picked) < n and fallback_replay:
            picked.extend(_round_robin_pick(fallback_replay, n - len(picked), rng, key_fn=_stratum, seen_ids=seen_ids))
        rng.shuffle(picked)
        for r in picked:
            assert not _is_sealed(r), f"Sealed or dev_panel_100 task leaked into wave: {r.get('task_id')}"
        _write_jsonl(out_jsonl, picked)
        summary = {
            "wave": wave,
            "count": len(picked),
            "strata": dict(collections.Counter(_stratum(r) for r in picked)),
        }
        print(json.dumps(summary, indent=2))
        return summary

    # Mixed UltraTerminal-Hard wave: `ut_hard_ratio` from ut_hard_jsonl (stratified across pools),
    # remaining `1 - ut_hard_ratio` from pool_jsonl as hard Marauder/UT replay.
    hard_rows = [r for r in _read_jsonl(ut_hard_jsonl) if not _is_sealed(r)]
    rng = random.Random(wave)
    seen_ids = set()

    n_hard = max(0, min(n, round(n * ut_hard_ratio)))
    n_replay = n - n_hard

    fresh_hard = [r for r in hard_rows if not _is_excluded(r)]
    fallback_hard = [r for r in hard_rows if _is_excluded(r)]
    hard_picked = _round_robin_pick(
        fresh_hard,
        n_hard,
        rng,
        key_fn=lambda r: str(r.get("pool") or "unknown"),
        seen_ids=seen_ids,
        rotate_keys=wave,
    )
    if len(hard_picked) < n_hard and fallback_hard:
        hard_picked.extend(
            _round_robin_pick(
                fallback_hard,
                n_hard - len(hard_picked),
                rng,
                key_fn=lambda r: str(r.get("pool") or "unknown"),
                seen_ids=seen_ids,
                rotate_keys=wave,
            )
        )

    fresh_replay = [r for r in replay_rows if not _is_excluded(r)]
    fallback_replay = [r for r in replay_rows if _is_excluded(r)]
    replay_target = n - len(hard_picked)
    replay_picked = _round_robin_pick(
        fresh_replay,
        replay_target,
        rng,
        key_fn=_replay_bucket,
        seen_ids=seen_ids,
        rotate_keys=wave,
        prefer_hard=True,
    )
    if len(replay_picked) < replay_target and fallback_replay:
        replay_picked.extend(
            _round_robin_pick(
                fallback_replay,
                replay_target - len(replay_picked),
                rng,
                key_fn=_replay_bucket,
                seen_ids=seen_ids,
                rotate_keys=wave,
                prefer_hard=True,
            )
        )

    # If replay couldn't fill its quota, top up from remaining UT-Hard tasks.
    picked = hard_picked + replay_picked
    if len(picked) < n:
        extra_hard = _round_robin_pick(
            fresh_hard + fallback_hard,
            n - len(picked),
            rng,
            key_fn=lambda r: str(r.get("pool") or "unknown"),
            seen_ids=seen_ids,
            rotate_keys=wave,
        )
        hard_picked.extend(extra_hard)
        picked = hard_picked + replay_picked

    rng.shuffle(picked)
    for r in picked:
        assert not _is_sealed(r), f"Sealed or dev_panel_100 task leaked into wave: {r.get('task_id')}"

    _write_jsonl(out_jsonl, picked)
    summary = {
        "wave": wave,
        "count": len(picked),
        "ut_hard_count": len(hard_picked),
        "replay_count": len(replay_picked),
        "ut_hard_ratio_actual": round(len(hard_picked) / max(1, len(picked)), 4),
        "ut_hard_pools": dict(collections.Counter(str(r.get("pool") or "unknown") for r in hard_picked)),
        "replay_buckets": dict(collections.Counter(_replay_bucket(r) for r in replay_picked)),
        "strata": dict(collections.Counter(_stratum(r) for r in picked)),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pool-96")
    p1.add_argument("--all-train", type=Path, required=True)
    p1.add_argument("--out-jsonl", type=Path, required=True)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("band-filter")
    p2.add_argument("--all-train", type=Path, required=True)
    p2.add_argument("--rollout-gz", type=Path, required=True)
    p2.add_argument("--out-jsonl", type=Path, required=True)
    p2.add_argument("--min-tasks", type=int, default=48)
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("sample-wave")
    p3.add_argument("--pool-jsonl", type=Path, required=True)
    p3.add_argument("--out-jsonl", type=Path, required=True)
    p3.add_argument("--n", type=int, default=24)
    p3.add_argument("--wave", type=int, default=2)
    p3.add_argument("--ut-hard-jsonl", type=Path, default=None)
    p3.add_argument("--ut-hard-ratio", type=float, default=0.75)
    p3.add_argument("--exclude-jsonl", type=Path, nargs="+", action="extend", default=None)
    p3.add_argument("--sealed-locks", type=Path, nargs="+", action="extend", default=None)

    args = ap.parse_args()
    if args.cmd == "pool-96":
        build_pool_96(args.all_train, args.out_jsonl, seed=args.seed)
    elif args.cmd == "band-filter":
        band_filter(args.all_train, args.rollout_gz, args.out_jsonl, min_tasks=args.min_tasks, seed=args.seed)
    else:
        sample_wave(
            args.pool_jsonl,
            args.out_jsonl,
            n=args.n,
            wave=args.wave,
            ut_hard_jsonl=args.ut_hard_jsonl,
            ut_hard_ratio=args.ut_hard_ratio,
            exclude_jsonl=args.exclude_jsonl,
            sealed_locks=args.sealed_locks,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
