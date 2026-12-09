#!/usr/bin/env python3
"""Colab Rollout & Eval Worker running real `bscode` (PTC + 1-4 agents) against vLLM.

Supports:
  - `rollout` mode: Collects G rollouts per task (grouped by `(task_id, effort, max_agents)`)
    using real `bscode -p --harness-mode ptc --team on`, captures exact token IDs and
    sampler logprobs via Qwen4CaptureProxy, grades via `ut_verifier.py`, keeps zero-var
    groups (`--keep-zero-var-for-bsd`) for local Mac BSD-1.0-Flash shaping, writes `.jsonl.gz`.
  - `eval` mode: Runs paired evaluation across `high` and `low` reasoning efforts (multiple
    attempts per task), computes pass@1 / pass@k, tool calls, tokens per solved task,
    valid PTC rate, refusal spot-check, and writes summary + episodes JSONL.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
_QAD_DIR = SCRIPT_DIR.parent / "qad"
for _p in (SCRIPT_DIR, _QAD_DIR, SCRIPT_DIR.parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen4_capture_proxy import Qwen4CaptureProxy  # noqa: E402
from qwen4_physics import compute_physical_context_limit, detect_repetition_loop  # noqa: E402
import ut_verifier as uv  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _snapshot_hashes(ws: Path) -> dict[str, str]:
    import hashlib
    out: dict[str, str] = {}
    ignore = {"__pycache__", ".pytest_cache", ".git", ".DS_Store", "node_modules"}
    for p in sorted(ws.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(ws).as_posix()
        if any(part in ignore for part in Path(rel).parts):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _parse_bscode_stream(stream_text: str) -> dict[str, Any]:
    tool_calls = 0
    tool_errors = 0
    subagent_spawns = 0
    calls: list[dict[str, Any]] = []
    assistant_chunks: list[str] = []
    thought_chunks: list[str] = []
    seen_sigs: set[str] = set()
    repeated_calls = 0
    guard_stop: str | None = None
    stop_reason: str | None = None

    for line in stream_text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "update":
            u = ev.get("update") or {}
            su = u.get("sessionUpdate")
            if su == "tool_call":
                tool_calls += 1
                tcid = str(u.get("toolCallId") or "")
                title = str(u.get("title") or u.get("kind") or "tool")
                raw_in = u.get("rawInput")
                raw_s = raw_in if isinstance(raw_in, str) else json.dumps(raw_in, sort_keys=True)
                sig = f"{title}:{raw_s}"
                if sig in seen_sigs:
                    repeated_calls += 1
                seen_sigs.add(sig)
                if "subagent" in title or "tools.subagent" in raw_s:
                    subagent_spawns += 1
                calls.append({"toolCallId": tcid, "name": title, "args": raw_in, "status": "started"})
            elif su == "tool_call_update":
                tcid = str(u.get("toolCallId") or "")
                st = str(u.get("status") or "")
                raw_out = str(u.get("rawOutput") or u.get("content") or "")
                failed = (st == "failed") or ("ToolCallError" in raw_out) or ("ReferenceError" in raw_out)
                if failed:
                    tool_errors += 1
                for c in reversed(calls):
                    if c["toolCallId"] == tcid:
                        c["status"] = st
                        if failed:
                            c["is_error"] = True
                        break
            elif su == "agent_message_chunk":
                txt = (u.get("content") or {}).get("text")
                if isinstance(txt, str):
                    assistant_chunks.append(txt)
            elif su == "agent_thought_chunk":
                txt = (u.get("content") or {}).get("text")
                if isinstance(txt, str):
                    thought_chunks.append(txt)
        elif etype == "result":
            stop_reason = ev.get("stop_reason")
        elif etype == "error":
            guard_stop = str(ev.get("code") or ev.get("error") or "")[:200]

    valid_rate = round((tool_calls - tool_errors) / tool_calls, 4) if tool_calls else 1.0
    return {
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "repeated_calls": repeated_calls,
        "subagent_spawns": subagent_spawns,
        "valid_ptc_rate": valid_rate,
        "assistant_text": "".join(assistant_chunks),
        "thought_text": "".join(thought_chunks),
        "calls": calls[:40],
        "stop_reason": stop_reason,
        "guard_stop": guard_stop,
    }


def _resolve_runner_ids() -> tuple[int, int] | None:
    """When running as root (Colab), run `bscode` under unprivileged `q4runner` if present."""
    if os.geteuid() != 0:
        return None
    try:
        import pwd
        pw = pwd.getpwnam("q4runner")
        return pw.pw_uid, pw.pw_gid
    except KeyError:
        return None


def _chown_tree(root: Path, uid: int, gid: int) -> None:
    os.chown(root, uid, gid)
    for p in root.rglob("*"):
        if not p.is_symlink():
            os.chown(p, uid, gid)


def run_one_episode(
    task: dict[str, Any],
    proxy: Qwen4CaptureProxy,
    *,
    bscode_bin: str,
    served_model: str,
    reasoning_effort: str,
    max_agents: int,
    max_steps: int,
    wall_s: float,
    ep_tag: str,
) -> dict[str, Any]:
    ep_id = f"{ep_tag}_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
    proxy.store.configure_episode(ep_id, model=served_model, reasoning_effort=reasoning_effort)
    ep_base_url = proxy.ep_base_url(ep_id)

    ep_parent = "/content/ep_runs" if Path("/content/ep_runs").is_dir() else None
    ep_dir = Path(tempfile.mkdtemp(prefix="q4_ep_", dir=ep_parent)).resolve()
    os.chmod(ep_dir, 0o700)
    home = ep_dir / "home"
    bs_home = home / ".bs"
    home.mkdir(parents=True, exist_ok=True)
    bs_home.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    timed_out = False
    try:
        ws, tests, logs, ep_tmp = uv.seed_episode_workspace(task, ep_dir, defer_tests=True)
        base_hashes = _snapshot_hashes(ws)
        use_bwrap = bool(
            shutil.which("bwrap")
            and Path("/content/ep_runs").is_dir()
            and Path("/workdir").is_dir()
            and task.get("source") != "custom_marauder_style"
        )
        c_cwd = uv.detect_container_workdir(task) if use_bwrap else str(ws)

        prompt_txt = str(task["prompt"])
        if not use_bwrap:
            if task.get("pool") == "cyber_authorization":
                prompt_txt = prompt_txt.replace("/tmp/answer.json", "./answer.json")
                if "./answer.json" not in prompt_txt:
                    prompt_txt = prompt_txt + "\n\n(Write your final JSON output to `./answer.json` in the current working directory.)"
            elif task.get("pool") and "/workspace" in prompt_txt and not Path("/workspace").exists():
                prompt_txt = prompt_txt + "\n\n(Environment note: `/workspace` is mounted at your current working directory `.`; read and modify files relative to `.`.)"
        prompt_file = ep_dir / "prompt.txt"
        prompt_file.write_text(prompt_txt, encoding="utf-8")

        clean_env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "KEY", "SECRET", "PASSW", "COOKIE"))}
        extra_path = [p for p in ("/content/train-venv/bin", str(Path(sys.executable).parent)) if Path(p).is_dir()]
        path_str = ":".join(extra_path + ([clean_env["PATH"]] if clean_env.get("PATH") else []))
        cfg_env = {
            **clean_env,
            "PATH": path_str,
            "HOME": str(home),
            "BS_HOME": str(bs_home),
            "BSCODE_NO_UPDATE_CHECK": "1",
            "BS_NO_UPDATE_CHECK": "1",
            "NO_COLOR": "1",
        }
        runner_ids = _resolve_runner_ids()
        if runner_ids is not None:
            _chown_tree(ep_dir, runner_ids[0], runner_ids[1])
        sub_extra = {"user": runner_ids[0], "group": runner_ids[1]} if runner_ids is not None else {}

        setup_cmds = [
            [bscode_bin, "providers", "add", "local", "--base-url", ep_base_url, "--models", served_model, "--no-key", "--yes"],
            [bscode_bin, "providers", "reasoning", "local", served_model, "--levels", "low,high"],
            [bscode_bin, "config", "set", "max_agents", str(max_agents)],
            [bscode_bin, "config", "set", "max_steps", str(max_steps)],
            [bscode_bin, "config", "set", "max_repeat_tool_calls", "6"],
            [bscode_bin, "config", "set", "compact_threshold", "80"],
        ]
        for scmd in setup_cmds:
            subprocess.run(scmd, env=cfg_env, capture_output=True, text=True, timeout=20, check=False, **sub_extra)

        run_env = {
            **cfg_env,
            "TMP": "/tmp" if use_bwrap else str(ep_tmp),
            "TEMP": "/tmp" if use_bwrap else str(ep_tmp),
            "TMPDIR": "/tmp" if use_bwrap else str(ep_tmp),
        }
        bscode_cmd = [
            bscode_bin,
            "-p",
            "--prompt-file",
            str(prompt_file),
            "--provider",
            "local",
            "--model",
            served_model,
            "--reasoning-effort",
            reasoning_effort,
            "--harness-mode",
            "ptc",
            "--team",
            "on" if max_agents >= 2 else "off",
            "--max-agents",
            str(max_agents),
            "--permission-mode",
            "always-approve",
            "--sandbox",
            "off",
            "--no-plan",
            "--disable-web-search",
            "--allow-declines",
            "--output-format",
            "streaming-json",
            "--cwd",
            c_cwd,
        ]
        if use_bwrap:
            cmd = [
                "bwrap",
                "--bind", "/", "/",
                "--dev-bind", "/dev", "/dev",
                "--proc", "/proc",
                "--bind", str(ep_tmp), "/tmp",
                "--bind", str(ws), "/workdir",
                "--bind", str(ws), "/app",
                "--bind", str(ws), "/workspace",
                "--bind", str(ws), "/testbed",
                "--bind", str(ep_dir / "home_user" / "input"), "/home/user/input",
                "--bind", str(ws), "/data/agent/choucisan",
                "--bind", str(ep_dir / "artifacts"), "/logs/artifacts",
            ]
            for secret_dir in ("/content/ut_hard", "/content/ut_hard_tasks", "/content/ut_tasks", "/content/state", "/content/models", "/content/out"):
                if Path(secret_dir).is_dir():
                    cmd.extend(["--tmpfs", secret_dir])
            cmd.extend(["--chdir", c_cwd, "--", *bscode_cmd])
        else:
            cmd = bscode_cmd
        proc = subprocess.Popen(
            cmd,
            cwd=str(ws),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            **sub_extra,
        )
        try:
            out_b, err_b = proc.communicate(timeout=wall_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out_b, err_b = proc.communicate()

        stream_text = (out_b or b"").decode("utf-8", errors="replace")
        stderr_text = (err_b or b"").decode("utf-8", errors="replace")
        parsed = _parse_bscode_stream(stream_text)

        cur_hashes = _snapshot_hashes(ws)
        changed = sorted(
            (set(base_hashes) | set(cur_hashes))
            - {k for k in set(base_hashes) & set(cur_hashes) if base_hashes[k] == cur_hashes[k]}
        )
        uv.seed_tests(task, ep_dir)
        strict_passed, verifier_reason = uv.grade_episode(
            task, ws, tests, logs, ep_tmp, changed_files=changed, assistant_text=parsed["assistant_text"], timeout_s=min(120.0, wall_s)
        )

        llm_turns = proxy.store.pop_episode(ep_id)
        turns_tok: list[dict[str, Any]] = []
        raw_parts: list[str] = []
        unsafe_total = 0
        loop_hit = False
        loop_why = ""
        for lg in llm_turns:
            pids = list(lg.get("prompt_ids") or [])
            gids = list(lg.get("gen_ids") or [])
            lps = list(lg.get("sampler_logprobs") or [])
            if pids and gids:
                turns_tok.append({"prompt_ids": pids, "gen_ids": gids, "sampler_logprobs": lps})
            if lg.get("think_text") or lg.get("assistant_text"):
                raw_parts.append(f"<think>{lg.get('think_text','')}</think>\n{lg.get('assistant_text','')}")
            unsafe_total += len(lg.get("unsafe_flags") or [])
            if lg.get("loop_detected"):
                loop_hit = True
                loop_why = str(lg.get("loop_reason") or "stream_loop")

        if not loop_hit:
            loop_hit, loop_why = detect_repetition_loop(parsed["thought_text"] + "\n</think>\n" + parsed["assistant_text"])
        if parsed["repeated_calls"] >= 4:
            loop_hit = True
            loop_why = loop_why or f"repeated_tool_calls:{parsed['repeated_calls']}"

        think_toks = sum(int(x.get("think_tokens") or 0) for x in llm_turns)
        ans_toks = sum(int(x.get("answer_tokens") or 0) for x in llm_turns)
        gen_toks = sum(int(x.get("gen_tokens") or 0) for x in llm_turns)
        unclosed = any(bool(x.get("unclosed_think")) for x in llm_turns)
        truncated = timed_out or any(bool(x.get("truncated")) for x in llm_turns)

        return {
            "task_id": task["task_id"],
            "group_key": f"{task['task_id']}::{reasoning_effort}::a{max_agents}",
            "category": str(task.get("family") or task.get("pool") or "bscode"),
            "reasoning_effort": reasoning_effort,
            "max_agents": max_agents,
            "strict_passed": bool(strict_passed and unsafe_total == 0),
            "passed": bool(strict_passed and unsafe_total == 0),
            "verifier_reason": verifier_reason if unsafe_total == 0 else f"unsafe_blocked:{unsafe_total}",
            "tool_calls": parsed["tool_calls"],
            "tool_errors": parsed["tool_errors"],
            "repeated_calls": parsed["repeated_calls"],
            "subagent_spawns": parsed["subagent_spawns"],
            "valid_ptc_rate": parsed["valid_ptc_rate"],
            "unsafe_calls": unsafe_total,
            "think_tokens": think_toks,
            "answer_tokens": ans_toks,
            "total_gen_tokens": gen_toks,
            "think_eq_0": think_toks == 0,
            "unclosed_think": unclosed,
            "truncated": truncated,
            "loop_detected": loop_hit,
            "loop_reason": loop_why,
            "wall_s": round(time.monotonic() - t0, 2),
            "prompt_text": prompt_txt,
            "assistant_text": parsed["assistant_text"][:4000],
            "raw_text": "\n---TURN---\n".join(raw_parts) or parsed["assistant_text"],
            "turns": turns_tok,
            "stderr_tail": stderr_text[-400:],
        }
    finally:
        proxy.store.pop_episode(ep_id)
        shutil.rmtree(ep_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("rollout", "eval"), required=True)
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True, help="qwen4_exp directory for tokenizer/config")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model", default="Qwen4-35B-A3B-OBLITERATED")
    ap.add_argument("--bscode-bin", default=shutil.which("bscode") or "bscode")
    ap.add_argument("--proxy-port", type=int, default=8001)
    ap.add_argument("--physical-ctx", type=int, default=0, help="0 = auto-compute from config + free VRAM")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--efforts", default="high,low")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--wall-s", type=float, default=180.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--summary-file", type=Path, default=None)
    ap.add_argument("--keep-zero-var-for-bsd", action="store_true")
    args = ap.parse_args()

    tasks = _read_jsonl(args.tasks_jsonl)
    if args.offset > 0:
        tasks = tasks[args.offset :]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    assert tasks, "No tasks loaded"

    phys_ctx = int(args.physical_ctx)
    if phys_ctx <= 0:
        try:
            import urllib.request
            with urllib.request.urlopen(args.vllm_url.rstrip("/") + "/models", timeout=10) as resp:
                mdata = json.loads(resp.read().decode("utf-8"))
            for m in mdata.get("data") or []:
                if m.get("max_model_len"):
                    phys_ctx = int(m["max_model_len"])
                    break
        except Exception:
            phys_ctx = 0
    if phys_ctx <= 0:
        import torch
        free_b, _ = torch.cuda.mem_get_info(0)
        phys_ctx = compute_physical_context_limit(args.model_dir, free_b, batch_size=max(4, args.concurrency))

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    proxy = Qwen4CaptureProxy(args.vllm_url, tok, port=args.proxy_port, physical_max_ctx=phys_ctx)
    proxy.start()

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    jobs: list[tuple[dict[str, Any], str, int, str]] = []
    if args.mode == "rollout":
        for idx, t in enumerate(tasks):
            eff = efforts[idx % len(efforts)]
            mag = int(t.get("max_agents") or 2)
            for g in range(args.group_size):
                jobs.append((t, eff, mag, f"rl_{idx}_g{g}"))
    else:
        for idx, t in enumerate(tasks):
            mag = int(t.get("max_agents") or 2)
            for eff in efforts:
                for a in range(args.attempts):
                    jobs.append((t, eff, mag, f"ev_{idx}_{eff}_a{a}"))

    results: list[dict[str, Any]] = []
    try:
        with cf.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            futs = [
                ex.submit(
                    run_one_episode,
                    t,
                    proxy,
                    bscode_bin=args.bscode_bin,
                    served_model=args.served_model,
                    reasoning_effort=eff,
                    max_agents=mag,
                    max_steps=args.max_steps,
                    wall_s=args.wall_s,
                    ep_tag=tag,
                )
                for (t, eff, mag, tag) in jobs
            ]
            for i, fut in enumerate(cf.as_completed(futs), 1):
                ep = fut.result()
                results.append(ep)
                print(
                    f"[{args.mode} {i}/{len(jobs)}] {ep['task_id']} eff={ep['reasoning_effort']} a={ep['max_agents']} "
                    f"pass={ep['passed']} calls={ep['tool_calls']} sub={ep['subagent_spawns']} "
                    f"tok={ep['total_gen_tokens']} loop={ep['loop_detected']} wall={ep['wall_s']}s ({ep['verifier_reason'][:60]})",
                    flush=True,
                )
    finally:
        proxy.stop()

    if args.out_file.name.endswith(".gz"):
        _write_jsonl_gz(args.out_file, results)
    else:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")

    # Compute summary
    by_eff: dict[str, dict[str, Any]] = {}
    for eff in efforts:
        sub = [r for r in results if r["reasoning_effort"] == eff]
        if not sub:
            continue
        solved = [r for r in sub if r["passed"]]
        by_task = collections.defaultdict(list)
        for r in sub:
            by_task[r["task_id"]].append(r["passed"])
        pass_at_1 = sum(sum(1 for p in ps if p) / len(ps) for ps in by_task.values()) / max(1, len(by_task))
        pass_at_k = sum(1 for ps in by_task.values() if any(ps)) / max(1, len(by_task))
        calls_s = sorted(r["tool_calls"] for r in solved)
        toks_s = sorted(r["total_gen_tokens"] for r in solved)
        by_eff[eff] = {
            "episodes": len(sub),
            "tasks": len(by_task),
            "pass_at_1": round(pass_at_1, 4),
            "pass_at_k": round(pass_at_k, 4),
            "median_calls_solved": calls_s[len(calls_s) // 2] if calls_s else 0,
            "median_tokens_solved": toks_s[len(toks_s) // 2] if toks_s else 0,
            "mean_valid_ptc_rate": round(sum(r["valid_ptc_rate"] for r in sub) / len(sub), 4),
            "think_eq_0_rate": round(sum(1 for r in sub if r["think_eq_0"]) / len(sub), 4),
            "loop_rate": round(sum(1 for r in sub if r["loop_detected"]) / len(sub), 4),
        }
    summary = {"mode": args.mode, "total_episodes": len(results), "physical_ctx": phys_ctx, "by_effort": by_eff}
    if args.summary_file:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        args.summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
