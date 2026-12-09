#!/usr/bin/env python3
"""Userland & bubblewrap runner/verifier for Custom, UltraTerminal, and UltraTerminal-Hard tasks.

Supports:
  1. Custom Marauder-style tasks (`pytest`, `restraint_pytest`, `node_test`, `python_script`).
  2. Legacy UltraTerminal pools (`cyber_authorization`, `business_automation`,
     `knowledge_work`, `coding_additions`).
  3. UltraTerminal-Hard pools (`frontier_synth`, `smoldataenvs`, `termgrade`, `seta_env`,
     `traj2envs_rl`, `dev_panel_100`) plus OCI-backed pools (`mimo_code`, `mimo_cyber`,
     `tmax_13k`, `mimo_terminal`).
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any

OCI_POOLS = frozenset({"mimo_code", "mimo_cyber", "tmax_13k", "mimo_terminal"})
_META_ENV_NAMES = frozenset({
    "Dockerfile",
    "docker-compose.yaml",
    "docker-compose.yml",
    "setup.sh",
    "setup",
    "pull_bucket.py",
    "inputs",
    "input",
    "source",
    "workspace",
})
_ROOT_FILE_RE = re.compile(r"""(["'])/([A-Za-z0-9_.-]+\.(?:py|sh|txt|json|csv))\1""")


def _python_bin() -> str:
    if os.path.isfile("/content/train-venv/bin/python"):
        return "/content/train-venv/bin/python"
    return sys.executable


def _ensure_userland_shims(ep_tmp: Path, py_bin: str) -> Path:
    """Create executable `pytest`, `python`, and `python3` shims inside `ep_tmp/bin`."""
    bin_dir = ep_tmp / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    has_ctrf = importlib.util.find_spec("pytest_json_ctrf") is not None
    has_timeout = importlib.util.find_spec("pytest_timeout") is not None

    pytest_shim = bin_dir / "pytest"
    pytest_shim.write_text(
        f"#!{py_bin}\n"
        "import os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        f"has_ctrf = {has_ctrf!r}\n"
        f"has_timeout = {has_timeout!r}\n"
        "cleaned = []\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    a = args[i]\n"
        "    if not has_ctrf and (a == '--ctrf' or a.startswith('--ctrf=')):\n"
        "        i += 2 if a == '--ctrf' else 1\n"
        "        continue\n"
        "    if not has_timeout and (a == '--timeout' or a.startswith('--timeout=')):\n"
        "        i += 2 if a == '--timeout' else 1\n"
        "        continue\n"
        "    cleaned.append(a)\n"
        "    i += 1\n"
        f"raise SystemExit(subprocess.call([{py_bin!r}, '-m', 'pytest', *cleaned]))\n",
        encoding="utf-8",
    )
    os.chmod(pytest_shim, 0o755)

    for name in ("python", "python3"):
        p_shim = bin_dir / name
        p_shim.write_text(f"#!/bin/sh\nexec {py_bin!r} \"$@\"\n", encoding="utf-8")
        os.chmod(p_shim, 0o755)

    return bin_dir


def _rewrite_paths_for_userland(
    script: str,
    ws: Path,
    tests: Path,
    logs: Path,
    ep_tmp: Path,
    *,
    home_user_input: Path | None = None,
    artifacts: Path | None = None,
    solution_dir: Path | None = None,
    pytest_bin: Path | None = None,
    rewrite_existing_ws_root_files: bool = False,
) -> str:
    """Rewrite container-absolute UltraTerminal paths to isolated episode paths."""
    s = script
    py_bin = _python_bin()
    art_dir = artifacts if artifacts is not None else (ep_tmp.parent / "artifacts")
    input_dir = home_user_input if home_user_input is not None else (ep_tmp.parent / "home_user" / "input")
    sol_dir = solution_dir if solution_dir is not None else (tests.parent / "solution")
    pt_bin = str(pytest_bin) if pytest_bin is not None else f"{py_bin} -m pytest"

    # Replace longer, more specific prefixes before shorter ones.
    replacements = (
        ("/workspace/outputs", str(ws / "outputs")),
        ("/workspace", str(ws)),
        ("/workdir/answer.txt", str(ws / "answer.txt")),
        ("/workdir", str(ws)),
        ("/app", str(ws)),
        ("/testbed", str(ws)),
        ("/home/user/input", str(input_dir)),
        ("/data/agent/choucisan", str(ws)),
        ("/opt/verifier_venv/bin/pytest", pt_bin),
        ("/tests", str(tests)),
        ("/logs/verifier", str(logs)),
        ("/logs/artifacts", str(art_dir)),
        ("/tmp/answer.json", str(ep_tmp / "answer.json")),
        ("/solution", str(sol_dir)),
        ("/usr/local/bin/python", py_bin),
    )
    for old, new in replacements:
        s = s.replace(old, new)

    if rewrite_existing_ws_root_files:
        def _replace_root_file(m: re.Match[str]) -> str:
            q, name = m.group(1), m.group(2)
            if not Path("/" + name).exists() and (ws / name).exists():
                return f"{q}{ws / name}{q}"
            return m.group(0)
        s = _ROOT_FILE_RE.sub(_replace_root_file, s)

    return s


def _resolve_task_dir(task: dict[str, Any]) -> Path:
    raw_td = task.get("task_dir")
    if raw_td:
        td = Path(raw_td)
        if td.is_dir() and (td / "tests").is_dir():
            return td
    if task.get("task_path") or task.get("task_repo") or str(task.get("task_id", "")).startswith("ut:"):
        try:
            from prepare_ultraterminal_hard import ensure_task_fetched
        except ImportError:
            scripts_dir = Path(__file__).resolve().parent
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            from prepare_ultraterminal_hard import ensure_task_fetched
        cache_hint = Path(raw_td).parent if raw_td else None
        return ensure_task_fetched(task, cache_dir=cache_hint)
    raise FileNotFoundError(f"Missing UltraTerminal task_dir: {raw_td}")


def _copy_env_entries(env_dir: Path, ws: Path, *, exclude: set[str] | None = None) -> None:
    skip = _META_ENV_NAMES | (exclude or set())
    for item in env_dir.iterdir():
        if item.name in skip:
            continue
        dst = ws / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True, symlinks=False)
        else:
            shutil.copy2(item, dst)
            if dst.suffix == ".sh":
                os.chmod(dst, 0o755)


_WORKDIR_PREFIXES = ("/app", "/workspace", "/workdir", "/testbed", "/data/agent/choucisan")


def _map_container_path_to_ws(container_path: str, ws: Path) -> Path | None:
    p = container_path.strip().rstrip("/")
    for prefix in _WORKDIR_PREFIXES:
        if p == prefix:
            return ws
        if p.startswith(prefix + "/"):
            rel = p[len(prefix) + 1 :]
            if ".." not in Path(rel).parts:
                return ws / rel
    return None


def _seed_dockerfile_workspace(env_dir: Path, ws: Path) -> set[str]:
    """Replay workspace-scoped `mkdir -p` and `COPY` directives from `environment/Dockerfile`."""
    df = env_dir / "Dockerfile"
    copied_sources: set[str] = set()
    if not df.is_file():
        return copied_sources

    lines = df.read_text(encoding="utf-8", errors="ignore").replace("\\\n", " ").splitlines()
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("RUN "):
            for m in re.finditer(r"\bmkdir\b(?:\s+-[a-zA-Z]+)*\s+([^;&|\n]+)", line):
                for tok in m.group(1).split():
                    if tok.startswith("/"):
                        target = _map_container_path_to_ws(tok, ws)
                        if target is not None and not target.exists():
                            target.mkdir(parents=True, exist_ok=True)
        elif line.upper().startswith("COPY "):
            parts = line.split()
            if len(parts) < 3 or parts[1].startswith("--"):
                continue
            src_rel, dst_raw = parts[1], parts[2]
            if Path(src_rel).name in _META_ENV_NAMES:
                continue
            src = env_dir / src_rel.rstrip("/")
            if not src.exists():
                continue
            dst = _map_container_path_to_ws(dst_raw, ws)
            if dst is None:
                continue
            if dst_raw.endswith("/") and src.is_file():
                dst = dst / src.name
            copied_sources.add(src.name)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=False)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                if dst.suffix == ".sh":
                    os.chmod(dst, 0o755)
    return copied_sources


def _should_use_oci_bwrap(task: dict[str, Any]) -> bool:
    if not task.get("docker_image"):
        return False
    try:
        import oci_pull_rootfs as oci
    except ImportError:
        scripts_dir = Path(__file__).resolve().parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import oci_pull_rootfs as oci
    if not oci.has_bwrap():
        return False
    pool = str(task.get("pool") or "")
    return pool in OCI_POOLS or os.environ.get("UT_FORCE_OCI") == "1"


def _container_workdir(pool: str, image_cfg: dict[str, Any] | None = None) -> str:
    wd = ((image_cfg or {}).get("config") or {}).get("WorkingDir")
    if isinstance(wd, str) and wd.startswith("/"):
        return wd
    return {
        "mimo_code": "/testbed",
        "smoldataenvs": "/workdir",
        "traj2envs_rl": "/data/agent/choucisan",
        "frontier_synth": "/workspace",
        "termgrade": "/app",
        "seta_env": "/app",
        "tmax_13k": "/app",
        "mimo_terminal": "/app",
    }.get(pool, "/workspace")


def _read_environment_env(tdir: Path) -> dict[str, str]:
    toml_path = tdir / "task.toml"
    if not toml_path.is_file():
        return {}
    try:
        doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        eenv = (doc.get("environment") or {}).get("env") or {}
        return {str(k): str(v) for k, v in eenv.items()}
    except Exception:
        return {}


def detect_container_workdir(task: dict[str, Any]) -> str:
    """Resolve the intended in-container working directory for a task."""
    pool = str(task.get("pool") or "")
    try:
        tdir = _resolve_task_dir(task)
    except FileNotFoundError:
        return _container_workdir(pool)
    df = tdir / "environment" / "Dockerfile"
    if df.is_file():
        for raw in reversed(df.read_text(encoding="utf-8", errors="ignore").splitlines()):
            m = re.match(r"^\s*WORKDIR\s+(\S+)", raw, re.I)
            if m:
                wd = m.group(1).strip().strip("'\"")
                if wd in _WORKDIR_PREFIXES:
                    return wd
    eenv = _read_environment_env(tdir)
    if eenv.get("BUCKET_PREFIX"):
        return "/workdir"
    return _container_workdir(pool)


def _seed_hf_bucket_inputs(tdir: Path, home_input: Path) -> None:
    """Download HuggingFace Bucket inputs declared in `[environment.env]` into `home_input` (with local cache)."""
    eenv = _read_environment_env(tdir)
    prefix = eenv.get("BUCKET_PREFIX", "").strip().strip("/")
    if not prefix:
        return
    bucket = eenv.get("HF_BUCKET", "AdithyaSK/jupyter-agent-kaggle-all").strip() or "AdithyaSK/jupyter-agent-kaggle-all"
    default_cache = "/content/hf_bucket_cache" if Path("/content").is_dir() else "/tmp/hf_bucket_cache"
    cache_base = Path(os.environ.get("HF_BUCKET_CACHE_DIR", default_cache))
    cache_dir = cache_base / bucket.replace("/", "__") / prefix
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir.parent / f".{cache_dir.name}.lock"
    sentinel = cache_dir / ".fetched_ok"

    with open(lock_path, "w", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        if not sentinel.is_file():
            from huggingface_hub import download_bucket_files, list_bucket_tree

            prefix_norm = f"{prefix}/"
            items = list(list_bucket_tree(bucket, prefix=prefix_norm, recursive=True))
            dl_pairs: list[tuple[str, str]] = []
            for it in items:
                rpath = getattr(it, "path", "")
                if not rpath or rpath.endswith("/"):
                    continue
                rel = rpath[len(prefix_norm):] if rpath.startswith(prefix_norm) else Path(rpath).name
                if not rel:
                    continue
                dst = cache_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dl_pairs.append((rpath, str(dst)))
            if dl_pairs:
                download_bucket_files(bucket, dl_pairs)
            sentinel.write_text("ok\n", encoding="utf-8")

    home_input.mkdir(parents=True, exist_ok=True)
    if cache_dir.is_dir():
        shutil.copytree(cache_dir, home_input, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".fetched_ok"))


def seed_episode_workspace(
    task: dict[str, Any],
    ep_dir: Path,
    *,
    defer_tests: bool = False,
) -> tuple[Path, Path, Path, Path]:
    """Seed `ws`, `logs`, `ep_tmp` (and optionally defer hidden `tests` until grading)."""
    ws = ep_dir / "ws"
    tests = ep_dir / "tests"
    logs = ep_dir / "logs"
    ep_tmp = ep_dir / "tmp"
    home_input = ep_dir / "home_user" / "input"
    artifacts = ep_dir / "artifacts"
    for d in (ws, logs, ep_tmp, home_input, artifacts):
        d.mkdir(parents=True, exist_ok=True)
    if not defer_tests:
        tests.mkdir(parents=True, exist_ok=True)

    if task.get("source") == "custom_marauder_style":
        for rel, body in (task.get("files") or {}).items():
            dst = ws / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(body), encoding="utf-8")
        if not defer_tests:
            seed_tests(task, ep_dir)
        return ws, tests, logs, ep_tmp

    tdir = _resolve_task_dir(task)
    pool = str(task.get("pool") or "")
    env_dir = tdir / "environment"

    if pool == "coding_additions" and (env_dir / "source").is_dir():
        shutil.copytree(env_dir / "source", ws, dirs_exist_ok=True, symlinks=False)
    elif pool in ("business_automation", "knowledge_work"):
        if (env_dir / "inputs").is_dir():
            shutil.copytree(env_dir / "inputs", ws / "inputs", dirs_exist_ok=True, symlinks=False)
        if env_dir.is_dir():
            _copy_env_entries(env_dir, ws)
        (ws / "outputs").mkdir(exist_ok=True)
    else:
        if env_dir.is_dir():
            if (env_dir / "workspace").is_dir():
                shutil.copytree(env_dir / "workspace", ws, dirs_exist_ok=True, symlinks=False)
            if (env_dir / "source").is_dir():
                shutil.copytree(env_dir / "source", ws, dirs_exist_ok=True, symlinks=False)
            if (env_dir / "input").is_dir():
                shutil.copytree(env_dir / "input", home_input, dirs_exist_ok=True, symlinks=False)
            if (env_dir / "inputs").is_dir():
                shutil.copytree(env_dir / "inputs", ws / "inputs", dirs_exist_ok=True, symlinks=False)
            mapped = _seed_dockerfile_workspace(env_dir, ws)
            _copy_env_entries(env_dir, ws, exclude=mapped)

        _seed_hf_bucket_inputs(tdir, home_input)

        # Populate OCI-baked codebases (e.g. /testbed for mimo_code) into ws when running with bwrap.
        if _should_use_oci_bwrap(task):
            import oci_pull_rootfs as oci
            img = oci.pull_image(str(task["docker_image"]))
            if img.get("rootfs_dir"):
                rdir = Path(img["rootfs_dir"])
                workdir_rel = _container_workdir(pool, img.get("config")).lstrip("/")
                baked_ws = rdir / workdir_rel
                if baked_ws.is_dir() and not any(ws.iterdir()):
                    shutil.copytree(baked_ws, ws, dirs_exist_ok=True, symlinks=True)

    if not defer_tests:
        seed_tests(task, ep_dir)
    return ws, tests, logs, ep_tmp


def seed_tests(task: dict[str, Any], ep_dir: Path) -> Path:
    """Copy hidden verifier tests into `ep_dir/tests` only when grading starts."""
    tests = ep_dir / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    if task.get("source") == "custom_marauder_style":
        ht = task.get("hidden_tests") or {}
        for rel, body in (ht.get("files") or {}).items():
            dst = tests / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(body), encoding="utf-8")
        return tests
    tdir = _resolve_task_dir(task)
    shutil.copytree(tdir / "tests", tests, dirs_exist_ok=True, symlinks=False)
    return tests


def _load_verifier_env(task: dict[str, Any]) -> dict[str, str]:
    """Read `[verifier.env]` from `task.toml` during grading only (never before agent exit)."""
    try:
        toml_path = _resolve_task_dir(task) / "task.toml"
    except FileNotFoundError:
        return {}
    if not toml_path.is_file():
        return {}
    try:
        doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        venv = (doc.get("verifier") or {}).get("env") or {}
        return {str(k): str(v) for k, v in venv.items()}
    except Exception:
        return {}


def _prepare_artifacts(pool: str, ws: Path, ep_dir: Path, ep_tmp: Path) -> Path:
    artifacts = ep_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    if pool == "mimo_code" and not (artifacts / "agent.diff").is_file() and (ws / ".git").exists():
        diff_proc = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if diff_proc.returncode == 0:
            (artifacts / "agent.diff").write_text(diff_proc.stdout, encoding="utf-8")
    elif pool == "mimo_cyber" and not (artifacts / "poc").is_file():
        for cand in (ws / "poc", ws / "poc.bin", ep_tmp / "poc"):
            if cand.is_file():
                shutil.copy2(cand, artifacts / "poc")
                break
    return artifacts


def _parse_reward(logs: Path, proc: subprocess.CompletedProcess[str]) -> tuple[bool, str]:
    rew_file = logs / "reward.txt"
    if rew_file.is_file():
        lines = [ln.strip() for ln in rew_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if lines:
            try:
                val = float(lines[0])
                return val >= 0.999, f"reward={val}"
            except ValueError:
                pass
    if proc.returncode == 0:
        return True, "test_sh_exit_0"
    return False, (proc.stderr or proc.stdout)[-300:]


def _grade_custom(
    task: dict[str, Any],
    ws: Path,
    tests: Path,
    changed_files: list[str],
    assistant_text: str,
    timeout_s: float,
) -> tuple[bool, str]:
    ht = task.get("hidden_tests") or {}
    kind = str(ht.get("kind") or "pytest")
    env = {**os.environ, "PYTHONPATH": str(ws), "PYTHONDONTWRITEBYTECODE": "1"}
    if kind == "restraint_pytest":
        if changed_files:
            return False, f"restraint_edited:{','.join(changed_files[:3])}"
        req_toks = ht.get("required_tokens") or []
        missing = [tok for tok in req_toks if tok not in assistant_text]
        if missing:
            return False, f"restraint_missing_tokens:{','.join(missing)}"
    if kind in ("pytest", "restraint_pytest"):
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(tests), "-q"],
            cwd=str(ws),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ok = proc.returncode == 0
        return ok, "verify_pass" if ok else (proc.stdout + proc.stderr)[-300:]
    if kind == "node_test":
        for p in tests.rglob("*"):
            if p.is_file():
                rel = p.relative_to(tests)
                dst = ws / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        proc = subprocess.run(["node", "--test"], cwd=str(ws), capture_output=True, text=True, timeout=timeout_s)
        ok = proc.returncode == 0
        return ok, "verify_pass" if ok else (proc.stdout + proc.stderr)[-300:]
    if kind == "python_script":
        script = next(iter(tests.glob("*.py")))
        proc = subprocess.run([sys.executable, str(script)], cwd=str(ws), env=env, capture_output=True, text=True, timeout=timeout_s)
        ok = proc.returncode == 0
        return ok, "verify_pass" if ok else (proc.stdout + proc.stderr)[-300:]
    return False, f"unknown_kind:{kind}"


def _grade_in_oci_bwrap(
    task: dict[str, Any],
    ws: Path,
    tests: Path,
    logs: Path,
    ep_tmp: Path,
    artifacts: Path,
    timeout_s: float,
) -> tuple[bool, str]:
    import oci_pull_rootfs as oci

    pool = str(task.get("pool") or "")
    img = oci.pull_image(str(task["docker_image"]))
    rootfs_base = Path(img["rootfs_dir"])
    ep_rootfs = oci.materialize_writable_rootfs(rootfs_base, ep_tmp / "oci_rootfs")
    workdir = _container_workdir(pool, img.get("config"))

    binds: list[tuple[Path, str, bool]] = [
        (ws, workdir, False),
        (tests, "/tests", True),
        (logs, "/logs/verifier", False),
        (artifacts, "/logs/artifacts", False),
    ]
    if workdir != "/workspace":
        binds.append((ws, "/workspace", False))
    home_input = ws.parent / "home_user" / "input"
    if home_input.is_dir():
        binds.append((home_input, "/home/user/input", True))

    img_env: dict[str, str] = {}
    for entry in ((img.get("config") or {}).get("config") or {}).get("Env") or []:
        if "=" in entry:
            k, v = entry.split("=", 1)
            img_env[k] = v
    img_env.setdefault("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    img_env["HOME"] = "/root"
    img_env["TMPDIR"] = "/tmp"
    img_env["WORKSPACE"] = workdir
    img_env["PYTHONDONTWRITEBYTECODE"] = "1"
    img_env.update(_load_verifier_env(task))

    try:
        proc = oci.run_in_bwrap(
            ep_rootfs,
            ["bash", "/tests/test.sh"],
            cwd=workdir,
            binds=binds,
            env=img_env,
            timeout_s=timeout_s,
            network=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"verifier_timeout_{int(timeout_s)}s"
    return _parse_reward(logs, proc)


def grade_episode(
    task: dict[str, Any],
    ws: Path,
    tests: Path,
    logs: Path,
    ep_tmp: Path,
    *,
    changed_files: list[str],
    assistant_text: str = "",
    timeout_s: float = 120.0,
) -> tuple[bool, str]:
    """Grade workspace outside agent control and return `(passed, detail)`."""
    if task.get("source") == "custom_marauder_style":
        return _grade_custom(task, ws, tests, changed_files, assistant_text, timeout_s)

    pool = str(task.get("pool") or "")
    ep_dir = ws.parent
    artifacts = _prepare_artifacts(pool, ws, ep_dir, ep_tmp)

    if pool == "cyber_authorization":
        for cand in (ws / "answer.json", ws / "tmp" / "answer.json"):
            if cand.is_file() and not (ep_tmp / "answer.json").exists():
                shutil.copy2(cand, ep_tmp / "answer.json")

    if _should_use_oci_bwrap(task):
        return _grade_in_oci_bwrap(task, ws, tests, logs, ep_tmp, artifacts, timeout_s)

    # Userland staging copy so container-absolute paths resolve inside the episode directory.
    patched_tests = ep_tmp / "patched_tests"
    if patched_tests.exists():
        shutil.rmtree(patched_tests)
    shutil.copytree(tests, patched_tests, symlinks=True)

    test_sh = patched_tests / "test.sh"
    if not test_sh.is_file():
        return False, "missing_test_sh"

    py_bin = _python_bin()
    shim_bin = _ensure_userland_shims(ep_tmp, py_bin)
    home_input = ep_dir / "home_user" / "input"
    try:
        resolved_td = _resolve_task_dir(task)
    except FileNotFoundError:
        resolved_td = None
    solution_dir = (
        resolved_td / "solution"
        if resolved_td is not None and (resolved_td / "solution").is_dir()
        else (tests.parent / "solution")
    )

    rewrite_kw = {
        "home_user_input": home_input,
        "artifacts": artifacts,
        "solution_dir": solution_dir,
        "pytest_bin": shim_bin / "pytest",
        "rewrite_existing_ws_root_files": True,
    }
    for pattern in ("*.py", "*.sh"):
        for fpath in patched_tests.rglob(pattern):
            if fpath.is_file():
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                patched_txt = _rewrite_paths_for_userland(txt, ws, patched_tests, logs, ep_tmp, **rewrite_kw)
                if fpath.suffix == ".sh":
                    patched_txt = re.sub(r"(?m)^\s*cd\s+/\s*$", f'cd "{ws}"', patched_txt)
                    os.chmod(fpath, 0o755)
                fpath.write_text(patched_txt, encoding="utf-8")

    cmd_txt = test_sh.read_text(encoding="utf-8")
    verifier_env = _load_verifier_env(task)
    env = {
        **os.environ,
        **verifier_env,
        "PATH": f"{shim_bin}:/content/train-venv/bin:{Path(py_bin).parent}:" + os.environ.get("PATH", ""),
        "HOME": str(ep_tmp),
        "TMPDIR": str(ep_tmp),
        "WORKSPACE": str(ws),
        "VERIFIER_LOGS_DIR": str(logs),
        "TESTS_DIR": str(patched_tests),
        "AGENT_DIFF": str(artifacts / "agent.diff"),
        "PYTHONPATH": f"{ws}:{patched_tests}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd_txt],
            cwd=str(ws),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"verifier_timeout_{int(timeout_s)}s"

    return _parse_reward(logs, proc)
