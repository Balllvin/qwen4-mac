#!/usr/bin/env python3
"""Lightweight anonymous/Bearer OCI image puller and bubblewrap runner for UltraTerminal-Hard.

Pulls OCI images from `cr.hf.co/harness-hub/uth-base:<tag>` (handling OCI indexes,
manifest lists, single manifests, cross-host blob redirects, and OCI whiteouts) into a
local disk cache without requiring Docker or root privileges.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import ssl
import subprocess
import tarfile
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REGISTRY = "cr.hf.co"
DEFAULT_REPOSITORY = "harness-hub/uth-base"
HF_TOKEN_ENDPOINT = "https://huggingface.co/api/registry/token"
ACCEPT_MANIFESTS = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when following cross-host CDN/S3 blob redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and new_req.host != req.host:
            new_req.remove_header("Authorization")
        return new_req


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_ssl_context()),
        _NoAuthOnRedirect(),
    )


def default_cache_dir() -> Path:
    """Resolve local OCI cache directory (`OCI_CACHE_DIR` -> `/content/oci_cache` -> `~/.cache/oci_cache`)."""
    env_dir = os.environ.get("OCI_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    content_dir = Path("/content")
    if content_dir.is_dir() and os.access(content_dir, os.W_OK):
        return content_dir / "oci_cache"
    return Path.home() / ".cache" / "oci_cache"


def has_bwrap() -> bool:
    """Return True if bubblewrap (`bwrap`) is available on PATH."""
    return shutil.which("bwrap") is not None


def parse_oci_ref(image_ref: str) -> tuple[str, str, str]:
    """Parse an OCI image reference into `(registry, repository, tag_or_digest)`."""
    ref = image_ref.strip()
    if not ref:
        raise ValueError("Empty OCI image reference")
    if "/" not in ref and ":" not in ref and "@" not in ref:
        return DEFAULT_REGISTRY, DEFAULT_REPOSITORY, ref
    if "/" not in ref:
        return DEFAULT_REGISTRY, DEFAULT_REPOSITORY, ref.split(":", 1)[-1]

    parts = ref.split("/", 1)
    if "." in parts[0] or ":" in parts[0] or parts[0] == "localhost":
        registry, rest = parts[0], parts[1]
    else:
        registry, rest = DEFAULT_REGISTRY, ref

    if "@" in rest:
        repo, tag_or_digest = rest.split("@", 1)
    elif ":" in rest.rsplit("/", 1)[-1]:
        repo, tag_or_digest = rest.rsplit(":", 1)
    else:
        repo, tag_or_digest = rest, "latest"
    return registry, repo, tag_or_digest


def _parse_www_authenticate(header_val: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in re.findall(r'([a-zA-Z_]+)="([^"]*)"', header_val or ""):
        out[k.lower()] = v
    return out


def get_registry_token(
    registry: str,
    repository: str,
    scope: str = "pull",
    *,
    www_authenticate: str | None = None,
    timeout_s: float = 20.0,
) -> str:
    """Obtain an anonymous/Bearer registry pull token."""
    params = _parse_www_authenticate(www_authenticate or "")
    realm = params.get("realm")
    service = params.get("service") or f"https://{registry}"
    scope_val = params.get("scope") or f"repository:{repository}:{scope}"
    if not realm:
        if registry == "cr.hf.co":
            realm = HF_TOKEN_ENDPOINT
        else:
            raise RuntimeError(f"Unknown token realm for registry {registry}")

    qs = urllib.parse.urlencode({"service": service, "scope": scope_val})
    url = f"{realm}{'&' if '?' in realm else '?'}{qs}"
    headers: dict[str, str] = {"Accept": "application/json"}
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok and urllib.parse.urlparse(realm).hostname in ("huggingface.co", "hub.huggingface.co"):
        basic = base64.b64encode(f"oauth2:{hf_tok}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {basic}"

    opener = _build_opener()
    try:
        req = urllib.request.Request(url, headers=headers)
        with opener.open(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401 and "Authorization" in headers:
            anon_headers = {k: v for k, v in headers.items() if k != "Authorization"}
            with opener.open(urllib.request.Request(url, headers=anon_headers), timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        else:
            raise
    token = data.get("token") or data.get("access_token") or ""
    if not token:
        raise RuntimeError(f"Token endpoint {realm} returned no token")
    return str(token)


def _fetch_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any], dict[str, str]]:
    opener = _build_opener()
    req = urllib.request.Request(url, headers=headers or {})
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
    return json.loads(raw.decode("utf-8")), resp_headers


def _host_arch() -> str:
    m = platform.machine().lower()
    if m in ("x86_64", "amd64"):
        return "amd64"
    if m in ("aarch64", "arm64"):
        return "arm64"
    return "amd64"


def _select_platform_descriptor(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    target_arch = _host_arch() if platform.system().lower() == "linux" else "amd64"
    usable = [
        m for m in manifests
        if (m.get("platform") or {}).get("os") not in (None, "unknown")
        and (m.get("platform") or {}).get("architecture") != "unknown"
    ] or manifests
    for preferred_arch in (target_arch, "amd64"):
        for m in usable:
            p = m.get("platform") or {}
            if p.get("os") == "linux" and p.get("architecture") == preferred_arch:
                return m
    return usable[0]


def fetch_manifest(
    registry: str,
    repository: str,
    ref: str,
    token: str | None = None,
    *,
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any], str, str, str]:
    """Fetch and resolve an OCI manifest (handling index/manifest lists).

    Returns `(manifest_dict, manifest_digest, media_type, token)`.
    """
    base_url = f"https://{registry}/v2/{repository}/manifests/{ref}"
    if token is None and registry == "cr.hf.co":
        token = get_registry_token(registry, repository, timeout_s=timeout_s)

    def _get(url: str, tok: str | None) -> tuple[dict[str, Any], dict[str, str], str]:
        hdrs = {"Accept": ACCEPT_MANIFESTS}
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        try:
            doc, rh = _fetch_json(url, headers=hdrs, timeout_s=timeout_s)
            return doc, rh, tok or ""
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                www_auth = exc.headers.get("WWW-Authenticate", "")
                new_tok = get_registry_token(registry, repository, www_authenticate=www_auth, timeout_s=timeout_s)
                hdrs["Authorization"] = f"Bearer {new_tok}"
                doc, rh = _fetch_json(url, headers=hdrs, timeout_s=timeout_s)
                return doc, rh, new_tok
            raise

    doc, rh, active_tok = _get(base_url, token)
    if isinstance(doc.get("manifests"), list) and doc["manifests"]:
        chosen = _select_platform_descriptor(doc["manifests"])
        digest = str(chosen["digest"])
        doc, rh, active_tok = _get(f"https://{registry}/v2/{repository}/manifests/{digest}", active_tok)

    digest = rh.get("docker-content-digest") or (
        ref if ref.startswith("sha256:") else f"sha256:{hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()}"
    )
    media_type = str(doc.get("mediaType") or rh.get("content-type") or "")
    return doc, digest, media_type, active_tok


def download_blob(
    registry: str,
    repository: str,
    digest: str,
    dest_path: Path,
    token: str | None = None,
    *,
    timeout_s: float = 120.0,
) -> Path:
    """Download an OCI blob into `dest_path`, verifying its SHA256 digest."""
    if not digest.startswith("sha256:"):
        raise ValueError(f"Unsupported digest algorithm: {digest}")
    expected_hex = digest.split(":", 1)[1]
    if dest_path.is_file():
        h = hashlib.sha256()
        with dest_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() == expected_hex:
            return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    blob_url = f"https://{registry}/v2/{repository}/blobs/{digest}"
    opener = _build_opener()
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.part")
    tmp_path.unlink(missing_ok=True)
    last_err: Exception | None = None
    total_expected: int | None = None
    for attempt in range(8):
        existing_len = tmp_path.stat().st_size if tmp_path.is_file() else 0
        headers = {"Accept-Encoding": "identity", "Connection": "close"}
        if existing_len > 0:
            headers["Range"] = f"bytes={existing_len}-"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            req = urllib.request.Request(blob_url, headers=headers)
            with opener.open(req, timeout=max(timeout_s, 300.0)) as resp:
                status = getattr(resp, "status", 200)
                clen_hdr = resp.headers.get("Content-Length")
                clen = int(clen_hdr) if clen_hdr and clen_hdr.isdigit() else None
                if status == 206 and existing_len > 0:
                    mode = "ab"
                    if clen is not None and total_expected is None:
                        total_expected = existing_len + clen
                else:
                    mode = "wb"
                    existing_len = 0
                    if clen is not None:
                        total_expected = clen
                with tmp_path.open(mode) as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            got_len = tmp_path.stat().st_size
            if total_expected is not None and got_len < total_expected:
                raise RuntimeError(f"Short read for {digest}: {got_len}/{total_expected} bytes")
            h = hashlib.sha256()
            with tmp_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            got_hex = h.hexdigest()
            if got_hex != expected_hex:
                tmp_path.unlink(missing_ok=True)
                total_expected = None
                raise RuntimeError(f"Blob digest mismatch for {digest}: got sha256:{got_hex} ({got_len} bytes)")
            os.replace(tmp_path, dest_path)
            return dest_path
        except Exception as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
                token = get_registry_token(registry, repository, timeout_s=20.0)
            elif isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                tmp_path.unlink(missing_ok=True)
                total_expected = None
            import time as _time
            _time.sleep(min(8.0, 1.5 * (attempt + 1)))
    tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed downloading {digest}: {last_err}")


def _safe_rel_parts(raw_name: str) -> list[str] | None:
    parts = [p for p in Path(raw_name).parts if p not in ("", ".", "/")]
    if any(p == ".." for p in parts):
        return None
    return parts


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=False)


def safe_extract_tar_layer(blob_path: Path, rootfs_dir: Path) -> None:
    """Safely extract an OCI tar/tar.gz layer into `rootfs_dir`.

    Strips setuid/setgid/sticky bits, skips device nodes/FIFOs, prevents path traversal,
    and applies OCI `.wh.<name>` and `.wh..wh..opq` whiteouts.
    """
    rootfs_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = rootfs_dir.resolve()

    with blob_path.open("rb") as fh:
        magic = fh.read(2)
    mode = "r:gz" if magic == b"\x1f\x8b" else "r:*"

    with tarfile.open(blob_path, mode) as tf:
        members = tf.getmembers()

        # Apply OCI whiteouts before extracting replacement files from this layer.
        for m in members:
            parts = _safe_rel_parts(m.name)
            if not parts:
                continue
            leaf = parts[-1]
            parent = rootfs_dir.joinpath(*parts[:-1])
            if leaf == ".wh..wh..opq":
                if parent.is_dir():
                    for child in list(parent.iterdir()):
                        _remove_path(child)
            elif leaf.startswith(".wh."):
                target = parent / leaf[len(".wh."):]
                _remove_path(target)

        for m in members:
            if m.isdev() or m.ischr() or m.isblk() or m.isfifo():
                continue
            parts = _safe_rel_parts(m.name)
            if not parts:
                continue
            if parts[-1].startswith(".wh."):
                continue

            dst = rootfs_dir.joinpath(*parts)
            # Ensure parent does not traverse outside rootfs_dir via an existing symlink.
            cur = rootfs_dir
            escaped = False
            for seg in parts[:-1]:
                cur = cur / seg
                if cur.is_symlink():
                    escaped = True
                    break
            if escaped:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)

            if m.isdir():
                if dst.is_symlink() or dst.is_file():
                    _remove_path(dst)
                dst.mkdir(parents=True, exist_ok=True)
                safe_mode = (m.mode & 0o777) | 0o700
                try:
                    os.chmod(dst, safe_mode)
                except OSError:
                    pass
                continue

            if m.issym():
                if dst.exists() or dst.is_symlink():
                    _remove_path(dst)
                try:
                    os.symlink(m.linkname, dst)
                except OSError:
                    pass
                continue

            if m.islnk():
                link_parts = _safe_rel_parts(m.linkname)
                if not link_parts:
                    continue
                src = rootfs_dir.joinpath(*link_parts)
                if not src.resolve().is_relative_to(root_resolved):
                    continue
                if dst.exists() or dst.is_symlink():
                    _remove_path(dst)
                if src.is_file():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                continue

            if m.isreg():
                if dst.is_dir() or dst.is_symlink():
                    _remove_path(dst)
                src_fh = tf.extractfile(m)
                if src_fh is None:
                    continue
                with src_fh, dst.open("wb") as out:
                    shutil.copyfileobj(src_fh, out)
                safe_mode = (m.mode & 0o777) | 0o600
                try:
                    os.chmod(dst, safe_mode)
                except OSError:
                    pass


def pull_image(
    image_ref: str,
    cache_dir: Path | str | None = None,
    *,
    pull_layers: bool = True,
    extract: bool = True,
) -> dict[str, Any]:
    """Pull an OCI image into `cache_dir` and optionally extract its rootfs."""
    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    registry, repo, ref = parse_oci_ref(image_ref)
    manifest, digest, media_type, token = fetch_manifest(registry, repo, ref)

    digest_hex = digest.split(":", 1)[-1]
    blobs_dir = cdir / "blobs" / "sha256"
    config_desc = manifest.get("config") or {}
    config_doc: dict[str, Any] = {}
    if config_desc.get("digest"):
        cfg_hex = str(config_desc["digest"]).split(":", 1)[-1]
        cfg_path = download_blob(registry, repo, str(config_desc["digest"]), blobs_dir / cfg_hex, token=token)
        config_doc = json.loads(cfg_path.read_text(encoding="utf-8"))

    layer_paths: list[Path] = []
    if pull_layers:
        for layer in manifest.get("layers") or []:
            ldig = str(layer["digest"])
            lhex = ldig.split(":", 1)[-1]
            lp = download_blob(registry, repo, ldig, blobs_dir / lhex, token=token)
            layer_paths.append(lp)

    rootfs_dir: Path | None = None
    if pull_layers and extract:
        rootfs_dir = cdir / "rootfs" / digest_hex
        ready_marker = rootfs_dir / ".oci_ready"
        if not ready_marker.is_file():
            tmp_root = Path(tempfile.mkdtemp(prefix=f".rootfs_{digest_hex[:12]}_", dir=str(cdir / "rootfs") if (cdir / "rootfs").exists() else str(cdir)))
            try:
                for lp in layer_paths:
                    safe_extract_tar_layer(lp, tmp_root)
                (tmp_root / ".oci_ready").write_text(digest + "\n", encoding="utf-8")
                rootfs_dir.parent.mkdir(parents=True, exist_ok=True)
                if rootfs_dir.exists():
                    shutil.rmtree(tmp_root, ignore_errors=True)
                else:
                    os.replace(tmp_root, rootfs_dir)
            except Exception:
                shutil.rmtree(tmp_root, ignore_errors=True)
                raise

    return {
        "image_ref": image_ref,
        "registry": registry,
        "repository": repo,
        "ref": ref,
        "digest": digest,
        "media_type": media_type,
        "config": config_doc,
        "layers": [str(p) for p in layer_paths],
        "layer_count": len(manifest.get("layers") or []),
        "rootfs_dir": str(rootfs_dir) if rootfs_dir is not None else None,
        "cache_dir": str(cdir),
    }


def materialize_writable_rootfs(rootfs_dir: Path, target_dir: Path) -> Path:
    """Create a writable copy/reflink of `rootfs_dir` at `target_dir`."""
    target_dir = Path(target_dir)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    cp_bin = shutil.which("cp")
    if cp_bin and platform.system().lower() == "linux":
        proc = subprocess.run(
            [cp_bin, "-a", "--reflink=auto", str(rootfs_dir), str(target_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return target_dir
        shutil.rmtree(target_dir, ignore_errors=True)
    shutil.copytree(rootfs_dir, target_dir, symlinks=True, ignore_dangling_symlinks=False)
    return target_dir


_BWRAP_UNSHARE_NET_OK: bool | None = None


def _supports_unshare_net(bwrap_bin: str) -> bool:
    """Return True if this kernel/container allows `bwrap --unshare-net` loopback setup."""
    global _BWRAP_UNSHARE_NET_OK
    if _BWRAP_UNSHARE_NET_OK is not None:
        return _BWRAP_UNSHARE_NET_OK
    probe_argv: list[str] = [bwrap_bin, "--unshare-net"]
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(sys_dir).exists():
            probe_argv.extend(["--ro-bind", sys_dir, sys_dir])
    probe_argv.extend(["--", "/bin/true"])
    try:
        proc = subprocess.run(probe_argv, capture_output=True, text=True, timeout=10)
        _BWRAP_UNSHARE_NET_OK = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _BWRAP_UNSHARE_NET_OK = False
    return _BWRAP_UNSHARE_NET_OK


def run_in_bwrap(
    rootfs_dir: Path | None,
    cmd: list[str],
    *,
    cwd: str = "/workspace",
    binds: list[tuple[Path, str, bool]] | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = 120.0,
    network: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command inside bubblewrap (`bwrap`) with optional OCI rootfs and network disabled."""
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise RuntimeError("bwrap is not installed on this system")

    argv: list[str] = [bwrap_bin, "--die-with-parent"]
    if not network and _supports_unshare_net(bwrap_bin):
        argv.append("--unshare-net")

    if rootfs_dir is not None:
        argv.extend(["--bind", str(rootfs_dir), "/"])
    else:
        for sys_dir in ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc/ssl", "/etc/alternatives"):
            if Path(sys_dir).exists():
                argv.extend(["--ro-bind", sys_dir, sys_dir])

    argv.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp"])

    for host_path, guest_path, read_only in binds or []:
        host_p = Path(host_path)
        if not host_p.exists() and not read_only:
            host_p.mkdir(parents=True, exist_ok=True)
        argv.extend(["--ro-bind" if read_only else "--bind", str(host_p), guest_path])

    argv.extend(["--chdir", cwd])
    if env is not None:
        argv.append("--clearenv")
        for k, v in env.items():
            argv.extend(["--setenv", str(k), str(v)])

    argv.append("--")
    argv.extend(cmd)
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull and cache OCI rootfs from cr.hf.co/harness-hub/uth-base")
    ap.add_argument("--image", required=True, help="OCI ref or tag (e.g. cr.hf.co/harness-hub/uth-base:adfebaedd86a4590)")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--manifest-only", action="store_true", help="Only resolve token, manifest, and config without pulling layers")
    args = ap.parse_args()

    res = pull_image(
        args.image,
        cache_dir=args.cache_dir,
        pull_layers=not args.manifest_only,
        extract=not args.manifest_only,
    )
    print(json.dumps({
        "image_ref": res["image_ref"],
        "digest": res["digest"],
        "media_type": res["media_type"],
        "layer_count": res["layer_count"],
        "working_dir": (res["config"].get("config") or {}).get("WorkingDir"),
        "rootfs_dir": res["rootfs_dir"],
        "cache_dir": res["cache_dir"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
