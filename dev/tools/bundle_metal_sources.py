#!/usr/bin/env python3
"""Bundle Splash Metal kernel sources with local #include expansion for runtime compilation."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')
PRAGMA_ONCE_RE = re.compile(r'^\s*#\s*pragma\s+once\b')


def resolve_include(include_name: str, current_file: Path, root: Path) -> Path:
    candidates = [current_file.parent / include_name, root / include_name]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Cannot resolve #include \"{include_name}\" from {current_file}")


def preprocess_file(path: Path, root: Path, seen: set[Path], is_root: bool) -> str:
    resolved = path.resolve()
    if not is_root and resolved in seen:
        return ""
    seen.add(resolved)

    out: list[str] = []
    out.append(f"// >>> begin {resolved.relative_to(root.resolve()).as_posix()}\n")
    for line in resolved.read_text(encoding="utf-8").splitlines(keepends=True):
        if PRAGMA_ONCE_RE.match(line):
            continue
        m = INCLUDE_RE.match(line)
        if m:
            inc_path = resolve_include(m.group(1), resolved, root)
            out.append(preprocess_file(inc_path, root, seen, is_root=False))
            continue
        out.append(line)
    out.append(f"\n// <<< end {resolved.relative_to(root.resolve()).as_posix()}\n")
    return "".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Runtime include root (e.g. runtime)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for preprocessed .metal files")
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest path (e.g. build/splash.metallib)")
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    kernels_root = (root / "metal" / "kernels").resolve()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_entries: list[str] = []
    for src in args.sources:
        src_resolved = src.resolve()
        try:
            rel = src_resolved.relative_to(kernels_root).as_posix()
        except ValueError:
            rel = src_resolved.name
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        expanded = preprocess_file(src_resolved, root, set(), is_root=True)
        if not dst.exists() or dst.read_text(encoding="utf-8") != expanded:
            dst.write_text(expanded, encoding="utf-8")
        rel_entries.append(rel)

    manifest_text = "#SPLASH_METAL_SOURCES_V1\n" + "\n".join(rel_entries) + "\n"
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if not args.manifest.exists() or args.manifest.read_text(encoding="utf-8") != manifest_text:
        args.manifest.write_text(manifest_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
