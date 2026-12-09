#!/usr/bin/env python3
"""Fused linears must share one NVFP4 tensor scale (``weight_scale_2``), or vLLM serves them mis-scaled.

Stdlib-only verification utility usable both as a library and via:
    python3 -m pipeline.qad.fused_scales <folder> [--arch auto|dory|lfm3|generic]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct

GROUPS = {
    "dory": (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")),
    "lfm3": (("w1", "w3"), ("q_proj", "k_proj", "v_proj")),
    "generic": (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("w1", "w3")),
}
SERVE_LOG_REGEX = r"global weight scale.*differ|weight_scale_2 must match|weight_scale_2.*(differ|mismatch)"
_ARCH = {"dory": "dory", "lfm3": "lfm3", "lfm3_omni": "lfm3", "flint": "generic"}
SUFFIX = ".weight_scale_2"


def arch_of(folder: Path) -> str:
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "generic"
    return _ARCH.get(cfg.get("model_type"), "generic")


def is_nvfp4(folder: Path) -> bool:
    """Return True if folder has ModelOpt NVFP4 config."""
    folder = Path(folder)
    for name, key in (("hf_quant_config.json", "quantization"), ("config.json", "quantization_config")):
        try:
            algo = (json.loads((folder / name).read_text(encoding="utf-8")).get(key) or {}).get("quant_algo") or ""
        except (OSError, ValueError, AttributeError):
            continue
        if "NVFP4" in str(algo).upper():
            return True
    return False


def tensor_scales(folder: Path) -> dict[str, float]:
    """Read every ``<linear>.weight_scale_2`` of every ``*.safetensors`` in ``folder``."""
    out: dict[str, float] = {}
    for path in sorted(Path(folder).glob("*.safetensors")):
        with path.open("rb") as fh:
            try:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            except (struct.error, ValueError) as exc:
                raise ValueError(f"{path.name}: not a readable safetensors file ({exc})") from exc
            for name, meta in header.items():
                if not name.endswith(SUFFIX) or meta.get("dtype") != "F32":
                    continue
                a, b = meta["data_offsets"]
                if b - a < 4 or (b - a) % 4:
                    raise ValueError(f"{path.name}: {name} is not an fp32 scalar or vector")
                fh.seek(8 + n + a)
                vals = struct.unpack(f"<{(b - a) // 4}f", fh.read(b - a))
                base = name[: -len(SUFFIX)]
                if len(vals) == 1:
                    out[base] = vals[0]
                else:
                    parent, _, leaf = base.rpartition(".")
                    out.update({f"{parent}[{i}].{leaf}": v for i, v in enumerate(vals)})
    return out


def untied(folder: Path, arch: str = "auto") -> list[str]:
    """Return one line per fused group whose parts carry different ``weight_scale_2``."""
    folder = Path(folder)
    arch = arch_of(folder) if arch == "auto" else arch
    if arch not in GROUPS:
        raise ValueError(f"unknown arch {arch!r}: one of {sorted(GROUPS)} or auto")
    scales = tensor_scales(folder)
    parents: dict[str, dict[str, float]] = {}
    for linear, s in scales.items():
        parent, _, leaf = linear.rpartition(".")
        parents.setdefault(parent, {})[leaf] = s
    errors = []
    for parent in sorted(parents):
        leaves = parents[parent]
        for group in GROUPS[arch]:
            got = {leaf: leaves[leaf] for leaf in group if leaf in leaves}
            if len(got) < 2:
                continue
            lo, hi = min(got.values()), max(got.values())
            if lo <= 0 or hi != lo:
                ratio = hi / lo if lo > 0 else float("inf")
                errors.append(
                    f"{parent}: {'/'.join(got)} weight_scale_2 differ (max/min {ratio:.6g}): "
                    "vLLM fuses them under one scale"
                )
    return errors


def assert_fused_scales_tied(folder: Path, arch: str = "auto") -> None:
    """Raise ``ValueError`` when any fused group's tensor scales differ."""
    errors = untied(folder, arch)
    if errors:
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        raise ValueError(
            f"{folder}: {len(errors)} fused groups with untied NVFP4 tensor scales: "
            + "; ".join(errors[:5])
            + more
        )


def serve_log_errors(text: str) -> list[str]:
    """Return lines of a vLLM serve log reporting untied global weight scales."""
    pat = re.compile(SERVE_LOG_REGEX, re.IGNORECASE)
    return [line.strip() for line in text.splitlines() if pat.search(line)]


def check_upload(root: Path) -> list[str]:
    """Check every NVFP4 folder under ``root`` for untied groups."""
    root = Path(root)
    folders = [root] + sorted(p for p in root.rglob("*") if p.is_dir()) if root.is_dir() else []
    errors = []
    for f in folders:
        if is_nvfp4(f) and any(f.glob("*.safetensors")):
            errors += [f"{f}: {e}" for e in untied(f)]
    return errors


__all__ = [
    "GROUPS",
    "SERVE_LOG_REGEX",
    "arch_of",
    "assert_fused_scales_tied",
    "check_upload",
    "is_nvfp4",
    "serve_log_errors",
    "tensor_scales",
    "untied",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="Model directory to verify")
    ap.add_argument("--arch", default="auto", choices=["auto", *sorted(GROUPS)])
    args = ap.parse_args(argv)
    errs = untied(args.folder, arch=args.arch)
    if errs:
        for e in errs:
            print(f"ERROR: {e}")
        return 1
    print(f"OK: fused NVFP4 scales tied in {args.folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
