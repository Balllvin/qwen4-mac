#!/usr/bin/env python3
"""Unified CLI for the standalone Qwen4 optimization, quantization, distillation, and release pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import subprocess
import sys
from typing import Sequence

_PIPELINE_DIR = Path(__file__).resolve().parent

_ADAPTER_TARGETS: dict[str, Path] = {
    "grpo": _PIPELINE_DIR / "adapter" / "grpo_trainer.py",
    "rollout": _PIPELINE_DIR / "adapter" / "rollout_worker.py",
    "wave-tasks": _PIPELINE_DIR / "adapter" / "build_wave_tasks.py",
    "eval-refusal": _PIPELINE_DIR / "adapter" / "eval_refusal.py",
    "capture-proxy": _PIPELINE_DIR / "adapter" / "qwen4_capture_proxy.py",
    "peft-to-mlx": _PIPELINE_DIR / "adapter" / "convert_peft_to_mlx.py",
    "oci-pull": _PIPELINE_DIR / "adapter" / "oci_pull_rootfs.py",
}

_QAD_TARGETS: dict[str, Path] = {
    "extract": _PIPELINE_DIR / "qad" / "extract_grpo_to_qad.py",
    "cache-logits": _PIPELINE_DIR / "qad" / "cache_teacher_logits.py",
    "init-nvfp4": _PIPELINE_DIR / "qad" / "init_awq_mse_nvfp4.py",
    "train-nvfp4": _PIPELINE_DIR / "qad" / "train_qad_nvfp4.py",
    "train-fp8": _PIPELINE_DIR / "qad" / "train_qad_fp8.py",
    "export-nvfp4": _PIPELINE_DIR / "qad" / "export_nvfp4_qwen4.py",
    "export-fp8": _PIPELINE_DIR / "qad" / "export_fp8_qwen4.py",
    "export-mlx": _PIPELINE_DIR / "qad" / "export_mlx_qwen4.py",
    "eval": _PIPELINE_DIR / "qad" / "long_horizon_eval.py",
    "fused-scales": _PIPELINE_DIR / "qad" / "fused_scales.py",
    "run-fp8": _PIPELINE_DIR / "qad" / "run_phase3_fp8.sh",
    "run-nvfp4": _PIPELINE_DIR / "qad" / "run_phase3_nvfp4.sh",
    "run-evals": _PIPELINE_DIR / "qad" / "run_phase4_evals.sh",
}

_DFLASH2_TARGETS: dict[str, Path] = {
    "train-colab": _PIPELINE_DIR / "dflash2" / "train_dflash2_colab.py",
    "train-local": _PIPELINE_DIR / "dflash2" / "train_dflash2.py",
}

_DIRECT_TARGETS: dict[str, Path] = {
    "bsd": _PIPELINE_DIR / "adapter" / "bsd_tuner.py",
    "cards": _PIPELINE_DIR / "release" / "model_cards.py",
    "publish": _PIPELINE_DIR / "release" / "publish.py",
}


def _run_target(target: Path, args: Sequence[str]) -> int:
    if not target.is_file():
        raise FileNotFoundError(f"Missing pipeline script: {target}")
    if target.suffix == ".sh":
        return subprocess.call(["bash", str(target), *args])

    for p in (
        target.parent,
        _PIPELINE_DIR,
        _PIPELINE_DIR / "qad",
        _PIPELINE_DIR / "adapter",
        _PIPELINE_DIR / "release",
        _PIPELINE_DIR.parent,
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)

    old_argv = sys.argv
    sys.argv = [str(target), *args]
    try:
        runpy.run_path(str(target), run_name="__main__")
        return 0
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else (0 if code is None else 1)
    finally:
        sys.argv = old_argv


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m pipeline.cli",
        description=__doc__,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_adapter = sub.add_parser("adapter", help="LoRA GRPO training, rollouts, capture proxy, refusal eval, and MLX conversion")
    p_adapter.add_argument("action", choices=sorted(_ADAPTER_TARGETS), help="Adapter pipeline action")

    p_qad = sub.add_parser("qad", help="FP8 / pure W4A16_NVFP4 QAD training, export, MLX export, and long-horizon eval")
    p_qad.add_argument("action", choices=sorted(_QAD_TARGETS), help="QAD pipeline action")

    p_df = sub.add_parser("dflash2", help="DFlash2 speculative drafter feature extraction and training")
    p_df.add_argument("action", choices=sorted(_DFLASH2_TARGETS), help="DFlash2 pipeline action")

    sub.add_parser("bsd", add_help=False, help="BSD-1.0-Flash scorer, RL reward shaper, curator, and meta-controller")
    sub.add_parser("cards", add_help=False, help="Render and verify Hugging Face model cards")
    sub.add_parser("publish", add_help=False, help="Publish consolidated FP8 / NVFP4 / GGUF repos to Hugging Face")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help"):
        _build_parser().print_help()
        return 0

    cmd = raw[0]
    rest = raw[1:]
    if cmd in _DIRECT_TARGETS:
        return _run_target(_DIRECT_TARGETS[cmd], rest)

    ap = _build_parser()
    ns, remaining = ap.parse_known_args(raw)
    if ns.command == "adapter":
        return _run_target(_ADAPTER_TARGETS[ns.action], remaining)
    if ns.command == "qad":
        return _run_target(_QAD_TARGETS[ns.action], remaining)
    if ns.command == "dflash2":
        return _run_target(_DFLASH2_TARGETS[ns.action], remaining)
    ap.error(f"Unknown command: {ns.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
