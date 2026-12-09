#!/usr/bin/env python3
"""Publish one of the 3 consolidated Qwen4 Hugging Face model repos with optional adapters and DFlash2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from .model_cards import REPOS, write_card
else:
    from model_cards import REPOS, write_card


def publish_repo(
    repo_id: str,
    model_dir: Path,
    *,
    peft_dir: Path | None = None,
    mlx_dir: Path | None = None,
    dflash2_dir: Path | None = None,
    metrics_json: Path | None = None,
    private: bool = False,
) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    if repo_id not in REPOS:
        raise ValueError(f"Expected one of {REPOS}, got {repo_id!r}")

    metrics: dict[str, Any] = {}
    if metrics_json and metrics_json.is_file():
        metrics = json.loads(metrics_json.read_text(encoding="utf-8"))

    write_card(repo_id, model_dir, metrics=metrics)
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    res = api.upload_folder(repo_id=repo_id, folder_path=str(model_dir), repo_type="model")

    ops: list[Any] = []
    if peft_dir and peft_dir.is_dir():
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            fp = peft_dir / fn
            if fp.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"adapters/peft/{fn}", path_or_fileobj=str(fp)))
    if mlx_dir and mlx_dir.is_dir():
        for fn in ("adapter_config.json", "adapters.safetensors"):
            fp = mlx_dir / fn
            if fp.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"adapters/mlx/{fn}", path_or_fileobj=str(fp)))
    if dflash2_dir and dflash2_dir.is_dir():
        for fn in ("config.json", "model.safetensors"):
            fp = dflash2_dir / fn
            if fp.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"dflash2/{fn}", path_or_fileobj=str(fp)))
    if ops:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message=f"Bundle optional BS LoRA adapters and DFlash2 drafter for {repo_id}",
        )
    print(f"PUBLISHED: {repo_id} ({res})")
    return str(res)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, choices=REPOS)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--peft-dir", type=Path, default=None)
    ap.add_argument("--mlx-dir", type=Path, default=None)
    ap.add_argument("--dflash2-dir", type=Path, default=None)
    ap.add_argument("--metrics-json", type=Path, default=None)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args(argv)
    publish_repo(
        args.repo,
        args.model_dir,
        peft_dir=args.peft_dir,
        mlx_dir=args.mlx_dir,
        dflash2_dir=args.dflash2_dir,
        metrics_json=args.metrics_json,
        private=args.private,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
