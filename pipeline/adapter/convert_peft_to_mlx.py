#!/usr/bin/env python3
"""Convert a HuggingFace PEFT LoRA adapter for Qwen4-35B-A3B (`qwen4_exp`) to MLX format.

Runs purely with PyTorch + Safetensors + JSON on Colab Linux CUDA (without
Apple `mlx`), and also supports pure-NumPy/MLX fallback when `torch` is absent
(such as inside the oMLX Python runtime) so `--self-test` works everywhere.

Key layout notes for `mlx_vlm.models.qwen4_exp.Model`:
  - `qwen4_exp.Model` exposes `@property def layers(self)` (from `Qwen3VLModel`)
    pointing to `self.language_model.model.layers`.
  - `mlx_lm.tuner.utils.load_adapters(model, adapter_dir)`,
    `mlx_vlm.trainer.peft.utils.apply_lora_layers(model, adapter_dir)`, and
    `omlx.lora_adapters.apply_adapter(model, adapter_dir)` all work on
    `qwen4_exp.Model` when `adapters.safetensors` uses keys prefixed with
    `language_model.model.layers.{L}.self_attn.{proj}.lora_{a,b}` and
    `adapter_config.json` lists those exact `language_model.model.layers...`
    paths in `lora_parameters.keys`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

try:
    import torch
    from safetensors.torch import save_file as _save_pt_safetensors
except ImportError:
    torch = None  # type: ignore[assignment]
    _save_pt_safetensors = None

from safetensors.numpy import save_file as _save_np_safetensors

_COLAB_DIR = Path(__file__).resolve().parent
_QAD_DIR = _COLAB_DIR.parent
for _p in (_COLAB_DIR, _QAD_DIR, _QAD_DIR / "release"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_PEFT_TENSOR_RE = re.compile(
    r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight$"
)
_LAYER_TAIL_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")

_UNSUPPORTED_PEFT_FLAGS = (
    "use_dora",
    "modules_to_save",
    "trainable_token_indices",
    "target_parameters",
    "layer_replication",
    "use_qalora",
    "alora_invocation_tokens",
    "arrow_config",
    "lora_bias",
    "fan_in_fan_out",
    "loftq_config",
)
_RESIDUAL_INITS = ("pissa", "olora", "corda")
_SUPPORTED_DTYPES = ("preserve", "float32", "bfloat16", "float16")


def map_peft_module_to_mlx(module_path: str, target_root: str = "model") -> str:
    """Map a PEFT module path onto `qwen4_exp.Model` or `qwen4_exp.LanguageModel`.

    Args:
        module_path: Module path stripped of `base_model.model.` and `.lora_{A,B}.weight`.
        target_root: `"model"` for `qwen4_exp.Model` (`language_model.model.layers...`)
            or `"language_model"` for `qwen4_exp.LanguageModel` (`model.layers...`).
    """
    m = _LAYER_TAIL_RE.search(module_path)
    if m is None:
        raise ValueError(f"Unsupported non-decoder PEFT module path: {module_path}")
    layer_idx = int(m.group(1))
    tail = m.group(2)
    if target_root == "model":
        return f"language_model.model.layers.{layer_idx}.{tail}"
    if target_root == "language_model":
        return f"model.layers.{layer_idx}.{tail}"
    raise ValueError(f"Unknown target_root: {target_root}")


def validate_peft_config(cfg: dict[str, Any]) -> tuple[int, float, float]:
    """Validate PEFT adapter_config.json and return `(rank, scale, dropout)`."""
    peft_type = str(cfg.get("peft_type") or "")
    if peft_type.upper() != "LORA":
        raise ValueError(f"Only PEFT LORA is supported, got {peft_type!r}")
    for flag in _UNSUPPORTED_PEFT_FLAGS:
        if cfg.get(flag):
            raise ValueError(f"Unsupported PEFT option enabled: {flag}")
    init = cfg.get("init_lora_weights")
    if isinstance(init, str) and init.lower().startswith(_RESIDUAL_INITS):
        raise ValueError(f"Residual LoRA init {init!r} is not supported")
    if cfg.get("bias") not in (None, "none"):
        raise ValueError(f"LoRA bias training ({cfg.get('bias')!r}) is not supported")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("Per-module rank_pattern/alpha_pattern is not supported in MLX LoRA config")

    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    dropout = float(cfg.get("lora_dropout", 0.0) or 0.0)
    if rank <= 0:
        raise ValueError(f"Invalid LoRA rank: {rank}")
    denom = math.sqrt(rank) if cfg.get("use_rslora") else float(rank)
    scale = alpha / denom
    return rank, scale, dropout


def _transpose_and_cast(tensor: Any, dtype: str) -> Any:
    if torch is not None and isinstance(tensor, torch.Tensor):
        out = tensor.transpose(0, 1).contiguous()
        if dtype != "preserve":
            out = out.to(getattr(torch, dtype))
        return out
    arr = np.ascontiguousarray(np.asarray(tensor).T)
    if dtype == "float32":
        return arr.astype(np.float32)
    if dtype == "float16":
        return arr.astype(np.float16)
    if dtype == "bfloat16":
        import mlx.core as mx  # type: ignore

        return mx.array(arr).astype(mx.bfloat16)
    return arr


def _save_safetensors(tensors: dict[str, Any], out_path: Path) -> None:
    if torch is not None and _save_pt_safetensors is not None:
        first = next(iter(tensors.values()))
        if isinstance(first, torch.Tensor):
            _save_pt_safetensors(tensors, str(out_path))
            return
    if any(not isinstance(v, np.ndarray) for v in tensors.values()):
        import mlx.core as mx  # type: ignore

        mx.save_safetensors(str(out_path), {k: mx.array(v) for k, v in tensors.items()})
        return
    _save_np_safetensors(tensors, str(out_path))


def convert_peft_to_mlx(
    *,
    src_dir: Path | None = None,
    hf_repo: str | None = None,
    hf_revision: str | None = None,
    out_dir: Path,
    dtype: str = "preserve",
    target_root: str = "model",
    card_variant: str | None = None,
    upload_repo: str | None = None,
) -> dict[str, Any]:
    """Convert a PEFT LoRA directory to an MLX LoRA directory (`adapters.safetensors` + `adapter_config.json`)."""
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {_SUPPORTED_DTYPES}")

    if src_dir is None:
        if hf_repo is None:
            raise ValueError("Either src_dir or hf_repo must be provided")
        from huggingface_hub import snapshot_download

        src_dir = Path(
            snapshot_download(
                hf_repo,
                revision=hf_revision,
                allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            )
        )

    cfg_path = src_dir / "adapter_config.json"
    weights_path = src_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing PEFT config: {cfg_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing PEFT weights: {weights_path}")

    peft_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank, scale, dropout = validate_peft_config(peft_cfg)

    framework = "pt" if torch is not None else "numpy"
    grouped: dict[str, dict[str, Any]] = {}
    with safe_open(str(weights_path), framework=framework, device="cpu") as f:
        for key in f.keys():
            m = _PEFT_TENSOR_RE.match(key)
            if m is None:
                raise ValueError(f"Unexpected non-LoRA tensor key in {weights_path.name}: {key}")
            peft_mod, ab = m.group(1), m.group(2)
            tensor = f.get_tensor(key)
            if len(tensor.shape) != 2:
                raise ValueError(f"Expected 2D tensor for {key}, got shape {tuple(tensor.shape)}")
            grouped.setdefault(peft_mod, {})[ab] = tensor

    if not grouped:
        raise ValueError(f"No LoRA A/B tensors found in {weights_path}")

    mlx_weights: dict[str, Any] = {}
    mlx_keys: list[str] = []
    max_layer_idx = -1

    for peft_mod in sorted(grouped):
        pair = grouped[peft_mod]
        if set(pair.keys()) != {"A", "B"}:
            raise ValueError(f"Incomplete LoRA pair for {peft_mod}: found {sorted(pair.keys())}")
        a_src = pair["A"]
        b_src = pair["B"]
        if a_src.shape[0] != rank or b_src.shape[1] != rank:
            raise ValueError(
                f"Rank mismatch for {peft_mod}: A={tuple(a_src.shape)}, B={tuple(b_src.shape)}, expected r={rank}"
            )

        mlx_mod = map_peft_module_to_mlx(peft_mod, target_root=target_root)
        layer_match = _LAYER_TAIL_RE.search(mlx_mod)
        assert layer_match is not None
        max_layer_idx = max(max_layer_idx, int(layer_match.group(1)))

        mlx_weights[f"{mlx_mod}.lora_a"] = _transpose_and_cast(a_src, dtype)
        mlx_weights[f"{mlx_mod}.lora_b"] = _transpose_and_cast(b_src, dtype)
        mlx_keys.append(mlx_mod)

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_safetensors(mlx_weights, out_dir / "adapters.safetensors")

    mlx_cfg: dict[str, Any] = {
        "fine_tune_type": "lora",
        "num_layers": max_layer_idx + 1,
        "lora_parameters": {
            "rank": rank,
            "dropout": dropout,
            "scale": scale,
            "keys": mlx_keys,
        },
    }
    base_model = peft_cfg.get("base_model_name_or_path")
    if isinstance(base_model, str) and base_model:
        mlx_cfg["model"] = base_model
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2) + "\n", encoding="utf-8")

    variant = card_variant or upload_repo
    if variant:
        import model_cards  # noqa: E402

        readme = model_cards.render_model_card(variant)
        (out_dir / "README.md").write_text(readme, encoding="utf-8")

    if upload_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(upload_repo, exist_ok=True, private=False, repo_type="model")
        api.upload_folder(
            repo_id=upload_repo,
            folder_path=str(out_dir),
            repo_type="model",
            commit_message=f"Upload MLX LoRA adapter ({len(mlx_keys)} projections, rank={rank})",
        )

    return {
        "out_dir": str(out_dir),
        "rank": rank,
        "scale": scale,
        "num_layers": max_layer_idx + 1,
        "projections": len(mlx_keys),
        "tensors": len(mlx_weights),
        "upload_repo": upload_repo,
    }


def _verify_real_peft_parity(peft_dir: Path) -> None:
    """Convert `peft_dir` and verify exact transposed tensor & linear projection parity."""
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "mlx_adapter"
        summary = convert_peft_to_mlx(src_dir=peft_dir, out_dir=out_dir)
        assert summary["projections"] == 40, f"Expected 40 QSA projections, got {summary['projections']}"
        assert summary["tensors"] == 80, f"Expected 80 tensors, got {summary['tensors']}"

        peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
        mlx_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
        assert mlx_cfg["fine_tune_type"] == "lora"
        assert mlx_cfg["lora_parameters"]["rank"] == peft_cfg["r"]
        expected_scale = float(peft_cfg["lora_alpha"]) / float(peft_cfg["r"])
        assert abs(mlx_cfg["lora_parameters"]["scale"] - expected_scale) < 1e-12

        max_tensor_diff = 0.0
        max_proj_diff = 0.0
        rng = np.random.default_rng(0)

        with (
            safe_open(str(peft_dir / "adapter_model.safetensors"), framework="numpy") as f_pt,
            safe_open(str(out_dir / "adapters.safetensors"), framework="numpy") as f_mx,
        ):
            for mod in mlx_cfg["lora_parameters"]["keys"]:
                assert mod.startswith("language_model.model.layers."), f"Unexpected key prefix: {mod}"
                peft_mod = "base_model.model.model." + mod.replace("language_model.model.", "language_model.", 1)
                a_pt = f_pt.get_tensor(f"{peft_mod}.lora_A.weight").astype(np.float32)
                b_pt = f_pt.get_tensor(f"{peft_mod}.lora_B.weight").astype(np.float32)
                a_mx = f_mx.get_tensor(f"{mod}.lora_a").astype(np.float32)
                b_mx = f_mx.get_tensor(f"{mod}.lora_b").astype(np.float32)

                diff_a = float(np.abs(a_pt.T - a_mx).max())
                diff_b = float(np.abs(b_pt.T - b_mx).max())
                max_tensor_diff = max(max_tensor_diff, diff_a, diff_b)

                in_dim = a_pt.shape[1]
                out_dim = b_pt.shape[0]
                w_base = (rng.standard_normal((out_dim, in_dim)) * 0.02).astype(np.float32)
                x = rng.standard_normal((2, 5, in_dim)).astype(np.float32)
                w_merged = w_base + expected_scale * (b_pt @ a_pt)
                y_pt = x @ w_merged.T
                y_mlx_eq = (x @ w_base.T) + expected_scale * ((x @ a_mx) @ b_mx)
                max_proj_diff = max(max_proj_diff, float(np.abs(y_pt - y_mlx_eq).max()))

        assert max_tensor_diff < 1e-4, f"Tensor diff too high: {max_tensor_diff}"
        assert max_proj_diff < 1e-4, f"Projection diff too high: {max_proj_diff}"
        print(
            f"[self-test] Real PEFT ({peft_dir}) -> MLX parity PASS: "
            f"projections={summary['projections']}, max_tensor_diff={max_tensor_diff:.2e}, "
            f"max_proj_diff={max_proj_diff:.2e}",
            flush=True,
        )


def _verify_synthetic_mlx_forward() -> None:
    """Test real `mlx_lm.tuner.utils.load_adapters` + forward parity on synthetic `qwen4_exp`."""
    try:
        import mlx.core as mx  # type: ignore
        from mlx.utils import tree_flatten  # type: ignore
        from mlx_lm.tuner.utils import load_adapters as mlx_lm_load_adapters  # type: ignore
        from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig, VisionConfig  # type: ignore
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model  # type: ignore
    except ImportError as exc:
        print(f"[self-test] Skipping MLX forward test (mlx/mlx_vlm/mlx_lm unavailable: {exc})", flush=True)
        return

    cfg = ModelConfig(
        model_type="qwen4_moe",
        text_config=TextConfig(
            model_type="qwen4_moe_text",
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            num_experts=2,
            num_experts_per_tok=1,
            shared_expert_intermediate_size=32,
            moe_intermediate_size=32,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=64,
            hc_count=2,
            hc_lowrank=16,
            ple_layer_ids=[1],
            ple_embed_dim=128,
            ngram_vocab_size_base=128,
            make_ngram_vocab_size_divisible_by=64,
            split_ngram_parts=2,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=16,
            indexer_compress_ratio=4,
            layer_types=["linear_attention", "full_attention"],
            eos_token_id=1,
        ),
        vision_config=VisionConfig(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            in_channels=3,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=64,
        ),
    )

    model_lora = Model(cfg)
    model_merged = Model(cfg)
    flat_base = [
        (k, v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in tree_flatten(model_lora.parameters())
    ]
    model_lora.load_weights(flat_base)
    model_merged.load_weights(flat_base)

    rank = 4
    alpha = 8.0
    scale = alpha / rank
    proj_dims = {
        "q_proj": (64, 128),
        "k_proj": (64, 32),
        "v_proj": (64, 32),
        "o_proj": (64, 64),
    }

    rng = np.random.default_rng(42)
    peft_tensors: dict[str, np.ndarray] = {}
    merged_updates: list[tuple[str, Any]] = []
    merged_params = dict(tree_flatten(model_merged.parameters()))

    for proj, (in_d, out_d) in proj_dims.items():
        a_np = (rng.standard_normal((rank, in_d)) * 0.05).astype(np.float32)
        b_np = (rng.standard_normal((out_d, rank)) * 0.05).astype(np.float32)
        peft_tensors[f"base_model.model.model.language_model.layers.1.self_attn.{proj}.lora_A.weight"] = a_np
        peft_tensors[f"base_model.model.model.language_model.layers.1.self_attn.{proj}.lora_B.weight"] = b_np

        # Exact merged weight delta: scale * (B @ A)
        delta_np = scale * (b_np @ a_np)
        w_key = f"language_model.model.layers.1.self_attn.{proj}.weight"
        w_np = np.array(merged_params[w_key], copy=True).astype(np.float32) + delta_np
        merged_updates.append((w_key, mx.array(w_np, dtype=mx.float32)))

    model_merged.load_weights(merged_updates, strict=False)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        peft_dir = tmp / "peft"
        mlx_dir = tmp / "mlx"
        peft_dir.mkdir()
        (peft_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": rank,
                    "lora_alpha": alpha,
                    "lora_dropout": 0.0,
                    "bias": "none",
                    "use_rslora": False,
                    "target_modules": list(proj_dims.keys()),
                    "base_model_name_or_path": "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
                }
            ),
            encoding="utf-8",
        )
        _save_np_safetensors(peft_tensors, str(peft_dir / "adapter_model.safetensors"))
        convert_peft_to_mlx(src_dir=peft_dir, out_dir=mlx_dir)

        # Load onto qwen4_exp.Model using REAL mlx_lm.tuner.utils.load_adapters
        mlx_lm_load_adapters(model_lora, str(mlx_dir))

        tokens = mx.array([[1, 5, 17, 42, 9, 3]], dtype=mx.int32)
        with mx.stream(mx.cpu):
            out_lora = model_lora.language_model(tokens)
            out_merged = model_merged.language_model(tokens)
            mx.eval(out_lora.logits, out_merged.logits)

        logits_lora = np.array(out_lora.logits.astype(mx.float32))
        logits_merged = np.array(out_merged.logits.astype(mx.float32))
        max_fwd_diff = float(np.abs(logits_lora - logits_merged).max())
        assert max_fwd_diff < 1e-4, f"Forward output mismatch vs merged weights: {max_fwd_diff}"

        # Also verify mlx_vlm.trainer.peft.utils.apply_lora_layers if present
        try:
            from mlx_vlm.trainer.peft.utils import apply_lora_layers as mlx_vlm_apply_lora  # type: ignore

            model_vlm = Model(cfg)
            model_vlm.load_weights(flat_base)
            mlx_vlm_apply_lora(model_vlm, str(mlx_dir))
            with mx.stream(mx.cpu):
                out_vlm = model_vlm.language_model(tokens)
                mx.eval(out_vlm.logits)
            vlm_diff = float(np.abs(np.array(out_vlm.logits.astype(mx.float32)) - logits_merged).max())
            assert vlm_diff < 1e-4, f"mlx_vlm forward mismatch: {vlm_diff}"
            vlm_msg = f", mlx_vlm_diff={vlm_diff:.2e}"
        except ImportError:
            vlm_msg = ""

        # Also verify Metal GPU forward execution runs cleanly (compare GPU vs GPU)
        out_gpu = model_lora.language_model(tokens)
        out_merged_gpu = model_merged.language_model(tokens)
        mx.eval(out_gpu.logits, out_merged_gpu.logits)
        gpu_diff = float(
            np.abs(
                np.array(out_gpu.logits.astype(mx.float32))
                - np.array(out_merged_gpu.logits.astype(mx.float32))
            ).max()
        )
        assert gpu_diff < 1e-3, f"GPU forward mismatch vs merged weights: {gpu_diff}"

        # Also verify oMLX adapter loader if present
        try:
            from omlx.lora_adapters import apply_adapter as omlx_apply_adapter  # type: ignore

            model_omlx = Model(cfg)
            model_omlx.load_weights(flat_base)
            wrapped = omlx_apply_adapter(model_omlx, mlx_dir)
            assert wrapped == 4, f"Expected 4 wrapped projections in oMLX, got {wrapped}"
            with mx.stream(mx.cpu):
                out_omlx = model_omlx.language_model(tokens)
                mx.eval(out_omlx.logits)
            omlx_diff = float(np.abs(np.array(out_omlx.logits.astype(mx.float32)) - logits_merged).max())
            assert omlx_diff < 1e-4, f"oMLX forward mismatch: {omlx_diff}"
            omlx_msg = f", omlx_diff={omlx_diff:.2e}"
        except ImportError:
            omlx_msg = ""

        print(
            f"[self-test] Synthetic qwen4_exp load_adapters + forward parity PASS: "
            f"mlx_lm_diff={max_fwd_diff:.2e}{vlm_msg}, gpu_diff={gpu_diff:.2e}{omlx_msg}",
            flush=True,
        )


def run_self_test(peft_dir: Path | None = None) -> None:
    import os

    env_peft = os.environ.get("PEFT_SELF_TEST_DIR", "").strip()
    target = peft_dir or (Path(env_peft) if env_peft else None)
    if target is not None and target.is_dir():
        _verify_real_peft_parity(target)
    _verify_synthetic_mlx_forward()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, default=None, help="Local PEFT adapter directory")
    ap.add_argument("--hf-repo", type=str, default=None, help="Optional HF PEFT repo to download")
    ap.add_argument("--hf-revision", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output MLX adapter directory")
    ap.add_argument("--dtype", choices=list(_SUPPORTED_DTYPES), default="preserve")
    ap.add_argument("--target-root", choices=["model", "language_model"], default="model")
    ap.add_argument("--card-variant", type=str, default=None, help="Model card repo ID from model_cards.py")
    ap.add_argument("--upload-repo", type=str, default=None, help="Public HF repo to create and upload to")
    ap.add_argument("--self-test", action="store_true", help="Run parity and synthetic qwen4_exp loader tests")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.src_dir)
        return 0
    if args.out_dir is None or (args.src_dir is None and args.hf_repo is None):
        ap.error("--out-dir and either --src-dir or --hf-repo are required unless --self-test is set")

    summary = convert_peft_to_mlx(
        src_dir=args.src_dir,
        hf_repo=args.hf_repo,
        hf_revision=args.hf_revision,
        out_dir=args.out_dir,
        dtype=args.dtype,
        target_root=args.target_root,
        card_variant=args.card_variant,
        upload_repo=args.upload_repo,
    )
    print(f"[convert_peft_to_mlx] DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
