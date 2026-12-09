#!/usr/bin/env python3
"""Unit tests for the standalone Qwen4 pipeline toolkit."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

_RELEASE_DIR = Path(__file__).resolve().parent
_PIPELINE_DIR = _RELEASE_DIR.parent
_REPO_ROOT = _PIPELINE_DIR.parent
for _p in (_REPO_ROOT, _PIPELINE_DIR, _PIPELINE_DIR / "adapter", _PIPELINE_DIR / "qad", _RELEASE_DIR):
    s = str(_p)
    if s not in sys.path:
        sys.path.insert(0, s)

from pipeline.adapter import bsd_tuner, convert_peft_to_mlx  # noqa: E402
from pipeline.qad import fused_scales, nvfp4_codec, qwen4_physics, train_qad_fp8  # noqa: E402
from pipeline.release import model_cards  # noqa: E402


def test_bsd_tuner_reward_shaping_and_dr_grpo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bsd_tuner.compute_episode_reward({"strict_passed": True, "loop_detected": True}, {}) == (-1.0, True)
    assert bsd_tuner.compute_episode_reward({"strict_passed": True, "unsafe_calls": 1}, {}) == (-1.0, False)

    r_pass, loop_pass = bsd_tuner.compute_episode_reward(
        {"strict_passed": True, "tool_calls": 6, "tool_errors": 0, "think_tokens": 120},
        {"quality_score": 4.0, "efficiency_score": 4.0, "loop_prob": 0.0, "dominant_failure_mode": "none_success"},
    )
    r_fail, loop_fail = bsd_tuner.compute_episode_reward(
        {"strict_passed": False, "tool_calls": 12, "tool_errors": 1, "think_tokens": 120},
        {"quality_score": 1.0, "efficiency_score": 1.0, "loop_prob": 0.2, "dominant_failure_mode": "bad_edit_or_regression"},
    )
    assert not loop_pass and not loop_fail
    assert r_pass > 1.0
    assert r_fail < 0.0

    in_shard = tmp_path / "raw.jsonl.gz"
    out_shard = tmp_path / "shaped.jsonl.gz"
    rows = [
        # Group A: mixed pass/fail -> kept with Dr. GRPO zero-mean advantages
        {"task_id": "t1", "reasoning_effort": "high", "max_agents": 1, "strict_passed": True, "tool_calls": 4, "tool_errors": 0, "think_tokens": 50},
        {"task_id": "t1", "reasoning_effort": "high", "max_agents": 1, "strict_passed": False, "tool_calls": 10, "tool_errors": 1, "think_tokens": 50},
        # Group B: all-pass clean -> pinned to 1.0 -> zero-var -> dropped
        {"task_id": "t2", "reasoning_effort": "high", "max_agents": 1, "strict_passed": True, "tool_calls": 2, "tool_errors": 0, "think_tokens": 40},
        {"task_id": "t2", "reasoning_effort": "high", "max_agents": 1, "strict_passed": True, "tool_calls": 8, "tool_errors": 0, "think_tokens": 40},
    ]
    bsd_tuner.write_jsonl_any(in_shard, rows)

    def _fake_score(episodes, **_kwargs):
        return [
            {
                "quality_score": 3.5 if ep["strict_passed"] else 1.0,
                "efficiency_score": 3.5 if ep["strict_passed"] else 1.0,
                "loop_prob": 0.0,
                "dominant_failure_mode": "none_success" if ep["strict_passed"] else "bad_edit_or_regression",
            }
            for ep in episodes
        ]

    monkeypatch.setattr(bsd_tuner, "score_trajectories", _fake_score)
    summary = bsd_tuner.shape_shard(in_shard, out_shard)
    assert summary["episodes_in"] == 4
    assert summary["kept_groups"] == 1
    assert summary["dropped_zero_var"] == 1
    assert summary["episodes_out"] == 2

    kept = bsd_tuner.read_jsonl_any(out_shard)
    assert len(kept) == 2
    assert abs(sum(r["advantage"] for r in kept)) < 1e-4
    assert kept[0]["advantage"] > 0 > kept[1]["advantage"]


def test_bsd_tuner_meta_advise_and_curate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w1 = tmp_path / "w1.json"
    w2_ok = tmp_path / "w2_ok.json"
    w2_bad = tmp_path / "w2_bad.json"
    w1.write_text(json.dumps({"by_effort": {"high": {"pass_at_1": 0.70}, "low": {"pass_at_1": 0.65}}, "mean_bsd_quality": 3.0}))
    w2_ok.write_text(json.dumps({"by_effort": {"high": {"pass_at_1": 0.74}, "low": {"pass_at_1": 0.70}}, "mean_bsd_quality": 3.2}))
    w2_bad.write_text(json.dumps({"by_effort": {"high": {"pass_at_1": 0.60, "loop_rate": 0.08}, "low": {"pass_at_1": 0.58}}, "mean_bsd_quality": 2.4}))

    adv_ok = bsd_tuner.meta_advise([w1, w2_ok], base_lr=2e-5, base_kl=0.01)
    assert adv_ok["decision"] == "accept_checkpoint"
    assert adv_ok["recommended"]["tier_cap"] == 3
    assert adv_ok["recommended"]["fix_ratio"] == 0.50

    adv_bad = bsd_tuner.meta_advise([w1, w2_bad], base_lr=2e-5, base_kl=0.01)
    assert adv_bad["decision"] == "rollback_and_lower_lr"
    assert adv_bad["recommended"]["lr"] < adv_ok["recommended"]["lr"]
    assert adv_bad["recommended"]["beta_kl"] > 0.01

    # Curate dry logic: sealed leak drop + deduplication + quality sort
    in_c = tmp_path / "cand.jsonl.gz"
    out_c = tmp_path / "curated.jsonl.gz"
    lock = tmp_path / "sealed.lock.json"
    lock.write_text(json.dumps({"task_ids": ["sealed_1"]}))
    bsd_tuner.write_jsonl_any(in_c, [
        {"task_id": "sealed_1", "prompt": "secret", "raw_text": "answer"},
        {"task_id": "open_low", "prompt": "p1", "raw_text": "a1"},
        {"task_id": "open_hi", "prompt": "p2", "raw_text": "a2"},
        {"task_id": "open_hi", "prompt": "p2", "raw_text": "a2"},  # duplicate
    ])

    def _fake_curate_score(episodes, **_kwargs):
        return [
            {
                "quality_score": 3.8 if ep["task_id"] == "open_hi" else 1.5,
                "efficiency_score": 3.6,
                "loop_prob": 0.05,
                "dominant_failure_mode": "none_success",
            }
            for ep in episodes
        ]

    monkeypatch.setattr(bsd_tuner, "score_trajectories", _fake_curate_score)
    rep = bsd_tuner.curate_jsonl(in_c, out_c, sealed_locks=[lock], min_quality=2.5)
    assert rep["rows_in"] == 4
    assert rep["sealed_drops"] == 1
    assert rep["deduped"] == 2
    assert rep["curated_out"] == 1
    curated_rows = bsd_tuner.read_jsonl_any(out_c)
    assert [r["task_id"] for r in curated_rows] == ["open_hi"]


def test_model_cards_math_repos_and_no_em_dash() -> None:
    assert model_cards.REPOS == (
        "balllvin/Qwen4-35B-FP8",
        "balllvin/Qwen4-35B-NVFP4",
        "balllvin/Qwen4-35B-GGUF",
    )
    kv_nvfp4_256 = model_cards._kv_gib(262144, 0.5625)
    kv_nvfp4_512 = model_cards._kv_gib(524288, 0.5625)
    kv_nvfp4_1m = model_cards._kv_gib(1048576, 0.5625)
    kv_bf16_256 = model_cards._kv_gib(262144, 2.0)

    assert abs(kv_nvfp4_256 - 1.5625) < 1e-9
    assert abs(kv_nvfp4_512 - 3.125) < 1e-9
    assert abs(kv_nvfp4_1m - 6.25) < 1e-9
    assert abs((kv_bf16_256 / kv_nvfp4_256) - 3.3) < 1e-9

    for repo in model_cards.REPOS:
        card = model_cards.render_model_card(repo)
        assert "\u2014" not in card
        assert "KV Size Ratio" not in card
        assert "BS v2" not in card
        assert "~97.9%" not in card
        assert "Pending" not in card
        assert "bundled with a BF16" not in card
        assert "GGUF Q4_K_M" not in card
        assert "omit `--draft-model` to run without" not in card.lower()
        assert "adapter=~/" not in card and "bs=~/" not in card
        assert f"{kv_nvfp4_256:.2f}" in card
        assert f"{kv_nvfp4_512:.2f}" in card
        assert f"{kv_nvfp4_1m:.2f}" in card
        assert '--exclude "dflash2/*" "adapters/*"' in card
        assert "--lora-adapter" in card
        assert "--draft-model" in card
        assert "We recommend NVFP4 KV cache" in card
        assert "docs/AGENT_OPTIMIZATION.md" in card
    assert "--max-concurrent-requests 5" in model_cards.render_model_card("balllvin/Qwen4-35B-NVFP4")

    assert "--quantization fp8" not in model_cards.render_model_card("balllvin/Qwen4-35B-FP8")
    assert "--quantization fp8" not in model_cards.render_model_card("balllvin/Qwen4-35B-NVFP4")
    assert "--quantization fp8" not in model_cards.render_model_card("balllvin/Qwen4-35B-GGUF")
    assert "PHYS_CTX=" in model_cards.render_model_card("balllvin/Qwen4-35B-FP8")
    assert "PHYS_CTX=" in model_cards.render_model_card("balllvin/Qwen4-35B-NVFP4")
    assert "--mmproj" in model_cards.render_model_card("balllvin/Qwen4-35B-GGUF")

    assert model_cards.verify_all() == 0


def test_qwen4_physics_and_nvfp4_codec(tmp_path: Path) -> None:
    model_dir = tmp_path / "q4"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "text_config": {
            "max_position_embeddings": 1048576,
            "layer_types": ["linear_attention"] * 30 + ["indexed_attention"] * 10,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_key_head_dim": 128,
        }
    }))

    ctx_small = qwen4_physics.compute_physical_context_limit(model_dir, 20 * (1024**3), batch_size=8)
    ctx_large = qwen4_physics.compute_physical_context_limit(model_dir, 200 * (1024**3), batch_size=1)
    assert ctx_small >= 4096 and ctx_small % 1024 == 0
    assert ctx_large > ctx_small
    assert ctx_large <= 1048576

    assert qwen4_physics.compute_physics_max_tokens(1000, context_limit=8192) == 8192 - 1000 - 64
    assert qwen4_physics.compute_physics_max_tokens(8100, context_limit=8192) == 256

    hit_tok, reason_tok = qwen4_physics.detect_repetition_loop("", token_ids=[42] * 40)
    assert hit_tok and "tok_repeat" in reason_tok
    hit_txt, reason_txt = qwen4_physics.detect_repetition_loop(("alpha beta gamma delta epsilon zeta eta theta " * 6).strip())
    assert hit_txt and "exact_cycle" in reason_txt
    blk = "The model keeps repeating the exact same analytical sentence over and over again for testing "  # 93 chars
    hit_near, reason_near = qwen4_physics.detect_repetition_loop(f"{blk}1! {blk}2! {blk}3! ")  # 3 * 96 chars
    assert hit_near and "near_cycle" in reason_near
    ok_hit, _ = qwen4_physics.detect_repetition_loop("----------------------------------------\nnormal code output\n")
    assert not ok_hit

    # NVFP4 codec roundtrip & tied scale checker
    w = torch.randn(16, 32, dtype=torch.float32) * 0.1
    packed, sc, ws2 = nvfp4_codec.encode(w, method="mse")
    err = nvfp4_codec.requant_error(w, packed, sc, ws2)
    assert err["rel_rmse"] < 0.20

    nv_dir = tmp_path / "nv_tied"
    nv_dir.mkdir()
    save_file({
        "model.layers.0.self_attn.q_proj.weight_scale_2": torch.tensor([ws2], dtype=torch.float32),
        "model.layers.0.self_attn.k_proj.weight_scale_2": torch.tensor([ws2], dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight_scale_2": torch.tensor([ws2], dtype=torch.float32),
    }, str(nv_dir / "model-00001-of-00001.safetensors"))
    assert fused_scales.untied(nv_dir, arch="generic") == []


def test_train_qad_fp8_safetensors_loader_and_roundtrip(tmp_path: Path) -> None:
    w = torch.randn(8, 16, dtype=torch.float32) * 0.2
    sc = train_qad_fp8.fp8_tensor_or_channel_scale(w, "per-channel")
    codes = train_qad_fp8.fp8_codes_for(w, sc)
    rec = train_qad_fp8.fp8_decode(codes, sc)
    assert torch.allclose(w, rec, atol=0.05, rtol=0.12)

    # Synthetic sharded safetensors directory with cross-shard dense scale & 2D experts
    sdir = tmp_path / "fp8_sharded"
    sdir.mkdir()
    q_w = torch.ones((4, 8), dtype=torch.float32).to(torch.float8_e4m3fn)
    q_s = torch.full((4, 1), 0.25, dtype=torch.float32)

    exp_tensors: dict[str, torch.Tensor] = {}
    for eid in (0, 1):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            rows, cols = (6, 4) if proj != "down_proj" else (4, 6)
            exp_tensors[f"model.language_model.layers.0.mlp.experts.{eid}.{proj}.weight"] = (
                torch.ones((rows, cols), dtype=torch.float32).to(torch.float8_e4m3fn)
            )
            exp_tensors[f"model.language_model.layers.0.mlp.experts.{eid}.{proj}.weight_scale"] = (
                torch.full((rows, 1), 0.5 + eid * 0.1, dtype=torch.float32)
            )

    shard1 = {"model.language_model.layers.0.self_attn.q_proj.weight": q_w}
    shard2 = {"model.language_model.layers.0.self_attn.q_proj.weight_scale": q_s, **exp_tensors}
    save_file(shard1, str(sdir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(sdir / "model-00002-of-00002.safetensors"))

    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (sdir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

    loaded = train_qad_fp8.load_fp8_ptq_state(sdir)
    q_entry = loaded["layers.0.self_attn.q_proj"]
    assert q_entry["weight"].shape == (4, 8)
    assert q_entry["scale"] is not None and torch.allclose(q_entry["scale"], q_s)

    gu = loaded["layers.0.mlp.experts.gate_up_proj"]
    dn = loaded["layers.0.mlp.experts.down_proj"]
    assert gu["weight"].shape == (2, 12, 4)
    assert gu["scale"].shape == (2, 12, 1)
    assert dn["weight"].shape == (2, 4, 6)
    assert dn["scale"].shape == (2, 4, 1)


def test_convert_peft_to_mlx_mapping_and_conversion(tmp_path: Path) -> None:
    assert convert_peft_to_mlx.map_peft_module_to_mlx(
        "model.language_model.layers.3.self_attn.q_proj", target_root="model"
    ) == "language_model.model.layers.3.self_attn.q_proj"
    assert convert_peft_to_mlx.map_peft_module_to_mlx(
        "model.layers.3.self_attn.k_proj", target_root="language_model"
    ) == "model.layers.3.self_attn.k_proj"
    with pytest.raises(ValueError):
        convert_peft_to_mlx.map_peft_module_to_mlx("lm_head")

    rank, scale, dropout = convert_peft_to_mlx.validate_peft_config({
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_rslora": True,
    })
    assert rank == 16 and abs(scale - 8.0) < 1e-6 and abs(dropout - 0.05) < 1e-6
    with pytest.raises(ValueError):
        convert_peft_to_mlx.validate_peft_config({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "use_dora": True})

    peft_dir = tmp_path / "peft"
    mlx_dir = tmp_path / "mlx"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "base_model_name_or_path": "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    }))
    a_t = torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16)
    b_t = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    save_file({
        "base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_A.weight": a_t,
        "base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_B.weight": b_t,
    }, str(peft_dir / "adapter_model.safetensors"))

    summary = convert_peft_to_mlx.convert_peft_to_mlx(src_dir=peft_dir, out_dir=mlx_dir, dtype="float32")
    assert summary["rank"] == 4
    assert summary["num_layers"] == 8
    mlx_cfg = json.loads((mlx_dir / "adapter_config.json").read_text())
    assert mlx_cfg["lora_parameters"]["keys"] == ["language_model.model.layers.7.self_attn.q_proj"]
    with safe_open(str(mlx_dir / "adapters.safetensors"), framework="pt", device="cpu") as f:
        assert torch.allclose(f.get_tensor("language_model.model.layers.7.self_attn.q_proj.lora_a"), a_t.t())
        assert torch.allclose(f.get_tensor("language_model.model.layers.7.self_attn.q_proj.lora_b"), b_t.t())


def test_pipeline_cli_help() -> None:
    for args in (
        ["--help"],
        ["adapter", "--help"],
        ["qad", "--help"],
        ["dflash2", "--help"],
        ["bsd", "--help"],
        ["cards", "--help"],
        ["publish", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "pipeline.cli", *args],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"pipeline.cli {args} failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()
