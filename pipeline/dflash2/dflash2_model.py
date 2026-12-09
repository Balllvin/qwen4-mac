#!/usr/bin/env python3
"""Exact PyTorch implementation of RadixArk/Qwen4-35B-A3B-Dflash2 matching llama.cpp-d1
(src/models/dflash.cpp + src/models/dflash2.cpp).

Supports:
  - exact single-block forward for llama.cpp-d1 parity verification
  - batched multi-anchor forward over a document of length T with exact sliding-window causal mask
  - exact DFlash2 bilinear candidate selector (variable selector_top_k up to 44)
  - safetensors load/save for direct convert_hf_to_gguf.py export
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xn * weight.float()).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_rope_cache(positions: torch.Tensor, head_dim: int = 128, theta: float = 1e7, dtype=torch.bfloat16):
    """positions: 1-D or N-D int/float tensor -> (cos, sin) with trailing dim = head_dim."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [..., H, D], cos/sin: [..., 1, D]
    return (x.float() * cos.float() + rotate_half(x.float()) * sin.float()).to(x.dtype)


def dynamic_causal_conv(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    side: int,
    kernel_size: int = 2,
    group_size: int = 16,
) -> torch.Tensor:
    """Exact match to llama_model_dflash::build_dflash2_conv (src/models/dflash2.cpp:53-116).

    hidden:  [M, B, H]
    dynamic: [M, B, 2 * kernel_size * n_groups]
    base:    [2, kernel_size, H]
    """
    M, B, H = hidden.shape
    n_groups = H // group_size
    # ggml reshape_4d(dynamic, n_groups, kernel_size, 2, n_tokens) -> PyTorch [M, B, 2, kernel_size, n_groups]
    coeffs = dynamic.view(M, B, 2, kernel_size, n_groups)[:, :, side]  # [M, B, K, n_groups]
    coeff_all = coeffs.unsqueeze(-1).expand(M, B, kernel_size, n_groups, group_size).reshape(M, B, kernel_size, H)
    weight_all = coeff_all.float() + base[side].float().unsqueeze(0).unsqueeze(0)  # [M, B, K, H]

    n_taps = min(kernel_size, B)
    hf = hidden.float()
    out = weight_all[:, :, 0, :] * hf
    for tap in range(1, n_taps):
        shifted = F.pad(hf[:, :-tap, :], (0, 0, tap, 0))
        out = out + weight_all[:, :, tap, :] * shifted
    return out.to(hidden.dtype)


class DFlash2Layer(nn.Module):
    def __init__(self, hidden_size=2048, num_heads=16, num_kv_heads=2, head_dim=128,
                 intermediate_size=6144, conv_kernel_size=2, conv_group_size=16, eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size
        self.conv_group_size = conv_group_size
        self.eps = eps
        projected = 2 * conv_kernel_size * (hidden_size // conv_group_size)

        self.input_layernorm_weight = nn.Parameter(torch.ones(hidden_size))
        self.attn_conv_base = nn.Parameter(torch.zeros(2, conv_kernel_size, hidden_size))
        self.attn_conv_proj = nn.Parameter(torch.zeros(projected, hidden_size))
        self.q_proj = nn.Parameter(torch.zeros(num_heads * head_dim, hidden_size))
        self.k_proj = nn.Parameter(torch.zeros(num_kv_heads * head_dim, hidden_size))
        self.v_proj = nn.Parameter(torch.zeros(num_kv_heads * head_dim, hidden_size))
        self.o_proj = nn.Parameter(torch.zeros(hidden_size, num_heads * head_dim))
        self.q_norm_weight = nn.Parameter(torch.ones(head_dim))
        self.k_norm_weight = nn.Parameter(torch.ones(head_dim))

        self.post_attention_layernorm_weight = nn.Parameter(torch.ones(hidden_size))
        self.mlp_conv_base = nn.Parameter(torch.zeros(2, conv_kernel_size, hidden_size))
        self.mlp_conv_proj = nn.Parameter(torch.zeros(projected, hidden_size))
        self.gate_proj = nn.Parameter(torch.zeros(intermediate_size, hidden_size))
        self.up_proj = nn.Parameter(torch.zeros(intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.zeros(hidden_size, intermediate_size))

    def project_ctx_kv(self, inp_g: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor):
        """inp_g: [T, H] -> K_ctx, V_ctx: [T, num_kv_heads, head_dim]."""
        T = inp_g.shape[0]
        k = F.linear(inp_g, self.k_proj).view(T, self.num_kv_heads, self.head_dim)
        v = F.linear(inp_g, self.v_proj).view(T, self.num_kv_heads, self.head_dim)
        k = rms_norm(k, self.k_norm_weight, self.eps)
        k = apply_rope(k, cos_ctx.unsqueeze(1), sin_ctx.unsqueeze(1))
        return k, v

    def forward_blocks(
        self,
        x: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """x: [M, B, H], k_ctx/v_ctx: [T, kv_h, D], cos_blk/sin_blk: [M, B, D],
        attn_mask: [M*B, T + M*B] boolean (True = attend) or float additive mask."""
        M, B, H = x.shape
        T = k_ctx.shape[0]
        n_rep = self.num_heads // self.num_kv_heads

        h = rms_norm(x, self.input_layernorm_weight, self.eps)
        attn_dyn = F.linear(h, self.attn_conv_proj)
        h = dynamic_causal_conv(h, attn_dyn, self.attn_conv_base, 0, self.conv_kernel_size, self.conv_group_size)

        q = F.linear(h, self.q_proj).view(M, B, self.num_heads, self.head_dim)
        k = F.linear(h, self.k_proj).view(M, B, self.num_kv_heads, self.head_dim)
        v = F.linear(h, self.v_proj).view(M, B, self.num_kv_heads, self.head_dim)

        q = rms_norm(q, self.q_norm_weight, self.eps)
        k = rms_norm(k, self.k_norm_weight, self.eps)

        q = apply_rope(q, cos_blk.unsqueeze(2), sin_blk.unsqueeze(2))
        k = apply_rope(k, cos_blk.unsqueeze(2), sin_blk.unsqueeze(2))

        # Assemble [1, H_q, M*B, D] and [1, H_q, T + M*B, D]
        q_flat = q.reshape(M * B, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        k_all = torch.cat([k_ctx, k.reshape(M * B, self.num_kv_heads, self.head_dim)], dim=0)
        v_all = torch.cat([v_ctx, v.reshape(M * B, self.num_kv_heads, self.head_dim)], dim=0)
        k_all = k_all.repeat_interleave(n_rep, dim=1).transpose(0, 1).unsqueeze(0)
        v_all = v_all.repeat_interleave(n_rep, dim=1).transpose(0, 1).unsqueeze(0)

        # Explicit attention in fp32 scores for MPS numerical stability with arbitrary masks
        scale = 1.0 / math.sqrt(self.head_dim)
        out = F.scaled_dot_product_attention(q_flat, k_all, v_all, attn_mask=attn_mask, scale=scale)
        out = out.squeeze(0).transpose(0, 1).reshape(M, B, H)
        out = F.linear(out, self.o_proj)
        out = dynamic_causal_conv(out, attn_dyn, self.attn_conv_base, 1, self.conv_kernel_size, self.conv_group_size)

        ffn_inp = x + out
        h2 = rms_norm(ffn_inp, self.post_attention_layernorm_weight, self.eps)
        ffn_dyn = F.linear(h2, self.mlp_conv_proj)
        h2 = dynamic_causal_conv(h2, ffn_dyn, self.mlp_conv_base, 0, self.conv_kernel_size, self.conv_group_size)

        ffn_out = F.linear(F.silu(F.linear(h2, self.gate_proj)) * F.linear(h2, self.up_proj), self.down_proj)
        ffn_out = dynamic_causal_conv(ffn_out, ffn_dyn, self.mlp_conv_base, 1, self.conv_kernel_size, self.conv_group_size)
        return ffn_inp + ffn_out


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        dc = cfg["dflash_config"]
        self.hidden_size = cfg["hidden_size"]
        self.vocab_size = cfg["vocab_size"]
        self.num_layers = cfg["num_hidden_layers"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.intermediate_size = cfg["intermediate_size"]
        self.eps = cfg.get("rms_norm_eps", 1e-6)
        self.rope_theta = float(cfg.get("rope_theta", 1e7))
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.block_size = int(dc.get("block_size", 8))
        self.mask_token_id = int(dc["mask_token_id"])
        self.n_target_layers = len(dc["target_layer_ids"])
        self.conv_kernel_size = int(dc["conv_kernel_size"])
        self.conv_group_size = int(dc["conv_group_size"])
        self.selector_rank = int(dc["selector_rank"])
        self.selector_top_k = int(dc["selector_top_k"])

        self.fc = nn.Parameter(torch.zeros(self.hidden_size, self.n_target_layers * self.hidden_size))
        self.hidden_norm_weight = nn.Parameter(torch.ones(self.hidden_size))
        self.layers = nn.ModuleList([
            DFlash2Layer(
                self.hidden_size, self.num_heads, self.num_kv_heads, self.head_dim,
                self.intermediate_size, self.conv_kernel_size, self.conv_group_size, self.eps,
            )
            for _ in range(self.num_layers)
        ])
        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size))

        self.selector_hidden = nn.Parameter(torch.zeros(self.selector_rank, self.hidden_size))
        self.selector_predecessor = nn.Parameter(torch.zeros(self.vocab_size, self.selector_rank))
        self.selector_successor = nn.Parameter(torch.zeros(self.vocab_size, self.selector_rank))

    def load_safetensors(self, path: str, dtype=torch.bfloat16):
        with safe_open(path, framework="pt") as f:
            sd = {k: f.get_tensor(k).to(dtype) for k in f.keys()}
        with torch.no_grad():
            self.fc.data.copy_(sd["fc.weight"])
            self.hidden_norm_weight.data.copy_(sd["hidden_norm.weight"])
            self.norm_weight.data.copy_(sd["norm.weight"])
            self.selector_hidden.data.copy_(sd["candidate_selector.hidden_projection.weight"])
            self.selector_predecessor.data.copy_(sd["candidate_selector.predecessor_codebook"])
            self.selector_successor.data.copy_(sd["candidate_selector.successor_codebook"])
            for i, layer in enumerate(self.layers):
                p = f"layers.{i}."
                layer.input_layernorm_weight.data.copy_(sd[p + "input_layernorm.weight"])
                layer.attn_conv_base.data.copy_(sd[p + "attention_conv.base_kernel"])
                layer.attn_conv_proj.data.copy_(sd[p + "attention_conv.kernel_projection.weight"])
                layer.q_proj.data.copy_(sd[p + "self_attn.q_proj.weight"])
                layer.k_proj.data.copy_(sd[p + "self_attn.k_proj.weight"])
                layer.v_proj.data.copy_(sd[p + "self_attn.v_proj.weight"])
                layer.o_proj.data.copy_(sd[p + "self_attn.o_proj.weight"])
                layer.q_norm_weight.data.copy_(sd[p + "self_attn.q_norm.weight"])
                layer.k_norm_weight.data.copy_(sd[p + "self_attn.k_norm.weight"])
                layer.post_attention_layernorm_weight.data.copy_(sd[p + "post_attention_layernorm.weight"])
                layer.mlp_conv_base.data.copy_(sd[p + "mlp_conv.base_kernel"])
                layer.mlp_conv_proj.data.copy_(sd[p + "mlp_conv.kernel_projection.weight"])
                layer.gate_proj.data.copy_(sd[p + "mlp.gate_proj.weight"])
                layer.up_proj.data.copy_(sd[p + "mlp.up_proj.weight"])
                layer.down_proj.data.copy_(sd[p + "mlp.down_proj.weight"])
        return self

    def save_safetensors(self, out_dir: str, selector_top_k: Optional[int] = None):
        os.makedirs(out_dir, exist_ok=True)
        sd = {
            "fc.weight": self.fc.detach().to(torch.bfloat16).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "norm.weight": self.norm_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.hidden_projection.weight": self.selector_hidden.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.predecessor_codebook": self.selector_predecessor.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.successor_codebook": self.selector_successor.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}."
            sd[p + "input_layernorm.weight"] = layer.input_layernorm_weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "attention_conv.base_kernel"] = layer.attn_conv_base.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "attention_conv.kernel_projection.weight"] = layer.attn_conv_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.q_proj.weight"] = layer.q_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.k_proj.weight"] = layer.k_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.v_proj.weight"] = layer.v_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.o_proj.weight"] = layer.o_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.q_norm.weight"] = layer.q_norm_weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "self_attn.k_norm.weight"] = layer.k_norm_weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "post_attention_layernorm.weight"] = layer.post_attention_layernorm_weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "mlp_conv.base_kernel"] = layer.mlp_conv_base.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "mlp_conv.kernel_projection.weight"] = layer.mlp_conv_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "mlp.gate_proj.weight"] = layer.gate_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "mlp.up_proj.weight"] = layer.up_proj.detach().to(torch.bfloat16).cpu().contiguous()
            sd[p + "mlp.down_proj.weight"] = layer.down_proj.detach().to(torch.bfloat16).cpu().contiguous()
        save_file(sd, os.path.join(out_dir, "model.safetensors"))
        cfg = json.loads(json.dumps(self.cfg))
        if selector_top_k is not None:
            cfg["dflash_config"]["selector_top_k"] = int(selector_top_k)
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

    def encode_context(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: [T, 5*H] -> inp_g: [T, H]."""
        return rms_norm(F.linear(feats, self.fc), self.hidden_norm_weight, self.eps)

    def build_block_mask(self, anchor_pos: torch.Tensor, ctx_pos: torch.Tensor, B: int) -> torch.Tensor:
        """Exact causal + sliding-window mask for M blocks of size B over T context positions.
        anchor_pos: [M] (positions of anchors in the document; context strictly before anchor_pos is visible)
        ctx_pos:    [T] (positions of context rows)
        Returns float additive mask [1, 1, M*B, T + M*B] (0.0 = attend, -inf = mask).
        """
        device = anchor_pos.device
        M = anchor_pos.shape[0]
        T = ctx_pos.shape[0]
        offsets = torch.arange(B, device=device)
        q_pos = (anchor_pos[:, None] + offsets[None, :]).reshape(M * B)  # [M*B]
        q_anchor = anchor_pos[:, None].expand(M, B).reshape(M * B)       # [M*B]
        q_blk = torch.arange(M, device=device)[:, None].expand(M, B).reshape(M * B)
        q_off = offsets[None, :].expand(M, B).reshape(M * B)

        # Context part: ctx_pos < anchor_pos AND q_pos - ctx_pos < sliding_window
        ctx_ok = (ctx_pos[None, :] < q_anchor[:, None]) & ((q_pos[:, None] - ctx_pos[None, :]) < self.sliding_window)

        # Block part: same block m AND k_off <= q_off
        k_blk = q_blk
        k_off = q_off
        blk_ok = (k_blk[None, :] == q_blk[:, None]) & (k_off[None, :] <= q_off[:, None])

        allow = torch.cat([ctx_ok, blk_ok], dim=1)  # [M*B, T + M*B]
        mask = torch.full((1, 1, M * B, T + M * B), float("-inf"), device=device, dtype=torch.float32)
        mask.masked_fill_(allow.unsqueeze(0).unsqueeze(0), 0.0)
        return mask

    def forward_hidden(
        self,
        feats: torch.Tensor,
        ctx_pos: torch.Tensor,
        anchor_pos: torch.Tensor,
        block_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        feats:      [T, 5*H] target layer features
        ctx_pos:    [T] integer positions of feats
        anchor_pos: [M] integer positions of each block's anchor (slot 0)
        block_emb:  [M, B, H] target token embeddings for [anchor, MASK*(B-1)]
        Returns h_final: [M, B, H].
        """
        M, B, H = block_emb.shape
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.fc.dtype
        inp_g = self.encode_context(feats.to(dtype))
        cos_ctx, sin_ctx = build_rope_cache(ctx_pos, self.head_dim, self.rope_theta, dtype=dtype)
        q_pos = anchor_pos[:, None] + torch.arange(B, device=anchor_pos.device)[None, :]
        cos_blk, sin_blk = build_rope_cache(q_pos, self.head_dim, self.rope_theta, dtype=dtype)
        attn_mask = self.build_block_mask(anchor_pos, ctx_pos, B).to(dtype)

        x = block_emb.to(dtype)
        for layer in self.layers:
            k_ctx, v_ctx = layer.project_ctx_kv(inp_g, cos_ctx, sin_ctx)
            x = layer.forward_blocks(x, k_ctx, v_ctx, cos_blk, sin_blk, attn_mask)
        return rms_norm(x, self.norm_weight, self.eps)

    def selector_scores(
        self,
        h_final: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        prev_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact DFlash2 selector scores for positions 1..B-1.

        h_final:    [M, S, H]   (S = B-1 draft positions)
        unary:      [M, S, K]   unary logits at candidates
        candidates: [M, S, K]   candidate token ids
        prev_ids:   [M, S]      predecessor token id for each slot
        Returns scores: [M, S, K] in float32.
        """
        gate = F.linear(h_final.float(), self.selector_hidden.float())    # [M, S, R]
        prev_vec = self.selector_predecessor[prev_ids].float()            # [M, S, R]
        cond = prev_vec * gate                                            # [M, S, R]
        succ_vec = self.selector_successor[candidates].float()            # [M, S, K, R]
        pairwise = torch.einsum("mskr,msr->msk", succ_vec, cond)          # [M, S, K]
        return unary.float() + pairwise
