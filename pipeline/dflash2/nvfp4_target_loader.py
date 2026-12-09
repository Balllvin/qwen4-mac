#!/usr/bin/env python3
"""Memory-frugal CUDA loader for canonical `W4A16_NVFP4` Qwen4-35B + optional PEFT LoRA.

Designed for 24 GB VRAM (Colab L4) + 52 GB host RAM:
- Instantiates `Qwen4MoeForCausalLM` text backbone on `meta` device (zero BF16 allocation).
- Keeps 128 FP8 (`F8_E4M3`) `ngram_embedding` shards (~20.5 GB) on CPU RAM with on-demand lookup.
- Keeps packed NVFP4 dense linears on CUDA (~1.55 GB) and unpacks per-forward in BF16.
- Stacks 256 routed MoE experts per layer as packed NVFP4 (`gate_up` + `down`), keeping up to
  `gpu_expert_layers` on CUDA (default 32 -> ~14.5 GB) and remaining layers on CPU RAM with
  active-expert H2D gather during forward.
- Wraps optional `adapters/peft` matrices (`r=32, alpha=64`) with toggleable enable/disable
  so training/extraction can mix LoRA-on and base trajectories without reloading weights.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from nvfp4_codec import decode as nvfp4_decode_2d

E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_e2m1_lut(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    key = (device, dtype)
    lut = E4M3_LUT_CACHE.get(key)
    if lut is None:
        table = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=dtype,
            device=device,
        )
        byte_vals = torch.arange(256, device=device, dtype=torch.long)
        lo = table[byte_vals & 0xF]
        hi = table[(byte_vals >> 4) & 0xF]
        lut = torch.stack((lo, hi), dim=1).contiguous()  # [256, 2]
        E4M3_LUT_CACHE[key] = lut
    return lut


def dequant_nvfp4_fast(
    packed_u8: torch.Tensor,
    scale_f8: torch.Tensor,
    ws2: float | torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack `[..., in_dim // 2]` uint8 + `[..., in_dim // 16]` E4M3 + scalar/1D ws2 to `dtype`."""
    lut = _get_e2m1_lut(packed_u8.device, dtype=dtype)
    vals = lut[packed_u8.to(torch.long)]  # [..., in_dim // 2, 2]
    *prefix, half_k, _ = vals.shape
    vals = vals.reshape(*prefix, half_k // 8, 16)
    s = scale_f8.to(dtype=dtype).unsqueeze(-1)
    if isinstance(ws2, torch.Tensor):
        w2 = ws2.to(device=packed_u8.device, dtype=dtype)
        while w2.ndim < s.ndim:
            w2 = w2.unsqueeze(-1)
        s = s * w2
    else:
        s = s * float(ws2)
    return (vals * s).reshape(*prefix, half_k * 2)


class PackedNVFP4LinearInfer(nn.Module):
    def __init__(
        self,
        weight_u8: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features = int(weight_u8.shape[0])
        self.in_features = int(weight_u8.shape[1]) * 2
        self.register_buffer("weight_u8", weight_u8.contiguous(), persistent=False)
        self.register_buffer("weight_scale", weight_scale.contiguous(), persistent=False)
        self.register_buffer("weight_scale_2", weight_scale_2.reshape(1).float().contiguous(), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous(), persistent=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequant_nvfp4_fast(self.weight_u8, self.weight_scale, self.weight_scale_2[0], dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class ToggleableLoRALinear(nn.Module):
    def __init__(self, base: nn.Module, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> None:
        super().__init__()
        self.base = base
        self.scaling = float(scaling)
        self.enabled = True
        self.register_buffer("lora_A", lora_a.to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("lora_B", lora_b.to(torch.bfloat16).contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled:
            h = F.linear(x.to(self.lora_A.dtype), self.lora_A)
            delta = F.linear(h, self.lora_B) * self.scaling
            y = y + delta.to(y.dtype)
        return y


class PackedNVFP4ExpertsInfer(nn.Module):
    """Exact inference replacement for `Qwen4MoeTextExperts` over 3D packed NVFP4 tensors."""

    def __init__(
        self,
        gu_w: torch.Tensor,
        gu_s: torch.Tensor,
        gu_ws2: torch.Tensor,
        dn_w: torch.Tensor,
        dn_s: torch.Tensor,
        dn_ws2: torch.Tensor,
        act_fn: Any,
        *,
        compute_device: torch.device,
    ) -> None:
        super().__init__()
        self.num_experts = int(gu_w.shape[0])
        self.intermediate_dim = int(dn_w.shape[2]) * 2
        self.hidden_dim = int(dn_w.shape[1])
        self.act_fn = act_fn
        self.compute_device = compute_device
        # Keep tensors on their assigned device (CUDA or pinned/CPU if offloaded)
        self.register_buffer("gu_w", gu_w.contiguous(), persistent=False)
        self.register_buffer("gu_s", gu_s.contiguous(), persistent=False)
        self.register_buffer("gu_ws2", gu_ws2.float().contiguous(), persistent=False)
        self.register_buffer("dn_w", dn_w.contiguous(), persistent=False)
        self.register_buffer("dn_s", dn_s.contiguous(), persistent=False)
        self.register_buffer("dn_ws2", dn_ws2.float().contiguous(), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        in_shape = hidden_states.shape
        x = hidden_states.reshape(-1, in_shape[-1])
        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        wts = top_k_weights.reshape(-1, top_k_weights.shape[-1])

        out = torch.zeros_like(x)
        # Flatten (token_idx, k_slot) -> unique active expert IDs
        num_tokens, top_k = idx.shape
        flat_e = idx.reshape(-1)
        flat_t = torch.arange(num_tokens, device=x.device, dtype=torch.long).unsqueeze(1).expand(num_tokens, top_k).reshape(-1)
        flat_w = wts.reshape(-1).to(x.dtype)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_t = flat_t[order]
        sorted_w = flat_w[order]

        unique_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
        offsets = torch.cat((torch.zeros(1, device=x.device, dtype=torch.long), counts.cumsum(0)))

        dev = x.device
        gu_on_cpu = self.gu_w.device.type == "cpu"
        ue_list = unique_e.tolist()
        off_list = offsets.tolist()

        # Chunk active-expert transfer & dequant in groups of 32 to bound peak VRAM (~200 MB vs 1.6 GB).
        chunk_exp = 32
        n_active = len(ue_list)
        for c0 in range(0, n_active, chunk_exp):
            c1 = min(n_active, c0 + chunk_exp)
            if gu_on_cpu:
                ue_sub = unique_e[c0:c1].cpu()
                gu_w_b = self.gu_w[ue_sub].to(dev, non_blocking=True)
                gu_s_b = self.gu_s[ue_sub].to(dev, non_blocking=True)
                gu_ws2_b = self.gu_ws2[ue_sub].to(dev, non_blocking=True)
                dn_w_b = self.dn_w[ue_sub].to(dev, non_blocking=True)
                dn_s_b = self.dn_s[ue_sub].to(dev, non_blocking=True)
                dn_ws2_b = self.dn_ws2[ue_sub].to(dev, non_blocking=True)
            else:
                ue_sub = unique_e[c0:c1]
                gu_w_b = self.gu_w[ue_sub]
                gu_s_b = self.gu_s[ue_sub]
                gu_ws2_b = self.gu_ws2[ue_sub]
                dn_w_b = self.dn_w[ue_sub]
                dn_s_b = self.dn_s[ue_sub]
                dn_ws2_b = self.dn_ws2[ue_sub]

            w_gu_c = dequant_nvfp4_fast(gu_w_b, gu_s_b, gu_ws2_b, dtype=x.dtype)
            w_dn_c = dequant_nvfp4_fast(dn_w_b, dn_s_b, dn_ws2_b, dtype=x.dtype)

            for idx_in_chunk, i in enumerate(range(c0, c1)):
                s = off_list[i]
                e = off_list[i + 1]
                tok_ids = sorted_t[s:e]
                weights_i = sorted_w[s:e].unsqueeze(-1)
                inp = x[tok_ids]
                gu_proj = F.linear(inp, w_gu_c[idx_in_chunk])
                gate, up = gu_proj.chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                dn_proj = F.linear(act, w_dn_c[idx_in_chunk]) * weights_i
                out.index_add_(0, tok_ids, dn_proj.to(out.dtype))

        return out.reshape(in_shape)


class ShardedFP8NgramEmbedding(nn.Module):
    """Holds sharded F8_E4M3 ngram_embedding on CPU RAM without BF16 expansion."""

    def __init__(self, shards_w: list[torch.Tensor], shards_s: list[float], out_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.shards_w = shards_w  # CPU F8_E4M3 tensors of shape [shard_rows, dim]
        self.shards_s = [float(x) for x in shards_s]
        self.out_dtype = out_dtype
        self.shard_rows = int(shards_w[0].shape[0])
        self.embed_dim = int(shards_w[0].shape[1])
        # Dummy CPU tensor so Qwen4MoeTextNGramEmbedding reads `.weight.device == cpu`
        self.register_buffer("weight", torch.empty((1,), dtype=out_dtype, device="cpu"), persistent=False)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = ngram_ids.shape
        flat = ngram_ids.reshape(-1).to(torch.long).cpu()
        s_idx = flat // self.shard_rows
        r_idx = flat % self.shard_rows
        out = torch.empty((flat.shape[0], self.embed_dim), dtype=self.out_dtype, device="cpu")
        for si in s_idx.unique().tolist():
            mask = s_idx == si
            rows = r_idx[mask]
            vals = self.shards_w[si][rows].to(torch.float32) * self.shards_s[si]
            out[mask] = vals.to(self.out_dtype)
        return out.reshape(*orig_shape, self.embed_dim)


def _normalize_key(raw_key: str) -> str:
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model.") :]
    return raw_key


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


def load_nvfp4_qwen4_with_optional_lora(
    model_dir: str | Path,
    *,
    lora_dir: str | Path | None = None,
    gpu_expert_layers: int = 30,
    cpu_embed: bool = False,
    device: str = "cuda:0",
    dtype: torch.dtype | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load `balllvin/Qwen4-35B-NVFP4` text backbone + optional PEFT LoRA onto T4/L4/A100 CUDA."""
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    mdir = Path(model_dir)
    dev = torch.device(device)
    if dtype is None:
        dtype = torch.float16 if torch.cuda.get_device_capability(dev)[0] < 8 else torch.bfloat16
    cfg = AutoConfig.from_pretrained(str(mdir))
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg.dtype = dtype

    index_path = mdir / "model.safetensors.index.json"
    idx = json.loads(index_path.read_text())
    weight_map: dict[str, str] = idx["weight_map"]

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)
    model.eval()

    # Map normalized key -> (shard_filename, raw_key)
    norm_to_raw: dict[str, tuple[str, str]] = {}
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    expert_keys: dict[tuple[int, int, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    ngram_shards: dict[int, dict[str, tuple[str, str]]] = defaultdict(dict)

    expert_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2)$")
    ngram_re = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.(weight|weight_scale)$")

    for raw_k, fname in weight_map.items():
        if "visual" in raw_k:
            continue
        nk = _normalize_key(raw_k)
        em = expert_re.match(nk)
        if em:
            lid, eid, proj, kind = int(em.group(1)), int(em.group(2)), em.group(3), em.group(4)
            expert_keys[(lid, eid, proj)][kind] = (fname, raw_k)
            shard_to_keys[fname].append(raw_k)
            continue
        nm = ngram_re.match(nk)
        if nm:
            sid, kind = int(nm.group(2)), nm.group(3)
            ngram_shards[sid][kind] = (fname, raw_k)
            shard_to_keys[fname].append(raw_k)
            continue
        norm_to_raw[nk] = (fname, raw_k)
        shard_to_keys[fname].append(raw_k)

    # Identify NVFP4 dense linears
    nvfp4_linears: set[str] = set()
    for nk in norm_to_raw:
        if nk.endswith(".weight_scale_2"):
            mod_name = nk[: -len(".weight_scale_2")]
            if f"{mod_name}.weight" in norm_to_raw and f"{mod_name}.weight_scale" in norm_to_raw:
                nvfp4_linears.add(mod_name)

    # Group tensor loads shard-by-shard to minimize file opens
    raw_tensors: dict[str, torch.Tensor] = {}
    needed_shards = sorted(shard_to_keys.keys())
    print(f"[nvfp4-loader] Loading {len(needed_shards)} safetensors shards from {mdir}...", flush=True)

    # First replace experts placeholders / load everything cleanly per shard
    # Store non-expert/non-ngram tensors into CPU dict temporarily, assemble as we finish
    ngram_w: list[torch.Tensor | None] = [None] * len(ngram_shards)
    ngram_s: list[float] = [1.0] * len(ngram_shards)

    num_layers = int(text_cfg.num_hidden_layers)
    num_experts = int(text_cfg.num_experts)
    hidden = int(text_cfg.hidden_size)
    inter = int(text_cfg.moe_intermediate_size)

    # Pre-allocate per-layer 3D packed expert storage on CPU (filled shard-by-shard, moved to CUDA per layer!)
    exp_storage: dict[int, dict[str, torch.Tensor]] = {}
    for lid in range(num_layers):
        exp_storage[lid] = {
            "gu_w": torch.empty((num_experts, 2 * inter, hidden // 2), dtype=torch.uint8),
            "gu_s": torch.empty((num_experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn),
            "gu_ws2": torch.ones((num_experts,), dtype=torch.float32),
            "dn_w": torch.empty((num_experts, hidden, inter // 2), dtype=torch.uint8),
            "dn_s": torch.empty((num_experts, hidden, inter // 16), dtype=torch.float8_e4m3fn),
            "dn_ws2": torch.ones((num_experts,), dtype=torch.float32),
        }

    # Reverse lookups for fast shard processing
    raw_to_meta: dict[str, tuple[str, Any]] = {}
    for nk, (_f, rk) in norm_to_raw.items():
        raw_to_meta[rk] = ("plain", nk)
    for (lid, eid, proj), d in expert_keys.items():
        for kind, (_f, rk) in d.items():
            raw_to_meta[rk] = ("exp", (lid, eid, proj, kind))
    for sid, d in ngram_shards.items():
        for kind, (_f, rk) in d.items():
            raw_to_meta[rk] = ("ng", (sid, kind))

    for fname in needed_shards:
        fpath = mdir / fname
        with safe_open(str(fpath), framework="pt", device="cpu") as f:
            for rk in shard_to_keys[fname]:
                tag, info = raw_to_meta[rk]
                t = f.get_tensor(rk)
                if tag == "ng":
                    sid, kind = info
                    if kind == "weight":
                        ngram_w[sid] = t
                    else:
                        ngram_s[sid] = float(t.reshape(-1)[0].item())
                elif tag == "exp":
                    lid, eid, proj, kind = info
                    st = exp_storage[lid]
                    if proj in ("gate_proj", "up_proj"):
                        row_off = 0 if proj == "gate_proj" else inter
                        if kind == "weight":
                            st["gu_w"][eid, row_off : row_off + inter].copy_(t)
                        elif kind == "weight_scale":
                            st["gu_s"][eid, row_off : row_off + inter].copy_(t)
                        elif kind == "weight_scale_2":
                            st["gu_ws2"][eid] = float(t.reshape(-1)[0].item())
                    else:  # down_proj
                        if kind == "weight":
                            st["dn_w"][eid].copy_(t)
                        elif kind == "weight_scale":
                            st["dn_s"][eid].copy_(t)
                        elif kind == "weight_scale_2":
                            st["dn_ws2"][eid] = float(t.reshape(-1)[0].item())
                else:
                    raw_tensors[info] = t

    # Swap NVFP4 dense linears
    for mod_name in sorted(nvfp4_linears):
        orig = _get_submodule(model, mod_name)
        bias = raw_tensors.pop(f"{mod_name}.bias", None)
        wrapped = PackedNVFP4LinearInfer(
            raw_tensors.pop(f"{mod_name}.weight"),
            raw_tensors.pop(f"{mod_name}.weight_scale"),
            raw_tensors.pop(f"{mod_name}.weight_scale_2"),
            bias=bias,
        ).to(dev)
        _set_submodule(model, mod_name, wrapped)

    # Swap ShardedFP8NgramEmbedding (stays on CPU RAM)
    assert all(x is not None for x in ngram_w), "Missing ngram shard!"
    ple_ng_path = "model.layers.1.ple.ple_embedding.ngram_embedding"
    _set_submodule(model, ple_ng_path, ShardedFP8NgramEmbedding(ngram_w, ngram_s, out_dtype=dtype))

    # Swap MoE experts (first gpu_expert_layers on CUDA, rest on CPU RAM)
    act_fn = model.model.layers[0].mlp.experts.act_fn
    for lid in range(num_layers):
        st = exp_storage.pop(lid)
        on_gpu = lid < gpu_expert_layers
        target_dev = dev if on_gpu else torch.device("cpu")
        mod = PackedNVFP4ExpertsInfer(
            st["gu_w"].to(target_dev),
            st["gu_s"].to(target_dev),
            st["gu_ws2"].to(target_dev),
            st["dn_w"].to(target_dev),
            st["dn_s"].to(target_dev),
            st["dn_ws2"].to(target_dev),
            act_fn=act_fn,
            compute_device=dev,
        )
        _set_submodule(model, f"model.layers.{lid}.mlp.experts", mod)

    # Load remaining non-quantized params & buffers onto CUDA (or CPU for embed_tokens if cpu_embed)
    for name, param in list(model.named_parameters()):
        if name in raw_tensors:
            val = raw_tensors.pop(name)
            t_dtype = dtype if val.dtype == torch.bfloat16 else (param.dtype if param.dtype != torch.float32 else val.dtype)
            p_dev = torch.device("cpu") if (cpu_embed and "embed_tokens" in name) else dev
            new_p = nn.Parameter(val.to(device=p_dev, dtype=t_dtype), requires_grad=False)
            parent_path, attr = name.rsplit(".", 1)
            setattr(_get_submodule(model, parent_path), attr, new_p)
        elif param.device.type == "meta":
            raise RuntimeError(f"Unpopulated meta parameter: {name}")

    if cpu_embed:
        emb = model.model.embed_tokens
        def _emb_pre(_m, args):
            mod_in = args[0]
            if isinstance(mod_in, torch.Tensor) and mod_in.device.type != "cpu":
                _m._q4_dev = mod_in.device
                return (mod_in.cpu(), *args[1:])
            _m._q4_dev = None
            return args
        def _emb_post(_m, _args, out):
            d = getattr(_m, "_q4_dev", None)
            return out.to(d) if d is not None else out
        emb.register_forward_pre_hook(_emb_pre)
        emb.register_forward_hook(_emb_post)

    # Populate non-persistent rotary_emb buffers (inv_freq & original_inv_freq) off meta device
    from transformers.models.qwen4_moe.modeling_qwen4_moe import ROPE_INIT_FUNCTIONS
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor) and mod.inv_freq.device.type == "meta":
            rcfg = getattr(mod, "config", text_cfg)
            rope_type = getattr(mod, "rope_type", "default")
            if rope_type == "default" and hasattr(mod, "compute_default_rope_parameters"):
                inv_freq, attention_scaling = mod.compute_default_rope_parameters(rcfg)
            elif rope_type == "axial" and hasattr(mod, "compute_axial_rope_parameters"):
                inv_freq, attention_scaling = mod.compute_axial_rope_parameters(rcfg)
            else:
                inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](rcfg, dev)
            mod.register_buffer("inv_freq", inv_freq.to(dev), persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.register_buffer("original_inv_freq", inv_freq.clone().to(dev), persistent=False)
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attention_scaling

    for name, buf in list(model.named_buffers()):
        if name in raw_tensors:
            val = raw_tensors.pop(name)
            bdev = torch.device("cpu") if "ngram_embedding" in name or "ple_embedding." in name else dev
            parent_path, attr = name.rsplit(".", 1)
            setattr(_get_submodule(model, parent_path), attr, val.to(device=bdev))
        elif buf.device.type == "meta":
            raise RuntimeError(f"Unpopulated meta buffer: {name}")

    # Ensure PLE ngram_embedding helper buffers match NGram forward
    for name, mod in model.named_modules():
        if name.endswith(".ple_embedding"):
            mod.layer_multipliers = mod.layer_multipliers.to(dev)
            mod.ngram_heads_vocab_sizes = mod.ngram_heads_vocab_sizes.to(dev)
            mod.ngram_heads_offsets = mod.ngram_heads_offsets.to(dev)

    lora_wrappers: list[ToggleableLoRALinear] = []
    if lora_dir is not None:
        ldir = Path(lora_dir)
        acfg = json.loads((ldir / "adapter_config.json").read_text())
        scaling = float(acfg["lora_alpha"]) / float(acfg["r"])
        lora_pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        with safe_open(str(ldir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                # e.g. base_model.model.model.language_model.layers.11.self_attn.k_proj.lora_A.weight
                nk = k
                if nk.startswith("base_model.model."):
                    nk = nk[len("base_model.model.") :]
                nk = _normalize_key(nk)
                if ".lora_A." in nk:
                    mod_p = nk.split(".lora_A.")[0]
                    lora_pairs[mod_p]["A"] = f.get_tensor(k).to(dev)
                elif ".lora_B." in nk:
                    mod_p = nk.split(".lora_B.")[0]
                    lora_pairs[mod_p]["B"] = f.get_tensor(k).to(dev)
        for mod_p, ab in sorted(lora_pairs.items()):
            base_m = _get_submodule(model, mod_p)
            wrapped = ToggleableLoRALinear(base_m, ab["A"].to(dtype), ab["B"].to(dtype), scaling)
            _set_submodule(model, mod_p, wrapped)
            lora_wrappers.append(wrapped)

    vram_gb = torch.cuda.memory_allocated(dev) / (1024**3)
    print(
        f"[nvfp4-loader] Ready! dtype={dtype} VRAM={vram_gb:.2f} GiB, gpu_expert_layers={gpu_expert_layers}/{num_layers}, "
        f"cpu_embed={cpu_embed}, lora_modules={len(lora_wrappers)}, leftover_raw={len(raw_tensors)}",
        flush=True,
    )
    return model, {"lora_wrappers": lora_wrappers, "gpu_expert_layers": gpu_expert_layers, "dtype": dtype}


def set_lora_enabled(model_meta: dict[str, Any], enabled: bool) -> None:
    for w in model_meta.get("lora_wrappers", ()):
        w.enabled = enabled
