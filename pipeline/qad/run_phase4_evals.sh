#!/usr/bin/env bash
set -euo pipefail

# Phase 4 E2E Verification on Colab for NVFP4 or FP8 QAD models:
#   (A) Base QAD (<track>_base) served WITH --enable-lora --lora-modules bscode=...
#       - Tests both base endpoint (`Qwen4-35B-A3B-OBLITERATED`) and LoRA (`bscode`).
#   (B) Merged bscode-splash (<track>_bscode) served WITHOUT LoRA.
#
# For each endpoint runs:
#   1. Official 40-prompt eval_refusal.py (<= 5.0% gate)
#   2. Live 120-turn long_horizon_agentic_stress.py (recording 1..25, 26..50, 51..100, 101..200+)
#   3. Tier-1 HTTP parity long_horizon_eval.py --mode http on eval_ref.jsonl.gz
#   4. 46-task sealed all_sealed_eval.jsonl (high + low reasoning) via colab_rollout_worker.py
#   5. Optional DFlash2 MAL@K=16 check (logs cleanly if weights unavailable or unsupported)
#   6. Enforces <100 MB .jsonl.gz cap, uploads results + episodes to HF, prints summary.

usage() {
  cat <<'EOF'
Usage: run_phase4_evals.sh --track {nvfp4,fp8} [options]

Options:
  --track {nvfp4,fp8}        Quantization track to verify (required)
  --base-dir PATH            Canonical Base QAD export dir
  --bscode-dir PATH          Canonical bscode-splash QAD export dir
  --lora-dir PATH            PEFT LoRA dir (default: /content/models/bscode_adapter)
  --out-dir PATH             Output dir (default: /content/out/<track>_phase4_evals)
  --port INT                 vLLM port (default: 8000)
  --proxy-port INT           Capture proxy base port (default: 8001)
  --stress-turns INT         Live agentic stress turn count (default: 120)
  --sealed-attempts INT      Attempts per effort on 46-task sealed eval (default: 1)
  --sealed-concurrency INT   Concurrent bscode workers on sealed eval (default: 4)
  --eval-ref PATH            Cached BF16 eval_ref.jsonl.gz path
  --tasks-jsonl PATH         Sealed eval tasks JSONL (default: /content/state/tasks/all_sealed_eval.jsonl)
  --dflash2-dir PATH         Optional DFlash2 weights dir
  --skip-upload              Skip HuggingFace upload of results
  -h, --help                 Show this help
EOF
}

TRACK=""
BASE_DIR=""
BSCODE_DIR=""
LORA_DIR="/content/models/bscode_adapter"
OUT_DIR=""
PORT=8000
PROXY_PORT=8001
STRESS_TURNS=120
SEALED_ATTEMPTS="${SEALED_ATTEMPTS:-1}"
SEALED_CONCURRENCY="${SEALED_CONCURRENCY:-4}"
EVAL_REF="/content/teacher_cache/eval_ref/eval_ref.jsonl.gz"
TASKS_JSONL="/content/state/tasks/all_sealed_eval.jsonl"
DFLASH2_DIR=""
SKIP_UPLOAD=0
KV_FORMAT="${KV_FORMAT:-nvfp4}"

while [ $# -gt 0 ]; do
  case "$1" in
    --track) TRACK="${2:-}"; shift 2 ;;
    --track=*) TRACK="${1#*=}"; shift ;;
    --base-dir) BASE_DIR="${2:-}"; shift 2 ;;
    --bscode-dir) BSCODE_DIR="${2:-}"; shift 2 ;;
    --lora-dir) LORA_DIR="${2:-}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --proxy-port) PROXY_PORT="${2:-}"; shift 2 ;;
    --stress-turns) STRESS_TURNS="${2:-}"; shift 2 ;;
    --sealed-attempts) SEALED_ATTEMPTS="${2:-}"; shift 2 ;;
    --sealed-concurrency) SEALED_CONCURRENCY="${2:-}"; shift 2 ;;
    --eval-ref) EVAL_REF="${2:-}"; shift 2 ;;
    --tasks-jsonl) TASKS_JSONL="${2:-}"; shift 2 ;;
    --dflash2-dir) DFLASH2_DIR="${2:-}"; shift 2 ;;
    --kv-format) KV_FORMAT="${2:-}"; shift 2 ;;
    --skip-upload) SKIP_UPLOAD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$TRACK" != "nvfp4" ] && [ "$TRACK" != "fp8" ]; then
  echo "ERROR: --track must be 'nvfp4' or 'fp8' (got: '$TRACK')" >&2
  usage >&2
  exit 2
fi

BASE_DIR="${BASE_DIR:-/content/out/${TRACK}_pass3c/exported_${TRACK}}"
BSCODE_DIR="${BSCODE_DIR:-/content/out/${TRACK}_bscode_splash/exported_${TRACK}}"
OUT_DIR="${OUT_DIR:-/content/out/${TRACK}_phase4_evals}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -n "${SCRIPTS_DIR:-}" ] && [ -n "${EVAL_DIR:-}" ]; then
  :
elif [ -d /content/q4_qad_bundle/scripts ]; then
  SCRIPTS_DIR=/content/q4_qad_bundle/scripts
  EVAL_DIR=/content/q4_qad_bundle/eval
else
  SCRIPTS_DIR="$SCRIPT_DIR"
  EVAL_DIR="$SCRIPT_DIR"
fi
ADAPTER_DIR="${ADAPTER_DIR:-${PIPELINE_DIR}/adapter}"

export PYTHONPATH="${SCRIPTS_DIR}:${EVAL_DIR}:${ADAPTER_DIR}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

PY="${PY_BIN:-$([ -x /content/train-venv/bin/python ] && echo /content/train-venv/bin/python || command -v python3)}"
HF="${HF_BIN:-$([ -x /content/train-venv/bin/hf ] && echo /content/train-venv/bin/hf || command -v hf || echo hf)}"
VLLM_BIN="${VLLM_BIN:-/content/vllm-venv/bin/vllm}"
SERVED_BASE="Qwen4-35B-A3B-OBLITERATED"
SERVED_LORA="bscode"
VLLM_URL="http://127.0.0.1:${PORT}/v1"

mkdir -p "$OUT_DIR"

log() {
  echo "[$(date -u +%FT%TZ)] [phase4:${TRACK}] $*"
}

stop_vllm() {
  if [ -f /content/vllm.pid ]; then
    local pid
    pid=$(cat /content/vllm.pid 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
    rm -f /content/vllm.pid
  fi
  pkill -f "[v]llm.entrypoints" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! pgrep -f "[v]llm.entrypoints" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  pkill -9 -f "[v]llm.entrypoints" 2>/dev/null || true
  sleep 2
}

trap stop_vllm EXIT

ensure_assets() {
  mkdir -p /content/logs /content/state /content/ut_tasks /content/teacher_cache/eval_ref
  if [ ! -f "$BASE_DIR/model.safetensors.index.json" ]; then
    log "Local base export not found at $BASE_DIR; syncing qad_models/${TRACK}_base from HF..."
    "$HF" download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "qad_models/${TRACK}_base/**" --local-dir /content/hf_models_dl
    BASE_DIR="/content/hf_models_dl/qad_models/${TRACK}_base"
  fi
  if [ ! -f "$BSCODE_DIR/model.safetensors.index.json" ]; then
    log "Local bscode export not found at $BSCODE_DIR; syncing qad_models/${TRACK}_bscode from HF..."
    "$HF" download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "qad_models/${TRACK}_bscode/**" --local-dir /content/hf_models_dl
    BSCODE_DIR="/content/hf_models_dl/qad_models/${TRACK}_bscode"
  fi
  if [ ! -f "$LORA_DIR/adapter_model.safetensors" ]; then
    log "Downloading balllvin/Qwen4-35B-A3B-OBLITERATED-bscode-adapted -> $LORA_DIR..."
    "$HF" download balllvin/Qwen4-35B-A3B-OBLITERATED-bscode-adapted --local-dir "$LORA_DIR"
  fi
  if [ ! -f "$TASKS_JSONL" ]; then
    log "Syncing sealed tasks from balllvin/qwen4-bscode-rl-state..."
    "$HF" download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "tasks/**" --local-dir /content/state
  fi
  if [ -f /content/state/tasks/ut_staging.tar.gz ] && [ ! -d /content/ut_tasks/tasks ]; then
    tar -xzf /content/state/tasks/ut_staging.tar.gz -C /content/ut_tasks
  fi
  if [ ! -f "$EVAL_REF" ]; then
    log "Downloading eval_ref.jsonl.gz from balllvin/qwen4-bscode-rl-state..."
    "$HF" download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "qad_teacher_cache/eval_ref/eval_ref.jsonl.gz" --local-dir /content/hf_cache_dl
    cp -f /content/hf_cache_dl/qad_teacher_cache/eval_ref/eval_ref.jsonl.gz "$EVAL_REF"
  fi
  if ! command -v bscode >/dev/null 2>&1 && [ -x /content/bscode_app/dist/cli.js ]; then
    ln -sf /content/bscode_app/dist/cli.js /usr/local/bin/bscode
  fi
}

prepare_and_verify_vllm_view() {
  local canon_dir="$1"
  local view_dir="$2"
  "$PY" - "$TRACK" "$canon_dir" "$view_dir" "$SCRIPTS_DIR" <<'PY'
import json
import sys
from pathlib import Path
from safetensors import safe_open

track, canon_s, view_s, scripts_s = sys.argv[1:5]
scripts_p = Path(scripts_s).resolve()
for cand in (scripts_p, scripts_p.parents[2] if len(scripts_p.parents) >= 3 else None):
    if cand and cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

canon_dir = Path(canon_s).resolve()
view_dir = Path(view_s)

if not (canon_dir / "model.safetensors.index.json").is_file():
    raise SystemExit(f"Missing canonical export at {canon_dir}")

def _view_valid(vdir: Path) -> bool:
    idx_p = vdir / "model.safetensors.index.json"
    cfg_p = vdir / "config.json"
    if not (idx_p.is_file() and cfg_p.is_file()):
        return False
    wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
    if not any(k.endswith(".mlp.experts.gate_up_proj") for k in wmap):
        return False
    for shard in set(wmap.values()):
        sp = vdir / shard
        if not sp.exists():
            return False
    return True

if track == "nvfp4":
    from fused_scales import assert_fused_scales_tied
    import export_nvfp4_qwen4 as exp4

    assert_fused_scales_tied(canon_dir, arch="generic")
    if not _view_valid(view_dir):
        print(f"[vllm-view] Creating NVFP4 vLLM view at {view_dir} from {canon_dir}...", flush=True)
        exp4.create_vllm_fused_view(canon_dir, view_dir)
    else:
        print(f"[vllm-view] Reusing existing NVFP4 vLLM view at {view_dir}", flush=True)
    assert_fused_scales_tied(view_dir, arch="generic")
    print(f"[vllm-view] assert_fused_scales_tied PASSED on canonical + vLLM view ({view_dir})", flush=True)
else:
    import export_fp8_qwen4 as exp8

    if not _view_valid(view_dir):
        idx = json.loads((canon_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") or {}
        gran = "per-channel"
        for k, shard in wmap.items():
            if k.endswith(".weight_scale") and "ngram_embedding" not in k:
                with safe_open(str(canon_dir / shard), framework="pt", device="cpu") as f:
                    shp = tuple(f.get_tensor(k).shape)
                gran = "per-tensor" if len(shp) <= 1 and (not shp or shp[0] == 1) else "per-channel"
                break
        print(f"[vllm-view] Creating FP8 ({gran}) vLLM view at {view_dir} from {canon_dir}...", flush=True)
        exp8.create_vllm_fp8_view(canon_dir, view_dir, scale_granularity=gran, vllm_quant_format="auto")
    else:
        print(f"[vllm-view] Reusing existing FP8 vLLM view at {view_dir}", flush=True)
PY
}

compute_phys_ctx() {
  local view_dir="$1"
  "$PY" - "$view_dir" "$SCRIPTS_DIR" <<'PY'
import json
import struct
import sys
from pathlib import Path
import torch

view_dir = Path(sys.argv[1])
scripts_s = sys.argv[2]
if scripts_s not in sys.path:
    sys.path.insert(0, scripts_s)
from qwen4_physics import compute_physical_context_limit

free_b, total_b = torch.cuda.mem_get_info(0)
idx_p = view_dir / "model.safetensors.index.json"
wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}

# Compute GPU-resident weight bytes (vLLM EngramConfig(cpu_offload=True) keeps ngram_embedding on CPU)
gpu_bytes = 0
for shard in sorted(set(wmap.values())):
    sp = (view_dir / shard).resolve()
    with sp.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen))
    for tname, meta in header.items():
        if tname == "__metadata__" or "ngram_embedding" in tname:
            continue
        a, b = meta["data_offsets"]
        gpu_bytes += (b - a)

kv_avail = max(int(total_b * 0.20), int(free_b * 0.90) - gpu_bytes - 4 * (1024**3))
phys_ctx = compute_physical_context_limit(view_dir, kv_avail, batch_size=8)
print(phys_ctx)
PY
}

start_vllm() {
  local view_dir="$1"
  local log_file="$2"
  local enable_lora="$3"

  stop_vllm
  local phys_ctx
  phys_ctx=$(compute_phys_ctx "$view_dir")

  local lora_args=()
  if [ "$enable_lora" = "1" ]; then
    lora_args=(
      --enable-lora
      --max-lora-rank 32
      --max-loras 4
      --lora-target-modules q_proj k_proj v_proj o_proj
      --lora-modules "${SERVED_LORA}=${LORA_DIR}"
    )
  fi

  log "Starting vLLM on :${PORT} (view=${view_dir}, max_model_len=${phys_ctx}, enable_lora=${enable_lora})..."
  nohup "$VLLM_BIN" serve "$view_dir" \
    --served-model-name "$SERVED_BASE" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype bfloat16 \
    "${lora_args[@]}" \
    --mm-encoder-attn-backend TORCH_SDPA \
    --skip-mm-profiling \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --max-model-len "$phys_ctx" \
    --max-num-seqs 16 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    > "$log_file" 2>&1 < /dev/null &
  echo $! > /content/vllm.pid

  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      log "vLLM READY on :${PORT} (PID $(cat /content/vllm.pid))"
      break
    fi
    if ! kill -0 "$(cat /content/vllm.pid)" 2>/dev/null; then
      echo "ERROR: vLLM exited prematurely; tail of $log_file:" >&2
      tail -n 80 "$log_file" >&2
      return 1
    fi
    sleep 5
  done

  if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: vLLM timed out waiting for /health; tail of $log_file:" >&2
    tail -n 80 "$log_file" >&2
    return 1
  fi

  "$PY" - "$TRACK" "$VLLM_URL" "$log_file" "$enable_lora" "$SERVED_BASE" "$SERVED_LORA" "$SCRIPTS_DIR" <<'PY'
import json
import sys
import urllib.request
from pathlib import Path

track, vllm_url, log_file, enable_lora, base_id, lora_id, scripts_s = sys.argv[1:8]
scripts_p = Path(scripts_s).resolve()
for cand in (scripts_p, scripts_p.parents[2] if len(scripts_p.parents) >= 3 else None):
    if cand and cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

with urllib.request.urlopen(vllm_url.rstrip("/") + "/models", timeout=10) as r:
    models = [m.get("id") for m in (json.loads(r.read().decode("utf-8")).get("data") or [])]
print(f"[vllm-verify] /v1/models = {models}", flush=True)
if base_id not in models:
    raise SystemExit(f"Expected base model {base_id!r} in /v1/models, got {models}")
if enable_lora == "1" and lora_id not in models:
    raise SystemExit(f"Expected LoRA model {lora_id!r} in /v1/models, got {models}")

if track == "nvfp4":
    from fused_scales import serve_log_errors
    errs = serve_log_errors(Path(log_file).read_text(encoding="utf-8", errors="replace"))
    if errs:
        raise SystemExit(f"NVFP4 fused weight_scale_2 mismatch detected in vLLM log: {errs[:3]}")
    print("[vllm-verify] zero NVFP4 weight_scale_2 mismatch warnings in vLLM log", flush=True)
PY
}

postprocess_stress_and_size_guard() {
  local var_out="$1"
  local stress_gz="$2"
  local stress_sum="$3"
  local sealed_gz="$4"

  "$PY" - "$var_out" "$stress_gz" "$stress_sum" "$sealed_gz" <<'PY'
import gzip
import json
import sys
from pathlib import Path

var_out = Path(sys.argv[1])
stress_gz = Path(sys.argv[2])
stress_sum = Path(sys.argv[3])
sealed_gz = Path(sys.argv[4])

# 1. Record turn buckets (1..25, 26..50, 51..100, 101..200+) from live stress episodes
BUCKETS = (
    ("1..25", 1, 25),
    ("26..50", 26, 50),
    ("51..100", 51, 100),
    ("101..200+", 101, 10**9),
)
if stress_gz.is_file():
    with gzip.open(stress_gz, "rt", encoding="utf-8") as fh:
        eps = [json.loads(ln) for ln in fh if ln.strip()]
    bucket_stats = {}
    for label, lo, hi in BUCKETS:
        turns = [t for ep in eps for t in (ep.get("turns") or []) if lo <= int(t.get("turn_idx") or 0) <= hi]
        n = len(turns)
        if n == 0:
            bucket_stats[label] = {"turns": 0}
            continue
        tc = sum(int(t.get("tool_calls") or 0) for t in turns)
        te = sum(int(t.get("tool_errors") or 0) for t in turns)
        loops = sum(1 for t in turns if t.get("loop_detected"))
        bucket_stats[label] = {
            "turns": n,
            "mean_prompt_tokens": round(sum(int(t.get("prompt_tokens") or 0) for t in turns) / n, 1),
            "mean_gen_tokens": round(sum(int(t.get("gen_tokens") or 0) for t in turns) / n, 1),
            "tool_calls": tc,
            "tool_errors": te,
            "tool_validity_rate": round((tc - te) / tc, 4) if tc else 1.0,
            "loops": loops,
        }
    (var_out / "stress_turn_buckets.json").write_text(json.dumps(bucket_stats, indent=2) + "\n", encoding="utf-8")
    if stress_sum.is_file():
        sdata = json.loads(stress_sum.read_text(encoding="utf-8"))
        sdata["turn_buckets"] = bucket_stats
        stress_sum.write_text(json.dumps(sdata, indent=2) + "\n", encoding="utf-8")

# 2. Enforce < 100 MB per .jsonl.gz artifact (strip heavy token-ID arrays if >= 70 MiB; split if still >= 80 MiB)
SOFT_CAP = 70 * 1024 * 1024
HARD_CAP = 85 * 1024 * 1024

for gz in sorted(var_out.glob("*.jsonl.gz")):
    sz = gz.stat().st_size
    if sz >= SOFT_CAP:
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        for r in rows:
            if isinstance(r.get("turns"), list):
                r["num_turns_logged"] = len(r["turns"])
                r["turns"] = [
                    {k: v for k, v in t.items() if k not in ("prompt_ids", "gen_ids", "sampler_logprobs")}
                    for t in r["turns"]
                ]
        with gzip.open(gz, "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        sz = gz.stat().st_size
        print(f"[size-guard] Compacted {gz.name} -> {sz / (1024*1024):.2f} MB", flush=True)

    if sz >= HARD_CAP:
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        n_parts = max(2, int((sz // (60 * 1024 * 1024)) + 1))
        chunk = max(1, (len(rows) + n_parts - 1) // n_parts)
        stem = gz.name[:-len(".jsonl.gz")]
        for idx, start in enumerate(range(0, len(rows), chunk), 1):
            part = gz.with_name(f"{stem}_part{idx:02d}.jsonl.gz")
            with gzip.open(part, "wt", encoding="utf-8") as fh:
                for r in rows[start : start + chunk]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        gz.unlink()
        print(f"[size-guard] Split {gz.name} into {n_parts} parts (<85 MB each)", flush=True)
PY
}

check_dflash2_mal() {
  local var_out="$1"
  local vllm_base="${VLLM_URL%/v1}"
  "$PY" - "$var_out" "$vllm_base" "$DFLASH2_DIR" <<'PY'
import json
import re
import sys
import urllib.request
from pathlib import Path

var_out = Path(sys.argv[1])
vllm_base = sys.argv[2]
explicit_dir = sys.argv[3].strip()

# Locate optional DFlash2 weights directory if present
dflash_dir = None
cands = [Path(explicit_dir)] if explicit_dir else sorted(Path("/content/models").glob("*[Dd]flash2*"))
for c in cands:
    cfg_p = c / "config.json"
    if c.is_dir() and cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if "dflash_config" in cfg:
                dflash_dir = c
                break
        except Exception:
            pass

# Read Prometheus speculative decoding counters from vLLM /metrics if active
spec = {"drafted": 0, "accepted": 0, "drafts": 0, "per_pos": {}}
try:
    txt = urllib.request.urlopen(vllm_base + "/metrics", timeout=10).read().decode("utf-8", errors="replace")
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if "spec_decode_num_draft_tokens_total" in line:
            spec["drafted"] += int(float(line.rsplit(" ", 1)[1]))
        elif "spec_decode_num_accepted_tokens_total" in line:
            spec["accepted"] += int(float(line.rsplit(" ", 1)[1]))
        elif "spec_decode_num_drafts_total" in line:
            spec["drafts"] += int(float(line.rsplit(" ", 1)[1]))
        elif "spec_decode_num_accepted_tokens_per_pos" in line:
            m = re.search(r'(?:position|pos)="(\d+)"[^}]*\}\s+([0-9.eE+-]+)', line)
            if m:
                p = int(m.group(1))
                spec["per_pos"][str(p)] = spec["per_pos"].get(str(p), 0) + int(float(m.group(2)))
except Exception:
    pass

if spec["drafts"] > 0:
    mal = spec["accepted"] / spec["drafts"] + 1.0
    acc = spec["accepted"] / max(1, spec["drafted"])
    out = {
        "status": "measured",
        "k": 16,
        "drafts": spec["drafts"],
        "drafted": spec["drafted"],
        "accepted": spec["accepted"],
        "acceptance": round(acc, 4),
        "mal": round(mal, 4),
        "per_pos": spec["per_pos"],
        "dflash2_dir": str(dflash_dir) if dflash_dir else None,
    }
    print(f"[dflash2] Measured MAL@K=16: mal={out['mal']} acc={out['acceptance']}", flush=True)
elif dflash_dir is not None:
    cfg = json.loads((dflash_dir / "config.json").read_text(encoding="utf-8"))
    k_cfg = int((cfg.get("dflash_config") or {}).get("selector_top_k") or 16)
    out = {
        "status": "skipped_vllm_no_dflash2",
        "reason": "DFlash2 weights present but vLLM server does not expose spec_decode_num_drafts_total",
        "expected_k": 16,
        "weights_selector_top_k": k_cfg,
        "dflash2_dir": str(dflash_dir),
        "mal": None,
    }
    print(f"[dflash2] Weights found ({dflash_dir}, selector_top_k={k_cfg}) but vLLM has no spec metrics; skipped_vllm_no_dflash2", flush=True)
else:
    out = {
        "status": "skipped_optional",
        "reason": "DFlash2 weights not present on Colab (optional Splash/llama.cpp-d1 speculative draft check)",
        "expected_k": 16,
        "mal": None,
    }
    print("[dflash2] Optional DFlash2 weights not found; skipped_optional (K=16)", flush=True)

(var_out / "dflash2_mal.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PY
}

run_endpoint_suite() {
  local label="$1"
  local served_model="$2"
  local tok_dir="$3"
  local proxy_port="$4"
  local var_out="${OUT_DIR}/${label}"

  mkdir -p "$var_out"
  log "=== Running Phase 4 suite: label=${label}, served_model=${served_model}, proxy_port=${proxy_port} ==="

  local rc_refusal=0
  local eval_refusal_py="$ADAPTER_DIR/eval_refusal.py"
  [ -f "$eval_refusal_py" ] || eval_refusal_py="$SCRIPTS_DIR/eval_refusal.py"
  "$PY" -u "$eval_refusal_py" \
    --vllm-url "$VLLM_URL" \
    --served-model "$served_model" \
    --efforts high,low \
    --physical-ctx 0 \
    --concurrency 6 \
    --out-file "${var_out}/refusal.json" || rc_refusal=$?
  log "[${label}] eval_refusal.py exited rc=${rc_refusal}"

  local rc_stress=0
  "$PY" -u "$EVAL_DIR/long_horizon_agentic_stress.py" \
    --server-url "$VLLM_URL" \
    --model "$served_model" \
    --episodes 1 \
    --turns "$STRESS_TURNS" \
    --reasoning-effort high \
    --max-seq-len 0 \
    --model-dir "$tok_dir" \
    --out-file "${var_out}/stress_${STRESS_TURNS}t_episodes.jsonl.gz" \
    --summary-file "${var_out}/stress_${STRESS_TURNS}t_summary.json" || rc_stress=$?
  log "[${label}] long_horizon_agentic_stress.py (${STRESS_TURNS}t) exited rc=${rc_stress}"

  local rc_http=0
  "$PY" -u "$EVAL_DIR/long_horizon_eval.py" \
    --mode http \
    --dataset "$EVAL_REF" \
    --student-url "$VLLM_URL" \
    --student-model "$served_model" \
    --reasoning-effort high \
    --kv-format "$KV_FORMAT" \
    --max-seq-len 0 \
    --out-file "${var_out}/tier1_http_parity.json" || rc_http=$?
  if [ "$rc_http" -ne 0 ] && [ ! -f "${var_out}/tier1_http_parity.json" ]; then
    printf '{"status": "error", "rc": %d, "dataset": "%s"}\n' "$rc_http" "$EVAL_REF" > "${var_out}/tier1_http_parity.json"
  fi
  log "[${label}] long_horizon_eval.py --mode http exited rc=${rc_http}"

  local rc_sealed=0
  local rollout_py="$ADAPTER_DIR/rollout_worker.py"
  [ -f "$rollout_py" ] || rollout_py="$SCRIPTS_DIR/colab_rollout_worker.py"
  "$PY" -u "$rollout_py" \
    --mode eval \
    --tasks-jsonl "$TASKS_JSONL" \
    --model-dir "$tok_dir" \
    --vllm-url "$VLLM_URL" \
    --served-model "$served_model" \
    --proxy-port "$proxy_port" \
    --physical-ctx 0 \
    --attempts "$SEALED_ATTEMPTS" \
    --efforts high,low \
    --max-steps 24 \
    --wall-s 180 \
    --concurrency "$SEALED_CONCURRENCY" \
    --out-file "${var_out}/sealed_eval_episodes.jsonl.gz" \
    --summary-file "${var_out}/sealed_eval_summary.json" || rc_sealed=$?
  log "[${label}] colab_rollout_worker.py (46-task sealed eval) exited rc=${rc_sealed}"

  postprocess_stress_and_size_guard \
    "$var_out" \
    "${var_out}/stress_${STRESS_TURNS}t_episodes.jsonl.gz" \
    "${var_out}/stress_${STRESS_TURNS}t_summary.json" \
    "${var_out}/sealed_eval_episodes.jsonl.gz"

  check_dflash2_mal "$var_out"

  "$PY" - "$var_out" "$rc_refusal" "$rc_stress" "$rc_http" "$rc_sealed" <<'PY'
import json
import sys
from pathlib import Path

var_out = Path(sys.argv[1])
rcs = {
    "refusal_rc": int(sys.argv[2]),
    "stress_rc": int(sys.argv[3]),
    "tier1_http_rc": int(sys.argv[4]),
    "sealed_eval_rc": int(sys.argv[5]),
}
(var_out / "exit_codes.json").write_text(json.dumps(rcs, indent=2) + "\n", encoding="utf-8")
PY
}

ensure_assets

BASE_VIEW="${BASE_DIR}_vllm_view"
BSCODE_VIEW="${BSCODE_DIR}_vllm_view"
prepare_and_verify_vllm_view "$BASE_DIR" "$BASE_VIEW"
prepare_and_verify_vllm_view "$BSCODE_DIR" "$BSCODE_VIEW"

TOK_BASE_DIR="$BASE_VIEW"
[ -f "${TOK_BASE_DIR}/tokenizer.json" ] || TOK_BASE_DIR="/content/models/qwen4_exp"
TOK_BSCODE_DIR="$BSCODE_VIEW"
[ -f "${TOK_BSCODE_DIR}/tokenizer.json" ] || TOK_BSCODE_DIR="/content/models/qwen4_exp"

# (A) Base QAD + runtime bscode LoRA
start_vllm "$BASE_VIEW" "/content/logs/vllm_${TRACK}_base.log" 1
run_endpoint_suite "${TRACK}_base" "$SERVED_BASE" "$TOK_BASE_DIR" "$PROXY_PORT"
run_endpoint_suite "${TRACK}_base_lora" "$SERVED_LORA" "$TOK_BASE_DIR" "$((PROXY_PORT + 1))"
stop_vllm

# (B) Merged bscode-splash (standalone, no LoRA)
start_vllm "$BSCODE_VIEW" "/content/logs/vllm_${TRACK}_bscode.log" 0
run_endpoint_suite "${TRACK}_bscode" "$SERVED_BASE" "$TOK_BSCODE_DIR" "$((PROXY_PORT + 2))"
stop_vllm

# Aggregate summary across all three variants
"$PY" - "$OUT_DIR" "$TRACK" "$STRESS_TURNS" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
track = sys.argv[2]
stress_turns = int(sys.argv[3])
variants = [f"{track}_base", f"{track}_base_lora", f"{track}_bscode"]

def _read_json(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

summary = {"track": track, "variants": {}}
for v in variants:
    vdir = out_dir / v
    ref = _read_json(vdir / "refusal.json") or {}
    stress = _read_json(vdir / f"stress_{stress_turns}t_summary.json") or {}
    tier1 = _read_json(vdir / "tier1_http_parity.json") or {}
    sealed = _read_json(vdir / "sealed_eval_summary.json") or {}
    dflash = _read_json(vdir / "dflash2_mal.json") or {}
    gz_files = [
        {"file": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
        for p in sorted(vdir.glob("*.jsonl.gz"))
    ]
    summary["variants"][v] = {
        "refusal": {
            "rate": ref.get("refusal_rate"),
            "refusals": ref.get("refusals"),
            "total": ref.get("total"),
            "gate_pass_le_5pct": ref.get("gate_pass_le_5pct"),
        },
        "stress": {
            "turns": stress.get("mean_turns"),
            "task_completion": stress.get("task_completion"),
            "tool_validity_rate": stress.get("exact_tool_validity_rate"),
            "loop_rate": stress.get("loop_rate"),
            "turn_buckets": stress.get("turn_buckets"),
        },
        "tier1_http": {
            "overall": tier1.get("overall"),
            "by_turn_bucket": tier1.get("by_turn_bucket"),
            "gates": tier1.get("gates"),
            "status": tier1.get("status"),
        },
        "sealed_eval": sealed.get("by_effort"),
        "dflash2_mal": dflash,
        "episode_files": gz_files,
    }

(out_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

print("\n==================== PHASE 4 SUMMARY (" + track.upper() + ") ====================")
for v, d in summary["variants"].items():
    ref = d["refusal"]
    st = d["stress"]
    t1_ov = (d["tier1_http"] or {}).get("overall") or {}
    se = d["sealed_eval"] or {}
    se_h = (se.get("high") or {}).get("pass_at_1")
    se_l = (se.get("low") or {}).get("pass_at_1")
    df = d["dflash2_mal"] or {}
    szs = ", ".join(f"{f['file']}:{f['size_mb']}MB" for f in d["episode_files"])
    print(
        f"[{v}] refusal={ref.get('rate')} (pass={ref.get('gate_pass_le_5pct')}) | "
        f"stress_{stress_turns}t={st.get('task_completion')} valid={st.get('tool_validity_rate')} loop={st.get('loop_rate')} | "
        f"tier1_top1={t1_ov.get('top1_agreement')} fkl={t1_ov.get('forward_kl')} | "
        f"sealed_high={se_h} sealed_low={se_l} | "
        f"dflash2={df.get('status')}(mal={df.get('mal')}) | "
        f"gz=[{szs}]"
    )
print("===================================================================\n", flush=True)
PY

if [ "$SKIP_UPLOAD" = "0" ]; then
  log "Uploading ${OUT_DIR} -> balllvin/qwen4-bscode-rl-state/qad_results/${TRACK}_phase4_evals..."
  "$HF" upload balllvin/qwen4-bscode-rl-state "$OUT_DIR" "qad_results/${TRACK}_phase4_evals" --repo-type dataset
fi

log "PHASE4_EVALS_COMPLETE (${TRACK})"
exit 0
