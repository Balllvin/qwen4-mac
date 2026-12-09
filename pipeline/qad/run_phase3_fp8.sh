#!/usr/bin/env bash
set -euo pipefail

# Phase 3-4 FP8 QAD Pipeline on q4-qad-2 (A100_hm 80GB):
#   1. Pull shared teacher cache (train_p1, train_p2, bscode_polish, eval_ref) from HF
#   2. Baseline Tier-1 eval on fp8_ptq
#   3. Pass 3A-FP8 -> Pass 3B-FP8 (4-layer sweeps) -> Pass 3C-FP8 -> bscode-splash FP8
#   4. Export Base FP8 + bscode-Adapted FP8 -> HF upload

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPTS_DIR="${SCRIPTS_DIR:-$([ -d /content/q4_qad_bundle/scripts ] && echo /content/q4_qad_bundle/scripts || echo "$SCRIPT_DIR")}"
EVAL_DIR="${EVAL_DIR:-$([ -d /content/q4_qad_bundle/eval ] && echo /content/q4_qad_bundle/eval || echo "$SCRIPT_DIR")}"
RELEASE_DIR="${RELEASE_DIR:-${PIPELINE_DIR}/release}"

export PYTHONPATH="${SCRIPTS_DIR}:${EVAL_DIR}:${RELEASE_DIR}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

PY="${PY:-$([ -x /content/train-venv/bin/python ] && echo /content/train-venv/bin/python || command -v python3)}"
HF="${HF:-$([ -x /content/train-venv/bin/hf ] && echo /content/train-venv/bin/hf || command -v hf || echo hf)}"
MODEL="${MODEL:-/content/models/qwen4_exp}"
PTQ_STATE="${PTQ_STATE:-/content/out/fp8_ptq/qad_state.pt}"

# Quality-first training budgets calibrated for <= 380 CU conservative total (env-overridable)
PASS3A_MAX_STEPS=${PASS3A_MAX_STEPS:-16}
PASS3B_STEPS_PER_BLOCK=${PASS3B_STEPS_PER_BLOCK:-3}
PASS3C_MAX_STEPS=${PASS3C_MAX_STEPS:-8}

mkdir -p /content/teacher_cache/merged_train /content/teacher_cache/bscode_polish_v2 /content/teacher_cache/bscode_polish /content/teacher_cache/eval_ref /content/out/fp8_evals

HAS_LOCAL_TRAIN=0
if compgen -G "/content/teacher_cache/train_p1/shard_*.pt" >/dev/null && compgen -G "/content/teacher_cache/train_p2/shard_*.pt" >/dev/null; then
  HAS_LOCAL_TRAIN=1
fi
HAS_LOCAL_BSC=0
if compgen -G "/content/teacher_cache/bscode_polish_v2/shard_*.pt" >/dev/null || compgen -G "/content/teacher_cache/bscode_polish/shard_*.pt" >/dev/null; then
  HAS_LOCAL_BSC=1
fi

if [ "$HAS_LOCAL_TRAIN" = "1" ] && [ "$HAS_LOCAL_BSC" = "1" ] && [ -f /content/teacher_cache/eval_ref/eval_ref.jsonl.gz ]; then
  echo "[$(date -u +%FT%TZ)] All teacher caches already present locally; skipping bulk HF download."
else
  echo "[$(date -u +%FT%TZ)] Syncing missing teacher caches from balllvin/qwen4-bscode-rl-state..."
  $HF download balllvin/qwen4-bscode-rl-state --repo-type dataset \
    --include "qad_teacher_cache/train_p1/**" --include "qad_teacher_cache/eval_ref/**" \
    --local-dir /content/hf_cache_dl || true
  if ! compgen -G "/content/teacher_cache/train_p2/shard_*.pt" >/dev/null; then
    $HF download balllvin/qwen4-bscode-rl-state --repo-type dataset --include "qad_teacher_cache/train_p2/**" --local-dir /content/hf_cache_dl || true
  fi
  if [ "$HAS_LOCAL_BSC" != "1" ]; then
    $HF download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "qad_teacher_cache/bscode_polish_v2/**" --include "qad_teacher_cache/bscode_polish/**" \
      --local-dir /content/hf_cache_dl || true
  fi
fi

rm -rf /content/teacher_cache/merged_train/*
for f in /content/hf_cache_dl/qad_teacher_cache/train_p1/shard_*.pt /content/hf_cache_dl/qad_teacher_cache/train_p2/shard_*.pt /content/teacher_cache/train_p1/shard_*.pt /content/teacher_cache/train_p2/shard_*.pt; do
  if [ -f "$f" ]; then
    ln -sf "$f" "/content/teacher_cache/merged_train/$(basename "$f")"
  fi
done
if ! compgen -G "/content/teacher_cache/bscode_polish_v2/shard_*.pt" >/dev/null; then
  cp -f /content/hf_cache_dl/qad_teacher_cache/bscode_polish_v2/shard_*.pt /content/teacher_cache/bscode_polish_v2/ 2>/dev/null || true
fi
if ! compgen -G "/content/teacher_cache/bscode_polish/shard_*.pt" >/dev/null; then
  cp -f /content/hf_cache_dl/qad_teacher_cache/bscode_polish/shard_*.pt /content/teacher_cache/bscode_polish/ 2>/dev/null || true
fi
EVAL_REF=/content/teacher_cache/eval_ref/eval_ref.jsonl.gz
[ -f "$EVAL_REF" ] || cp -f /content/hf_cache_dl/qad_teacher_cache/eval_ref/eval_ref.jsonl.gz "$EVAL_REF" 2>/dev/null || true

SHARDS_ALL=/content/teacher_cache/merged_train
if compgen -G "/content/teacher_cache/bscode_polish_v2/shard_*.pt" >/dev/null; then
  SHARDS_BSC=/content/teacher_cache/bscode_polish_v2
else
  SHARDS_BSC=/content/teacher_cache/bscode_polish
fi
LORA_DIR="${LORA_DIR:-}"
if [ -z "$LORA_DIR" ]; then
  if [ -f /content/models/bscode_adapter_v2/adapter_config.json ] || [ -n "$(ls -A /content/models/bscode_adapter_v2 2>/dev/null)" ]; then
    LORA_DIR=/content/models/bscode_adapter_v2
  else
    LORA_DIR=/content/models/bscode_adapter
  fi
fi

EVAL_REF_N=$($PY -c "import gzip; print(sum(1 for _ in gzip.open('$EVAL_REF','rt')))" 2>/dev/null || echo 0)
if [ "${EVAL_REF_N:-0}" -le 16 ]; then
  echo "[$(date -u +%FT%TZ)] Waiting up to 15m for multi-turn eval_ref.jsonl.gz (>16 rows) on HF..."
  for _i in $(seq 1 30); do
    $HF download balllvin/qwen4-bscode-rl-state --repo-type dataset \
      --include "qad_teacher_cache/eval_ref/eval_ref.jsonl.gz" --local-dir /content/hf_cache_dl >/dev/null 2>&1 || true
    cp -f /content/hf_cache_dl/qad_teacher_cache/eval_ref/eval_ref.jsonl.gz "$EVAL_REF" 2>/dev/null || true
    EVAL_REF_N=$($PY -c "import gzip; print(sum(1 for _ in gzip.open('$EVAL_REF','rt')))" 2>/dev/null || echo 0)
    if [ "${EVAL_REF_N:-0}" -gt 16 ]; then
      echo "[$(date -u +%FT%TZ)] Synced multi-turn eval_ref.jsonl.gz (${EVAL_REF_N} rows) from HF."
      break
    fi
    sleep 30
  done
  if [ "${EVAL_REF_N:-0}" -le 16 ]; then
    echo "[$(date -u +%FT%TZ)] Fallback: caching multi-turn eval_ref.jsonl.gz locally..."
    $PY -u $EVAL_DIR/long_horizon_eval.py \
      --mode cache-teacher --teacher-model "$MODEL" \
      --dataset /content/data/long_horizon_eval_100_200t.jsonl.gz \
      --out-file "$EVAL_REF" --max-seq-len 0
  fi
fi

if [ -s /content/out/fp8_evals/eval_ptq.json ]; then
  echo "[$(date -u +%FT%TZ)] Reusing existing Tier-1 Baseline Eval: /content/out/fp8_evals/eval_ptq.json"
else
  echo "[$(date -u +%FT%TZ)] Tier-1 Baseline Eval: fp8_ptq vs BF16 eval_ref..."
  $PY -u $EVAL_DIR/long_horizon_eval.py \
    --mode pytorch --quant-kind fp8 \
    --student-model "$MODEL" --student-ptq-dir "$PTQ_STATE" \
    --dataset "$EVAL_REF" --out-file /content/out/fp8_evals/eval_ptq.json \
    --max-seq-len 0 || true
fi

echo "[$(date -u +%FT%TZ)] Starting Pass 3A FP8 (40 dense + 40x256 expert FP8 scale STE)..."
$PY -u $SCRIPTS_DIR/train_qad_fp8.py \
  --mode pass3a --model-dir "$MODEL" --ptq-dir "$PTQ_STATE" \
  --shards-dir "$SHARDS_ALL" --out-dir /content/out/fp8_pass3a \
  --lr 5e-6 --scale-lr 2e-5 --lr-min 5e-7 --warmup-steps 4 --grad-clip 0.5 \
  --epochs 1 --max-steps "$PASS3A_MAX_STEPS" \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 4 --save-every 0 --no-export

rm -rf /content/out/fp8_probe
cp -f /content/out/fp8_pass3a/metrics.jsonl /content/out/fp8_evals/metrics_pass3a.jsonl 2>/dev/null || true

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind fp8 \
  --student-model "$MODEL" --student-ptq-dir /content/out/fp8_pass3a/qad_state.pt \
  --dataset "$EVAL_REF" --out-file /content/out/fp8_evals/eval_pass3a.json \
  --max-seq-len 0 || true
$HF upload balllvin/qwen4-bscode-rl-state /content/out/fp8_evals qad_results/fp8_evals --repo-type dataset || true

PASS3A_KEPT=$($PY -c "
import json
try:
    p = json.load(open('/content/out/fp8_evals/eval_ptq.json'))
    a = json.load(open('/content/out/fp8_evals/eval_pass3a.json'))
    pov = float(p.get('overall', {}).get('top1_agreement') or 0.0)
    pt101 = float(p.get('by_turn_bucket', {}).get('101-200+', {}).get('top1_agreement') or 0.0)
    aov = float(a.get('overall', {}).get('top1_agreement') or 0.0)
    at101 = float(a.get('by_turn_bucket', {}).get('101-200+', {}).get('top1_agreement') or 0.0)
    print('1' if (aov >= pov and at101 >= pt101) else '0')
except Exception:
    print('1')
")
if [ "$PASS3A_KEPT" != "1" ] && [ -s "$PTQ_STATE" ]; then
  echo "[GATE] Pass 3A regressed vs PTQ; rolling back to PTQ before Pass 3B."
  mv -f "$PTQ_STATE" /content/out/fp8_pass3a/qad_state.pt
  ln -sf qad_state.pt /content/out/fp8_pass3a/fp8_state.pt
  cp -f /content/out/fp8_evals/eval_ptq.json /content/out/fp8_evals/eval_pass3a.json
fi
rm -f "$PTQ_STATE" /content/out/fp8_ptq/fp8_state.pt

PASS3B_STEPS_PER_BLOCK=$($PY -c "
import json
steps = int('$PASS3B_STEPS_PER_BLOCK')
try:
    d = json.load(open('/content/out/fp8_evals/eval_pass3a.json'))
    ov = float(d.get('overall', {}).get('top1_agreement') or 0.0)
    t101 = float(d.get('by_turn_bucket', {}).get('101-200+', {}).get('top1_agreement') or 0.0)
    if ov >= 0.996 and t101 >= 0.994:
        steps = min(steps, 2)
except Exception:
    pass
print(steps)
")
echo "[$(date -u +%FT%TZ)] Effective FP8 Pass 3B steps per block: $PASS3B_STEPS_PER_BLOCK"

echo "[$(date -u +%FT%TZ)] Starting Pass 3B FP8 (4-layer expert FP8 STE sweeps)..."
CUR_STATE=/content/out/fp8_pass3a/qad_state.pt
PREV_B=""
for BLOCK in 36-39 32-35 28-31 24-27 20-23 16-19 12-15 8-11 4-7 0-3; do
  OUT_B="/content/out/fp8_pass3b_${BLOCK}"
  echo "[$(date -u +%FT%TZ)] Pass 3B FP8 block=$BLOCK from $CUR_STATE..."
  $PY -u $SCRIPTS_DIR/train_qad_fp8.py \
    --mode pass3b --layers "$BLOCK" --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
    --shards-dir "$SHARDS_ALL" --out-dir "$OUT_B" \
    --lr 5e-6 --lr-min 1e-6 --warmup-steps 1 --grad-clip 0.5 --epochs 1 --max-steps "$PASS3B_STEPS_PER_BLOCK" \
    --grad-accum 8 --vocab-chunk 512 --log-codes-every 3 --save-every 0 --no-export
  cp -f "${OUT_B}/metrics.jsonl" "/content/out/fp8_evals/metrics_pass3b_${BLOCK}.jsonl" 2>/dev/null || true
  rm -f "${OUT_B}/fp8_state.pt"
  if [ -n "$PREV_B" ]; then
    rm -rf "$PREV_B"
  else
    rm -rf /content/out/fp8_pass3a
  fi
  PREV_B="$OUT_B"
  CUR_STATE="${OUT_B}/qad_state.pt"
done

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind fp8 \
  --student-model "$MODEL" --student-ptq-dir "$CUR_STATE" \
  --dataset "$EVAL_REF" --out-file /content/out/fp8_evals/eval_pass3b.json \
  --max-seq-len 0 || true
$HF upload balllvin/qwen4-bscode-rl-state /content/out/fp8_evals qad_results/fp8_evals --repo-type dataset || true

echo "[$(date -u +%FT%TZ)] Starting Pass 3C FP8 On-Policy Rollout + DAgger Polish..."
$PY -u $SCRIPTS_DIR/train_qad_fp8.py \
  --mode pass3c-rollout --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
  --probes-jsonl /content/data/calib_act_256.jsonl.gz \
  --rollout-shards-dir /content/out/fp8_pass3c_rollouts \
  --out-dir /content/out/fp8_pass3c_rollout_meta \
  --min-probe-turn 40 --max-rollouts 10 --top-k 128 --vocab-chunk 512 --no-export

mkdir -p /content/teacher_cache/pass3c_mix_fp8
ln -sf /content/out/fp8_pass3c_rollouts/shard_*.pt /content/teacher_cache/pass3c_mix_fp8/
for f in /content/teacher_cache/merged_train/shard_*.pt; do
  [ -e "$f" ] && ln -sf "$f" "/content/teacher_cache/pass3c_mix_fp8/shard_replay_$(basename "$f")"
done

$PY -u $SCRIPTS_DIR/train_qad_fp8.py \
  --mode pass3c-train --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
  --shards-dir /content/teacher_cache/pass3c_mix_fp8 --out-dir /content/out/fp8_pass3c \
  --lr 3e-6 --scale-lr 1.5e-5 --lr-min 5e-7 --warmup-steps 1 --grad-clip 0.5 --epochs 1 --max-steps "$PASS3C_MAX_STEPS" \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 4 --save-every 0 --no-export

FINAL_FP8_BASE=/content/out/fp8_pass3c/qad_state.pt
rm -f /content/out/fp8_pass3c/fp8_state.pt
rm -rf /content/out/fp8_pass3a "${PREV_B:-/nonexistent_dir}"
cp -f /content/out/fp8_pass3c/metrics.jsonl /content/out/fp8_evals/metrics_pass3c.jsonl 2>/dev/null || true

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind fp8 \
  --student-model "$MODEL" --student-ptq-dir "$FINAL_FP8_BASE" \
  --dataset "$EVAL_REF" --out-file /content/out/fp8_evals/eval_pass3c_base.json \
  --max-seq-len 0 || true

NEED_POLISH=$($PY -c "
import json
try:
    d = json.load(open('/content/out/fp8_evals/eval_pass3c_base.json'))
    ov = float(d.get('overall', {}).get('top1_agreement') or 0.0)
    t101 = float(d.get('by_turn_bucket', {}).get('101-200+', {}).get('top1_agreement') or 0.0)
    print('1' if (ov < 0.994 or t101 < 0.994) else '0')
except Exception:
    print('0')
")
if [ "$NEED_POLISH" = "1" ]; then
  echo "[$(date -u +%FT%TZ)] Adaptive quality gate triggered (<0.994); running 8-step FP8 Pass 3C polish..."
  $PY -u $SCRIPTS_DIR/train_qad_fp8.py \
    --mode pass3c-train --model-dir "$MODEL" --ptq-dir "$FINAL_FP8_BASE" \
    --shards-dir /content/teacher_cache/pass3c_mix_fp8 --out-dir /content/out/fp8_pass3c_polish \
    --lr 2e-6 --scale-lr 1e-5 --lr-min 5e-7 --warmup-steps 1 --grad-clip 0.5 --epochs 1 --max-steps 8 \
    --grad-accum 8 --vocab-chunk 512 --log-codes-every 4 --save-every 0 --no-export
  FINAL_FP8_BASE=/content/out/fp8_pass3c_polish/qad_state.pt
  rm -f /content/out/fp8_pass3c_polish/fp8_state.pt /content/out/fp8_pass3c/qad_state.pt
  cp -f /content/out/fp8_pass3c_polish/metrics.jsonl /content/out/fp8_evals/metrics_pass3c_polish.jsonl 2>/dev/null || true
  $PY -u $EVAL_DIR/long_horizon_eval.py \
    --mode pytorch --quant-kind fp8 \
    --student-model "$MODEL" --student-ptq-dir "$FINAL_FP8_BASE" \
    --dataset "$EVAL_REF" --out-file /content/out/fp8_evals/eval_pass3c_base.json \
    --max-seq-len 0 || true
fi
rm -rf /content/out/fp8_pass3c_rollouts /content/teacher_cache/pass3c_mix_fp8
$HF upload balllvin/qwen4-bscode-rl-state /content/out/fp8_evals qad_results/fp8_evals --repo-type dataset || true

echo "[$(date -u +%FT%TZ)] Exporting Base FP8 from $FINAL_FP8_BASE..."
$PY -u $SCRIPTS_DIR/export_fp8_qwen4.py \
  --src-dir "$MODEL" \
  --out-dir /content/out/fp8_pass3c/exported_fp8 \
  --qad-state "$FINAL_FP8_BASE" \
  --scale-granularity per-channel

echo "[$(date -u +%FT%TZ)] Creating vLLM symlink view for Base FP8..."
$PY -c "from pathlib import Path; import export_fp8_qwen4 as e; e.create_vllm_fp8_view(Path('/content/out/fp8_pass3c/exported_fp8'), Path('/content/out/fp8_pass3c/vllm_view'), scale_granularity='per-channel', vllm_quant_format='auto')"

echo "[$(date -u +%FT%TZ)] Publishing public Base FP8 + Base FP8-MLX to HF..."
BSCODE_EXPORT_ARGS="--export-script $SCRIPTS_DIR/export_fp8_qwen4.py"
if $PY -c "
from pathlib import Path
from huggingface_hub import HfApi
import model_cards
out = Path('/content/out/fp8_pass3c/exported_fp8')
repo = 'balllvin/Qwen4-35B-OBLITERATED-FP8'
(out / 'README.md').write_text(model_cards.render_model_card(repo))
api = HfApi()
api.create_repo(repo, exist_ok=True, private=False)
api.upload_folder(repo_id=repo, folder_path=str(out), repo_type='model')
" && $PY -u $SCRIPTS_DIR/export_mlx_qwen4.py \
  --src-dir /content/out/fp8_pass3c/exported_fp8 --mode fp8 \
  --out-dir /content/out/fp8_pass3c/exported_fp8_mlx \
  --upload-repo balllvin/Qwen4-35B-OBLITERATED-FP8-MLX \
  --stream-upload \
  --card-variant balllvin/Qwen4-35B-OBLITERATED-FP8-MLX; then
  echo "[$(date -u +%FT%TZ)] Base FP8 + FP8-MLX uploaded publicly; freeing local exported_fp8 disk before BS-FP8."
  rm -rf /content/out/fp8_pass3c/exported_fp8 /content/out/fp8_pass3c/exported_fp8_mlx /content/out/fp8_pass3c/vllm_view
else
  AVAIL_KB=$(df -Pk /content | awk 'NR==2 {print $4}')
  if [ "${AVAIL_KB:-0}" -lt 62914560 ]; then
    echo "[WARN] public upload fp8_base failed and disk < 60GB; freeing exported_fp8 (keeping fp8_pass3c/qad_state.pt)."
    rm -rf /content/out/fp8_pass3c/exported_fp8 /content/out/fp8_pass3c/exported_fp8_mlx /content/out/fp8_pass3c/vllm_view
    BSCODE_EXPORT_ARGS="--no-export"
  else
    echo "[WARN] public upload fp8_base failed, >=60GB free; keeping local exported_fp8 and exporting BS-FP8."
  fi
fi

$HF upload balllvin/qwen4-bscode-rl-state "$FINAL_FP8_BASE" qad_ptq/fp8_pass3c_qad_state.pt --repo-type dataset || true
if [ "${ONLY_BASE:-0}" = "1" ]; then
  echo "[$(date -u +%FT%TZ)] ONLY_BASE=1 set; stopping before bscode-splash FP8."
  exit 0
fi

echo "[$(date -u +%FT%TZ)] Starting Phase 4b bscode-splash FP8 (LoRA merged + STE-FP8 QAD)..."
$PY -u $SCRIPTS_DIR/train_qad_fp8.py \
  --mode bscode-splash --model-dir "$MODEL" --ptq-dir "$FINAL_FP8_BASE" \
  --lora-dir "$LORA_DIR" \
  --shards-dir "$SHARDS_BSC" --out-dir /content/out/fp8_bscode_splash \
  --lr 1e-5 --scale-lr 8e-5 --lr-min 1e-6 --warmup-steps 2 --epochs 1 --max-steps 12 \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 6 --save-every 12 \
  $BSCODE_EXPORT_ARGS

rm -f /content/out/fp8_bscode_splash/fp8_state.pt
cp -f /content/out/fp8_bscode_splash/metrics.jsonl /content/out/fp8_evals/metrics_bscode_splash.jsonl 2>/dev/null || true

if [ "$BSCODE_EXPORT_ARGS" = "--no-export" ]; then
  AVAIL_KB=$(df -Pk /content | awk 'NR==2 {print $4}')
  if [ "${AVAIL_KB:-0}" -ge 60817408 ]; then
    echo "[$(date -u +%FT%TZ)] Exporting bscode-splash FP8 (>=58GB free)..."
    $PY -u $SCRIPTS_DIR/export_fp8_qwen4.py \
      --src-dir "$MODEL" --qad-state /content/out/fp8_bscode_splash/qad_state.pt \
      --out-dir /content/out/fp8_bscode_splash/exported_fp8 || true
  fi
fi

if [ -d /content/out/fp8_bscode_splash/exported_fp8 ]; then
  echo "[$(date -u +%FT%TZ)] Creating vLLM symlink view for BS-FP8..."
  $PY -c "from pathlib import Path; import export_fp8_qwen4 as e; e.create_vllm_fp8_view(Path('/content/out/fp8_bscode_splash/exported_fp8'), Path('/content/out/fp8_bscode_splash/vllm_view'), scale_granularity='per-channel', vllm_quant_format='auto')"
  $PY -c "
from pathlib import Path
from huggingface_hub import HfApi
import model_cards
out = Path('/content/out/fp8_bscode_splash/exported_fp8')
repo = 'balllvin/Qwen4-35B-OBLITERATED-BS-FP8'
(out / 'README.md').write_text(model_cards.render_model_card(repo))
api = HfApi()
api.create_repo(repo, exist_ok=True, private=False)
api.upload_folder(repo_id=repo, folder_path=str(out), repo_type='model')
" || echo "[WARN] public upload fp8_bscode failed; checkpoint preserved locally"
  $PY -u $SCRIPTS_DIR/export_mlx_qwen4.py \
    --src-dir /content/out/fp8_bscode_splash/exported_fp8 --mode fp8 \
    --out-dir /content/out/fp8_bscode_splash/exported_fp8_mlx \
    --upload-repo balllvin/Qwen4-35B-OBLITERATED-BS-FP8-MLX \
    --stream-upload \
    --card-variant balllvin/Qwen4-35B-OBLITERATED-BS-FP8-MLX || echo "[WARN] public upload fp8_bscode_mlx failed"
  rm -rf /content/out/fp8_bscode_splash/exported_fp8_mlx
fi

$HF upload balllvin/qwen4-bscode-rl-state /content/out/fp8_evals qad_results/fp8_evals --repo-type dataset || echo "[WARN] hf upload fp8_evals failed; preserved locally"

echo "[$(date -u +%FT%TZ)] PHASE3_FP8_COMPLETE"
