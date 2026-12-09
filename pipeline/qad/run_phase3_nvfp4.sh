#!/usr/bin/env bash
set -euo pipefail

# Phase 3-4 NVFP4 QAD Pipeline on q4-qad-1 (A100_hm 80GB):
#   1. Pull shared teacher cache (train_p1, train_p2, bscode_polish, eval_ref) from HF
#   2. Baseline Tier-1 eval on Stage 2A nvfp4_ptq
#   3. 3-step probe on pass3a -> Full Pass 3A -> Tier-1 eval
#   4. Pass 3B (4-layer expert sweeps, deepest-first 36-39..0-3) -> Tier-1 eval
#   5. Pass 3C on-policy deep-turn DAgger rollouts + train polish -> Tier-1 eval
#   6. bscode-splash NVFP4 LoRA-merged QAD -> Export Base + bscode-Adapted NVFP4 -> HF upload
#   7. Verify runtime bscode LoRA & bscode-Adapted in vLLM (46-task sealed eval + refusal gate)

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
PTQ_STATE="${PTQ_STATE:-/content/out/nvfp4_ptq/qad_state.pt}"

# Quality-first training budgets calibrated for <= 380 CU conservative total (env-overridable)
PASS3A_MAX_STEPS=${PASS3A_MAX_STEPS:-28}
PASS3B_STEPS_PER_BLOCK=${PASS3B_STEPS_PER_BLOCK:-3}
PASS3C_MAX_STEPS=${PASS3C_MAX_STEPS:-8}

mkdir -p /content/teacher_cache/merged_train /content/teacher_cache/bscode_polish_v2 /content/teacher_cache/bscode_polish /content/teacher_cache/eval_ref /content/out/nvfp4_evals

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
    --include "qad_teacher_cache/**" --local-dir /content/hf_cache_dl || true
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
EVAL_REF=/content/teacher_cache/eval_ref/eval_ref.jsonl.gz

EVAL_REF_N=$($PY -c "import gzip; print(sum(1 for _ in gzip.open('$EVAL_REF','rt')))" 2>/dev/null || echo 0)
if [ "${EVAL_REF_N:-0}" -le 16 ]; then
  echo "[$(date -u +%FT%TZ)] Refreshing multi-turn eval_ref.jsonl.gz (found ${EVAL_REF_N} rows <= 16)..."
  $PY -u $EVAL_DIR/long_horizon_eval.py \
    --mode cache-teacher --teacher-model "$MODEL" \
    --dataset /content/data/long_horizon_eval_100_200t.jsonl.gz \
    --out-file "$EVAL_REF" --max-seq-len 0
  $HF upload balllvin/qwen4-bscode-rl-state /content/teacher_cache/eval_ref qad_teacher_cache/eval_ref --repo-type dataset || true
fi

if [ "${SKIP_PTQ_EVAL:-0}" != "1" ]; then
  echo "[$(date -u +%FT%TZ)] Tier-1 Baseline Eval: nvfp4_ptq vs BF16 eval_ref..."
  $PY -u $EVAL_DIR/long_horizon_eval.py \
    --mode pytorch --quant-kind nvfp4 \
    --student-model "$MODEL" --student-ptq-dir "$PTQ_STATE" \
    --dataset "$EVAL_REF" --out-file /content/out/nvfp4_evals/eval_ptq.json \
    --max-seq-len 0 || true
else
  echo "[$(date -u +%FT%TZ)] SKIP_PTQ_EVAL=1: skipping nvfp4_ptq baseline eval."
fi

echo "[$(date -u +%FT%TZ)] Starting Pass 3A NVFP4 (all 40 dense + 40x256 expert E4M3 scale STE)..."
$PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
  --mode pass3a --model-dir "$MODEL" --ptq-dir "$PTQ_STATE" \
  --shards-dir "$SHARDS_ALL" --out-dir /content/out/nvfp4_pass3a \
  --lr 2e-5 --scale-lr 2e-4 --lr-min 3e-6 --grad-clip 0.5 --warmup-steps 4 \
  --epochs 1 --max-steps "$PASS3A_MAX_STEPS" \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 8 --save-every 14 --resume --no-export

rm -rf /content/out/nvfp4_probe
rm -f /content/out/nvfp4_pass3a/nvfp4_state.pt /content/out/nvfp4_ptq/qad_state.pt /content/out/nvfp4_ptq/nvfp4_state.pt
cp -f /content/out/nvfp4_pass3a/metrics.jsonl /content/out/nvfp4_evals/metrics_pass3a.jsonl 2>/dev/null || true

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind nvfp4 \
  --student-model "$MODEL" --student-ptq-dir /content/out/nvfp4_pass3a/qad_state.pt \
  --dataset "$EVAL_REF" --out-file /content/out/nvfp4_evals/eval_pass3a.json \
  --max-seq-len 0 || true
$HF upload balllvin/qwen4-bscode-rl-state /content/out/nvfp4_evals qad_results/nvfp4_evals --repo-type dataset || true

echo "[$(date -u +%FT%TZ)] Starting Pass 3B NVFP4 (4-layer expert E2M1 code-flip sweeps)..."
CUR_STATE=/content/out/nvfp4_pass3a/qad_state.pt
PREV_B=""
for BLOCK in 36-39 32-35 28-31 24-27 20-23 16-19 12-15 8-11 4-7 0-3; do
  OUT_B="/content/out/nvfp4_pass3b_${BLOCK}"
  echo "[$(date -u +%FT%TZ)] Pass 3B block=$BLOCK from $CUR_STATE..."
  $PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
    --mode pass3b --layers "$BLOCK" --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
    --shards-dir "$SHARDS_ALL" --out-dir "$OUT_B" \
    --lr 3e-5 --lr-min 6e-6 --warmup-steps 1 --epochs 1 --max-steps "$PASS3B_STEPS_PER_BLOCK" \
    --grad-accum 8 --vocab-chunk 512 --log-codes-every 3 --save-every 3 --no-export
  cp -f "${OUT_B}/metrics.jsonl" "/content/out/nvfp4_evals/metrics_pass3b_${BLOCK}.jsonl" 2>/dev/null || true
  rm -f "${OUT_B}/nvfp4_state.pt"
  if [ -n "$PREV_B" ]; then
    rm -rf "$PREV_B"
  fi
  PREV_B="$OUT_B"
  CUR_STATE="${OUT_B}/qad_state.pt"
done

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind nvfp4 \
  --student-model "$MODEL" --student-ptq-dir "$CUR_STATE" \
  --dataset "$EVAL_REF" --out-file /content/out/nvfp4_evals/eval_pass3b.json \
  --max-seq-len 0 || true
$HF upload balllvin/qwen4-bscode-rl-state /content/out/nvfp4_evals qad_results/nvfp4_evals --repo-type dataset || true

echo "[$(date -u +%FT%TZ)] Starting Pass 3C On-Policy Deep-Turn Rollout + DAgger Polish..."
$PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
  --mode pass3c-rollout --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
  --probes-jsonl /content/data/calib_act_256.jsonl.gz \
  --rollout-shards-dir /content/out/nvfp4_pass3c_rollouts \
  --out-dir /content/out/nvfp4_pass3c_rollout_meta \
  --min-probe-turn 40 --max-rollouts 10 --top-k 128 --vocab-chunk 512 --no-export

mkdir -p /content/teacher_cache/pass3c_mix
ln -sf /content/out/nvfp4_pass3c_rollouts/shard_*.pt /content/teacher_cache/pass3c_mix/
for f in /content/teacher_cache/merged_train/shard_*.pt; do
  [ -e "$f" ] && ln -sf "$f" "/content/teacher_cache/pass3c_mix/shard_replay_$(basename "$f")"
done

$PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
  --mode pass3c-train --model-dir "$MODEL" --ptq-dir "$CUR_STATE" \
  --shards-dir /content/teacher_cache/pass3c_mix --out-dir /content/out/nvfp4_pass3c \
  --lr 1e-5 --scale-lr 1e-4 --lr-min 1e-6 --warmup-steps 1 --epochs 1 --max-steps "$PASS3C_MAX_STEPS" \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 8 --save-every 8 --no-export

FINAL_BASE_STATE=/content/out/nvfp4_pass3c/qad_state.pt
rm -f /content/out/nvfp4_pass3c/nvfp4_state.pt
rm -rf /content/out/nvfp4_pass3a "${PREV_B:-/nonexistent_dir}"
cp -f /content/out/nvfp4_pass3c/metrics.jsonl /content/out/nvfp4_evals/metrics_pass3c.jsonl 2>/dev/null || true

$PY -u $EVAL_DIR/long_horizon_eval.py \
  --mode pytorch --quant-kind nvfp4 \
  --student-model "$MODEL" --student-ptq-dir "$FINAL_BASE_STATE" \
  --dataset "$EVAL_REF" --out-file /content/out/nvfp4_evals/eval_pass3c_base.json \
  --max-seq-len 0 || true

NEED_POLISH=$($PY -c "
import json
try:
    d = json.load(open('/content/out/nvfp4_evals/eval_pass3c_base.json'))
    ov = float(d.get('overall', {}).get('top1_agreement') or 0.0)
    t101 = float(d.get('by_turn_bucket', {}).get('101-200+', {}).get('top1_agreement') or 0.0)
    print('1' if (ov < 0.990 or t101 < 0.990) else '0')
except Exception:
    print('0')
")
if [ "$NEED_POLISH" = "1" ]; then
  echo "[$(date -u +%FT%TZ)] Adaptive quality gate triggered (<0.990); running 8-step NVFP4 Pass 3C polish..."
  $PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
    --mode pass3c-train --model-dir "$MODEL" --ptq-dir "$FINAL_BASE_STATE" \
    --shards-dir /content/teacher_cache/pass3c_mix --out-dir /content/out/nvfp4_pass3c_polish \
    --lr 5e-6 --scale-lr 5e-5 --lr-min 1e-6 --warmup-steps 1 --epochs 1 --max-steps 8 \
    --grad-accum 8 --vocab-chunk 512 --log-codes-every 4 --save-every 8 --no-export
  FINAL_BASE_STATE=/content/out/nvfp4_pass3c_polish/qad_state.pt
  rm -f /content/out/nvfp4_pass3c_polish/nvfp4_state.pt /content/out/nvfp4_pass3c/qad_state.pt
  cp -f /content/out/nvfp4_pass3c_polish/metrics.jsonl /content/out/nvfp4_evals/metrics_pass3c_polish.jsonl 2>/dev/null || true
  $PY -u $EVAL_DIR/long_horizon_eval.py \
    --mode pytorch --quant-kind nvfp4 \
    --student-model "$MODEL" --student-ptq-dir "$FINAL_BASE_STATE" \
    --dataset "$EVAL_REF" --out-file /content/out/nvfp4_evals/eval_pass3c_base.json \
    --max-seq-len 0 || true
fi
rm -rf /content/out/nvfp4_pass3c_rollouts /content/teacher_cache/pass3c_mix
$HF upload balllvin/qwen4-bscode-rl-state /content/out/nvfp4_evals qad_results/nvfp4_evals --repo-type dataset || true

echo "[$(date -u +%FT%TZ)] Exporting Base NVFP4 from $FINAL_BASE_STATE..."
$PY -u $SCRIPTS_DIR/export_nvfp4_qwen4.py \
  --src-dir "$MODEL" \
  --out-dir /content/out/nvfp4_pass3c/exported_nvfp4 \
  --qad-state "$FINAL_BASE_STATE"

echo "[$(date -u +%FT%TZ)] Creating vLLM symlink view for Base NVFP4..."
$PY -c "from pathlib import Path; import export_nvfp4_qwen4 as e; e.create_vllm_fused_view(Path('/content/out/nvfp4_pass3c/exported_nvfp4'), Path('/content/out/nvfp4_pass3c/vllm_view'))"

echo "[$(date -u +%FT%TZ)] Publishing public Base NVFP4 + Base NVFP4-MLX to HF..."
$PY -c "
from pathlib import Path
from huggingface_hub import HfApi
import model_cards
out = Path('/content/out/nvfp4_pass3c/exported_nvfp4')
repo = 'balllvin/Qwen4-35B-OBLITERATED-NVFP4'
(out / 'README.md').write_text(model_cards.render_model_card(repo))
api = HfApi()
api.create_repo(repo, exist_ok=True, private=False)
api.upload_folder(repo_id=repo, folder_path=str(out), repo_type='model')
" || echo "[WARN] HF upload failed (check storage quota); exported_nvfp4 preserved locally"
$PY -u $SCRIPTS_DIR/export_mlx_qwen4.py \
  --src-dir /content/out/nvfp4_pass3c/exported_nvfp4 --mode nvfp4 \
  --out-dir /content/out/nvfp4_pass3c/exported_nvfp4_mlx \
  --upload-repo balllvin/Qwen4-35B-OBLITERATED-NVFP4-MLX \
  --card-variant balllvin/Qwen4-35B-OBLITERATED-NVFP4-MLX || echo "[WARN] HF upload failed (check storage quota); exported_nvfp4 preserved locally"
rm -rf /content/out/nvfp4_pass3c/exported_nvfp4_mlx

$HF upload balllvin/qwen4-bscode-rl-state "$FINAL_BASE_STATE" qad_ptq/nvfp4_pass3c_qad_state.pt --repo-type dataset || true
if [ "${ONLY_BASE:-0}" = "1" ]; then
  echo "[$(date -u +%FT%TZ)] ONLY_BASE=1 set; stopping before bscode-splash NVFP4."
  exit 0
fi

echo "[$(date -u +%FT%TZ)] Starting Phase 4b bscode-splash NVFP4 (LoRA merged + STE-NVFP4 QAD)..."
$PY -u $SCRIPTS_DIR/train_qad_nvfp4.py \
  --mode bscode-splash --model-dir "$MODEL" --ptq-dir "$FINAL_BASE_STATE" \
  --lora-dir "$LORA_DIR" \
  --shards-dir "$SHARDS_BSC" --out-dir /content/out/nvfp4_bscode_splash \
  --lr 1.5e-5 --scale-lr 1e-4 --lr-min 1e-6 --warmup-steps 2 --epochs 1 --max-steps 14 \
  --grad-accum 8 --vocab-chunk 512 --log-codes-every 7 --save-every 14 \
  --export-script $SCRIPTS_DIR/export_nvfp4_qwen4.py

rm -f /content/out/nvfp4_bscode_splash/nvfp4_state.pt
if [ -f /content/out/nvfp4_bscode_splash/exported_nvfp4/config.json ]; then
  rm -f "$FINAL_BASE_STATE"
fi
cp -f /content/out/nvfp4_bscode_splash/metrics.jsonl /content/out/nvfp4_evals/metrics_bscode_splash.jsonl 2>/dev/null || true
AVAIL_KB=$(df -Pk /content | awk 'NR==2 {print $4}')
if [ "${AVAIL_KB:-99999999}" -lt 26214400 ]; then
  rm -f "$PTQ_STATE" /content/out/nvfp4_ptq/nvfp4_state.pt /content/out/nvfp4_bscode_splash/qad_state.pt
fi

echo "[$(date -u +%FT%TZ)] Creating vLLM symlink view for BS-NVFP4..."
$PY -c "from pathlib import Path; import export_nvfp4_qwen4 as e; e.create_vllm_fused_view(Path('/content/out/nvfp4_bscode_splash/exported_nvfp4'), Path('/content/out/nvfp4_bscode_splash/vllm_view'))"

echo "[$(date -u +%FT%TZ)] Publishing public BS-NVFP4 + BS-NVFP4-MLX + eval metrics to HF..."
$HF upload balllvin/qwen4-bscode-rl-state /content/out/nvfp4_evals qad_results/nvfp4_evals --repo-type dataset || echo "[WARN] hf upload evals failed; preserved locally"
$PY -c "
from pathlib import Path
from huggingface_hub import HfApi
import model_cards
out = Path('/content/out/nvfp4_bscode_splash/exported_nvfp4')
repo = 'balllvin/Qwen4-35B-OBLITERATED-BS-NVFP4'
(out / 'README.md').write_text(model_cards.render_model_card(repo))
api = HfApi()
api.create_repo(repo, exist_ok=True, private=False)
api.upload_folder(repo_id=repo, folder_path=str(out), repo_type='model')
"
$PY -u $SCRIPTS_DIR/export_mlx_qwen4.py \
  --src-dir /content/out/nvfp4_bscode_splash/exported_nvfp4 --mode nvfp4 \
  --out-dir /content/out/nvfp4_bscode_splash/exported_nvfp4_mlx \
  --upload-repo balllvin/Qwen4-35B-OBLITERATED-BS-NVFP4-MLX \
  --card-variant balllvin/Qwen4-35B-OBLITERATED-BS-NVFP4-MLX
rm -rf /content/out/nvfp4_bscode_splash/exported_nvfp4_mlx

echo "[$(date -u +%FT%TZ)] PHASE3_NVFP4_COMPLETE"
