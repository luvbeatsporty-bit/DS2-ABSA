#!/usr/bin/env bash
# INSTRUCTABSA + Origin 2%-shot, 3 seeds (123/456/789) — paper protocol alignment.
# The 2% Origin baseline had only seed123 (0.6411). The paper reports a 3-seed
# average, so we backfill seed456/789 (seed123 is skipped when its marker exists).
# Hyper-parameters are identical to the original run: BS8 / LR1e-4 / 20ep / max_len108.
# Checkpoints are NOT saved (DS2_SKIP_CKPT=1 + --no_save_state): only per-epoch
# metrics are needed and the disk has only ~3.8G left.
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd ${AUTODL_TMP}/DS2-ABSA-main
export DS2_PROJECT_DIR="$(pwd)"
export DS2_OUTPUT_DIR="$(pwd)/outputs"
export DS2_DATA_DIR="$(pwd)/data"
export DS2_SYNTHETIC_NORM_DIR="$(pwd)/data_synthetic_norm"
export DS2_SYNTHETIC_RELEASE_DIR="$(pwd)/data_synthetic_refined"
export DS2_INSTRUCT_MODEL="${AUTODL_TMP}/models/tk-instruct-large-def-pos"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/instructabsa"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"

RESUME_FLAG=""
[ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume auto"

echo "===== INSTRUCTABSA 2% Origin 3-seed runs | $(date) ====="

for SEED in 123 456 789; do
  STAMP=$(date +%Y%m%d_%H%M%S)
  STEM="res_all2_origin_mix_sft_iter0_seed${SEED}"
  DONE="${METRIC_DIR}/done_2pct_instructabsa_origin_seed${SEED}.marker"
  LOG="${LOG_DIR}/2pct_instructabsa_origin_seed${SEED}_${STAMP}.log"
  if [ -f "$DONE" ]; then
    echo "[skip] seed=${SEED} already done"
    continue
  fi
  echo "[run] seed=${SEED} -> ${LOG}"
  export DS2_SKIP_CKPT=1
  export DS2_STAGE="instructabsa_2pct_origin"
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" --domain res --dataset all \
    --mode train_sft --engine origin --type mix --iter 0 \
    --num_shots 2 --epochs 20 --batch_size 8 --val_batch_size 32 \
    --learning_rate 1e-4 --max_len 108 --seed "$SEED" --device cuda \
    --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark --no_save_state $RESUME_FLAG 2>&1 | tee "$LOG"

  "$PY" scripts/export_metrics_from_log.py \
    --log "$LOG" --stem "$STEM" --family instructabsa \
    --stage "instructabsa_2pct_origin" --mode train_sft --overwrite || true

  STATE="${CKPT_DIR}/${STEM}_train_state.bin"
  [ -f "$STATE" ] && rm -f "$STATE"
  touch "$DONE"
done

"$PY" - <<'PY'
import json
import os

met = "outputs/metrics"
out = "logs/baselines/instructabsa_2pct_origin_3seed_summary.md"
lines = [
    "# INSTRUCTABSA 2%-shot Origin 结果（3 seeds 平均）",
    "",
    "论文 Table 2 (Res14, 2%-shot): Origin 63.36。",
    "数据：`data/res/sample2_all.json`（49 条 gold，含 15 条无 aspect）。",
    "超参：BS8 / LR1e-4 / 20ep / max_len108 / warmup0 / grad-clip1.0（与 MELM 组完全一致）。",
    "",
    "| seed | best epoch | Val F1 | Test F1 |",
    "|---:|---:|---:|---:|",
]
vals = []
for seed in [123, 456, 789]:
    stem = f"instructabsa_res_all2_origin_mix_sft_iter0_seed{seed}.jsonl"
    path = os.path.join(met, stem)
    if not os.path.exists(path):
        continue
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        continue
    b = max(rows, key=lambda r: r.get("val", {}).get("f1") or 0)
    vals.append(b["test"]["f1"])
    lines.append(f"| {seed} | {b['epoch']} | {b['val']['f1']:.6f} | {b['test']['f1']:.6f} |")
if vals:
    lines.append(f"| **3-seed avg** | — | — | **{sum(vals)/len(vals):.6f}** |")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print(out)
PY

touch "${METRIC_DIR}/done_2pct_instructabsa_origin_all.marker"
echo "===== INSTRUCTABSA 2% Origin 3-seed runs finished | $(date) ====="
