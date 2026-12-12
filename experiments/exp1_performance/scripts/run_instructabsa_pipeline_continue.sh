#!/usr/bin/env bash
# =============================================================================
# Continue the INSTRUCTABSA + DS2-ABSA full pipeline on AutoDL.
#
# Waits for the already-running stage1 (gold SFT -> T0) to finish, exports its
# per-epoch metrics, then runs stage2 (T0 labeling), stage3 (refine + iter1
# noisy student) and stage4 (gold SFT -> final T1) in sequence.
#
# Every stage is invoked through train_instructabsa_ds2_full.sh, so each stage
# keeps writing best checkpoints + train_state + a flushed JSONL epoch journal.
# RESUME=1 is safe for fresh stages: --resume auto now falls back to a fresh
# run when no train_state exists.
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base

cd ${AUTODL_TMP}/DS2-ABSA-main

PY=${CONDA_PREFIX}/bin/python
LOG_DIR=logs/baselines
METRIC_DIR=outputs/metrics
mkdir -p "$METRIC_DIR"

STAGE1_OUT="${LOG_DIR}/inst_pipeline_stage1_retry.out"
T0="res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123_best.bin"
ITER1="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123_best.bin"
PRED="outputs/predictions/instructabsa/res_all5_gpt-3.5-turbo-0125_mix_iter1.csv"

status() {
  local stage="$1" state="$2" detail="$3"
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$stage" "$state" "$detail" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
  echo "[status] stage=${stage} ${state}: ${detail}"
}

export RESUME=1

echo "===== pipeline continuation started | $(date) ====="
status "1" "waiting" "waiting for stage1 completion marker in ${STAGE1_OUT}"

while ! grep -q "Best Val F1:" "$STAGE1_OUT" 2>/dev/null; do
  if ! pgrep -f 'train_instructabsa.py.*mode train_sft.*mix_iter0' >/dev/null 2>&1; then
    status "1" "failed" "stage1 process exited without completion marker"
    echo "Stage1 exited without a completion marker; aborting continuation."
    exit 1
  fi
  sleep 20
done

echo "[stage1] completion marker found | $(date)"
"$PY" scripts/export_metrics_from_log.py \
  --log "$STAGE1_OUT" \
  --stem res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123 \
  --family instructabsa --stage 1 --mode train_sft --overwrite
test -s "outputs/checkpoints/instructabsa/${T0}"
status "1" "done" "teacher T0 checkpoint=${T0}"

echo "[stage2] T0 labeling synthetic data | $(date)"
STAGE=2 CKPT="$T0" bash scripts/train_instructabsa_ds2_full.sh \
  > "${LOG_DIR}/inst_pipeline_stage2_auto.out" 2>&1
test -s "$PRED"
status "2" "done" "predictions=${PRED}"

echo "[stage3] label_refine + iter1 noisy student | $(date)"
STAGE=3 bash scripts/train_instructabsa_ds2_full.sh \
  > "${LOG_DIR}/inst_pipeline_stage3_auto.out" 2>&1
"$PY" scripts/export_metrics_from_log.py \
  --log "${LOG_DIR}/inst_pipeline_stage3_auto.out" \
  --stem res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123 \
  --family instructabsa --stage 3 --mode synthetic_data --overwrite
test -s "outputs/checkpoints/instructabsa/${ITER1}"
status "3" "done" "iter1 student checkpoint=${ITER1}"

echo "[stage4] gold SFT -> final T1 | $(date)"
STAGE=4 PRE="$ITER1" bash scripts/train_instructabsa_ds2_full.sh \
  > "${LOG_DIR}/inst_pipeline_stage4_auto.out" 2>&1
"$PY" scripts/export_metrics_from_log.py \
  --log "${LOG_DIR}/inst_pipeline_stage4_auto.out" \
  --stem res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123 \
  --family instructabsa --stage 4 --mode train_sft --overwrite
status "4" "done" "final teacher T1 checkpoint=res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin"

echo "===== full pipeline finished | $(date) ====="
status "all" "done" "stage1-4 complete; final checkpoint=res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin"
