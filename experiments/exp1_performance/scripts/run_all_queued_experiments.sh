#!/usr/bin/env bash
# =============================================================================
# Queued experiments after INSTRUCTABSA + DS2-ABSA full pipeline.
#
# Order (strictly sequential, one GPU job at a time):
#   1. INSTRUCTABSA + MELM baseline
#   2. Paraphrase + DS2-ABSA full two-stage (synthetic warmup + gold SFT)
#   3. TAG-BERT + Origin baseline
#   4. TAG-BERT + MELM baseline
#   5. TAG-BERT + DS2-ABSA full pipeline (syn0 -> T0 -> refine -> syn1 -> T1)
#
# Waits for the current pipeline's {"stage":"all","status":"done"} marker.
# Re-running this script skips already-done experiments and resumes unfinished
# ones via RESUME=1 / --resume auto. Each experiment writes per-epoch JSONL,
# best checkpoint, train_state, and stage status.
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base

cd ${AUTODL_TMP}/DS2-ABSA-main

METRIC_DIR=outputs/metrics
STATUS="${METRIC_DIR}/pipeline_status.jsonl"
mkdir -p "$METRIC_DIR"
touch "$STATUS"

log_status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" >> "$STATUS"
  echo "[queue] stage=$1 $2: $3"
}

done_marker() {
  grep -q "\"stage\":\"$1\",\"status\":\"done\"" "$STATUS" 2>/dev/null
}

run_experiment() {
  local name="$1" script="$2" extra_env="${3:-}"
  if done_marker "$name"; then
    echo "[queue] ${name} already done, skip"
    return
  fi
  echo "[queue] START ${name} | $(date)"
  log_status "$name" "start" "launched ${script}"
  if [ -n "$extra_env" ]; then
    env $extra_env RESUME=1 bash "$script"
  else
    RESUME=1 bash "$script"
  fi
  log_status "$name" "done" "${script} completed"
  echo "[queue] FINISH ${name} | $(date)"
}

echo "===== queued experiments supervisor | $(date) ====="

echo "[queue] waiting for current INSTRUCTABSA+DS2-ABSA pipeline to finish..."
while ! grep -q '"stage":"all","status":"done"' "$STATUS" 2>/dev/null; do
  sleep 30
done
echo "[queue] current pipeline done | $(date)"

run_experiment "inst_melm" "scripts/train_instructabsa_melm.sh"
run_experiment "para_ds2_all" "scripts/train_paraphrase_ds2_full.sh"
run_experiment "tagbert_origin" "scripts/train_tagbert_baselines.sh" "DATA=origin"
run_experiment "tagbert_melm" "scripts/train_tagbert_baselines.sh" "DATA=melm"
run_experiment "tagbert_ds2_all" "scripts/train_tagbert_ds2_full.sh"

echo "===== all queued experiments finished | $(date) ====="
