#!/usr/bin/env bash
# Run TAG-BERT + MELM on the corrected 2% MELM data after the INSTRUCTABSA MELM
# correction finishes, so we never share the GPU with the 770M model.
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
LOG_DIR=logs/baselines

echo "[wait] INSTRUCTABSA MELM correction $(date)"
for i in $(seq 1 720); do
  [ -f outputs/metrics/done_2pct_instructabsa_melm_paperfix_all.marker ] && break
  sleep 60
done

echo "[run] TAG-BERT MELM melmfix 3 seeds $(date)"
RESUME=1 bash scripts/train_tagbert_2pct_melmfix.sh \
  > "$LOG_DIR/2pct_tagbert_melm_melmfix.log" 2>&1

echo "[done] TAG-BERT MELM melmfix queue $(date)"
