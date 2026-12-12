#!/usr/bin/env bash
# Run the TAG-BERT 5%-shot Origin correction after the 2% MELM fix chain ends,
# so the GPU is never shared with the 770M INSTRUCTABSA model.
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
LOG_DIR=logs/baselines

echo "[wait] TAG-BERT 2% MELM melmfix queue $(date)"
for i in $(seq 1 720); do
  [ -f outputs/metrics/done_2pct_tagbert_melmfix_all.marker ] && break
  sleep 60
done

echo "[run] TAG-BERT 5% Origin corrected 3 seeds $(date)"
RESUME=1 bash scripts/train_tagbert_5pct_origin_paperfix.sh \
  > "$LOG_DIR/5pct_tagbert_origin_paperfix.log" 2>&1

echo "[done] TAG-BERT 5% Origin corrected queue $(date)"
