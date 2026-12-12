#!/usr/bin/env bash
# Wait for both currently queued experiment batches, then regenerate 2%
# MELM data with a faithful masked-entity recipe and rerun Paraphrase+MELM.
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
LOG_DIR=logs/baselines
mkdir -p "$LOG_DIR"

echo "[wait] main 2% queue $(date)"
while ! grep -q "all 9 experiments finished" "$LOG_DIR/2pct_queue.log" 2>/dev/null; do
  sleep 60
done

echo "[wait] TAG-BERT paperfix queue $(date)"
while ! grep -q "TAG-BERT 2% corrected runs finished" "$LOG_DIR/2pct_tagbert_paperfix.log" 2>/dev/null; do
  sleep 60
done

echo "[data] generate MELM-style 2% data $(date)"
${CONDA_PREFIX}/bin/python scripts/make_melm_paperfix.py \
  > "$LOG_DIR/make_melm_paperfix.log" 2>&1

echo "[train] paraphrase MELM corrected 3 seeds $(date)"
RESUME=1 bash scripts/train_paraphrase_2pct_melm_paperfix.sh \
  > "$LOG_DIR/2pct_paraphrase_melm_paperfix.log" 2>&1

echo "[done] paraphrase MELM corrected queue $(date)"
