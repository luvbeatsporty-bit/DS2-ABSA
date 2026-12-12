#!/usr/bin/env bash
# Queue the INSTRUCTABSA 2%-shot MELM correction behind everything already
# running: main 2% queue -> TAG-BERT paperfix -> Paraphrase MELM paperfix
# (which also generates the shared masked-entity data).
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
LOG_DIR=logs/baselines
PY=${CONDA_PREFIX}/bin/python
mkdir -p "$LOG_DIR"

echo "[wait] main 2% queue $(date)"
for i in $(seq 1 720); do
  if grep -q "all 9 experiments finished" "$LOG_DIR/2pct_queue.log" 2>/dev/null \
     || grep -q "all 9 experiments finished" "$LOG_DIR/2pct_queue_resume.log" 2>/dev/null; then
    break
  fi
  sleep 60
done

echo "[wait] TAG-BERT paperfix queue $(date)"
for i in $(seq 1 720); do
  grep -q "TAG-BERT 2% corrected runs finished" "$LOG_DIR/2pct_tagbert_paperfix.log" 2>/dev/null && break
  sleep 60
done

echo "[wait] Paraphrase MELM paperfix queue $(date)"
for i in $(seq 1 720); do
  grep -q "\[done\] paraphrase MELM corrected queue" "$LOG_DIR/para_melm_fix_queue.log" 2>/dev/null && break
  sleep 60
done

echo "[check] masked-entity data sanity $(date)"
"$PY" scripts/check_melmfix_data.py > "$LOG_DIR/check_melmfix_data.log" 2>&1 || true
tail -20 "$LOG_DIR/check_melmfix_data.log" || true

echo "[train] INSTRUCTABSA MELM corrected 3 seeds $(date)"
RESUME=1 bash scripts/train_instructabsa_2pct_melm_paperfix.sh \
  > "$LOG_DIR/2pct_instructabsa_melm_paperfix.log" 2>&1

echo "[done] INSTRUCTABSA MELM corrected queue $(date)"
