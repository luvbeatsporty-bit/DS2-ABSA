#!/usr/bin/env bash
# Resume the remaining 2%-shot experiments after the original queue died while
# saving a checkpoint. Finished groups are skipped by their .marker files.
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
LOG=logs/baselines/2pct_queue.log
STATUS=outputs/metrics/pipeline_status.jsonl

echo "===== 2%-shot queue RESUME | $(date) =====" | tee -a "$LOG"
for METHOD in origin melm ds2; do
  echo "[queue-resume] start: instructabsa+${METHOD} $(date)" | tee -a "$LOG"
  RESUME=1 bash scripts/train_2pct_one.sh instructabsa "$METHOD"
  echo "[queue-resume] done: instructabsa+${METHOD} $(date)" | tee -a "$LOG"
done

echo "===== 2%-shot queue all finished | $(date) =====" | tee -a "$LOG"
printf '{"ts":"%s","stage":"2pct_queue","status":"done","detail":"all 9 experiments finished (resumed)"}\n' \
  "$(date +%Y-%m-%dT%H:%M:%S)" >> "$STATUS"
