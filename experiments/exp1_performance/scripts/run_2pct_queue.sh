#!/usr/bin/env bash
# Strictly sequential 2%-shot queue: 3 backbones x 3 methods.
# Each finished experiment leaves a .done marker; re-running skips it and
# resumes unfinished experiments via RESUME=1 / --resume auto.
set -euo pipefail

cd ${AUTODL_TMP}/DS2-ABSA-main
METRIC_DIR=outputs/metrics
STATUS="${METRIC_DIR}/pipeline_status.jsonl"
mkdir -p "$METRIC_DIR"
touch "$STATUS"

log_status() {
  printf '{"ts":"%s","stage":"2pct_queue","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" >> "$STATUS"
  echo "[queue] $1: $2"
}

run_one() {
  local backbone="$1" method="$2"
  log_status start "${backbone}+${method}"
  RESUME=1 bash scripts/train_2pct_one.sh "$backbone" "$method"
  log_status done "${backbone}+${method}"
}

echo "===== 2%-shot queue start | $(date) ====="
log_status start "9 experiments queued"

run_one tagbert origin
run_one tagbert melm
run_one tagbert ds2
run_one paraphrase origin
run_one paraphrase melm
run_one paraphrase ds2
run_one instructabsa origin
run_one instructabsa melm
run_one instructabsa ds2

echo "===== 2%-shot queue all finished | $(date) ====="
log_status done "all 9 experiments finished"
