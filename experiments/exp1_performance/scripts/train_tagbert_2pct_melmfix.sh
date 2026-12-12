#!/usr/bin/env bash
# TAG-BERT + MELM 2%-shot rerun on the masked-entity (melmfix) data, 3 seeds.
# Same LR/seed fixes as train_tagbert_2pct_paperfix.sh (LR 5e-5, aspect-only
# gold seed) but with the corrected 2% MELM data instead of the old BERT-MLM one.
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd ${AUTODL_TMP}/DS2-ABSA-main
export DS2_PROJECT_DIR="$(pwd)"
export DS2_OUTPUT_DIR="$(pwd)/outputs"
export DS2_DATA_DIR="$(pwd)/data"
export DS2_SYNTHETIC_NORM_DIR="$(pwd)/data_synthetic_norm"
export DS2_BERT_MODEL="${AUTODL_TMP}/models/bert-base-uncased"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/tagbert"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"

TAG="melmfix_lr5e5"
LR="5e-5"
DATA="data_synthetic_norm/res/all2_melmfix_key.json"
[ -s "$DATA" ] || { echo "missing $DATA"; exit 1; }

echo "===== TAG-BERT 2% MELM on melmfix data | $(date) ====="

for SEED in 123 456 789; do
  STAMP=$(date +%Y%m%d_%H%M%S)
  STEM="res_all2_melmfix_key_iter0_seed${SEED}_${TAG}"
  DONE="${METRIC_DIR}/done_2pct_tagbert_melm_${TAG}_seed${SEED}.marker"
  LOG="${LOG_DIR}/2pct_tagbert_melm_${TAG}_seed${SEED}_${STAMP}.log"
  if [ -f "$DONE" ]; then
    echo "[skip] seed=${SEED} already done"
    continue
  fi
  echo "[run] seed=${SEED} LR=${LR} -> ${LOG}"
  export DS2_STAGE="tagbert_2pct_melm_${TAG}"
  "$PY" -u train_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all \
    --mode synthetic_data --engine melmfix --type key --iter 0 \
    --num_shots 2 --epochs 20 --batch_size 8 --val_batch_size 64 \
    --learning_rate "$LR" --max_len 128 \
    --seed "$SEED" --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 --run_tag "$TAG" \
    2>&1 | tee "$LOG"
  "$PY" scripts/export_metrics_from_log.py \
    --log "$LOG" --stem "$STEM" --family tagbert \
    --stage "tagbert_2pct_melm_${TAG}" --mode synthetic_data --overwrite || true
  STATE="${CKPT_DIR}/${STEM}_train_state.bin"
  [ -f "$STATE" ] && rm -f "$STATE"
  touch "$DONE"
done

"$PY" - <<'PY'
import json
import os

met = "outputs/metrics"
out = "logs/baselines/tagbert_2pct_melm_melmfix_summary.md"
lines = [
    "# TAG-BERT 2%-shot MELM（masked-entity 数据 + LR 5e-5）3 seeds",
    "",
    "论文 Table 2 (Res14, 2%-shot): MELM 46.26。",
    "对比基线：旧数据 + LR 5e-6 = 0.3398；旧数据 + LR 5e-5 = 0.4442。",
    "",
    "| seed | best epoch | Val F1 | Test F1 |",
    "|---:|---:|---:|---:|",
]
vals = []
for seed in [123, 456, 789]:
    p = os.path.join(met, f"tagbert_res_all2_melmfix_key_iter0_seed{seed}_melmfix_lr5e5.jsonl")
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    b = max(rows, key=lambda r: r["val"]["f1"])
    vals.append(b["test"]["f1"])
    lines.append(f"| {seed} | {b['epoch']} | {b['val']['f1']:.6f} | {b['test']['f1']:.6f} |")
if vals:
    lines.append(f"| **3-seed avg** | — | — | **{sum(vals)/len(vals):.6f}** |")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print(out)
PY

touch "${METRIC_DIR}/done_2pct_tagbert_melmfix_all.marker"
echo "===== TAG-BERT 2% MELM melmfix runs finished | $(date) ====="
