#!/usr/bin/env bash
# TAG-BERT + Origin 5%-shot correction, mirroring the 2% paperfix:
#   * LR 5e-5 instead of 5e-6 (Table 7's 5e-6 belongs to the label-refinement
#     loop, not to the gold baseline);
#   * drop gold sentences without any aspect (46/122 at 5% are all-O, which
#     drags a CRF towards predicting O everywhere);
#   * 3 random seeds, reporting the average as the paper does.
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

TAG="paperfix_lr5e5"
LR="5e-5"

echo "===== TAG-BERT 5% Origin corrected runs | $(date) ====="

for SEED in 123 456 789; do
  STAMP=$(date +%Y%m%d_%H%M%S)
  STEM="res_all5_origin_mix_sft_iter0_seed${SEED}_${TAG}"
  DONE="${METRIC_DIR}/done_5pct_tagbert_origin_${TAG}_seed${SEED}.marker"
  LOG="${LOG_DIR}/5pct_tagbert_origin_${TAG}_seed${SEED}_${STAMP}.log"
  if [ -f "$DONE" ]; then
    echo "[skip] seed=${SEED} already done"
    continue
  fi
  echo "[run] seed=${SEED} LR=${LR} -> ${LOG}"
  export DS2_STAGE="tagbert_5pct_origin_${TAG}"
  "$PY" -u train_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all \
    --mode train_sft --engine origin --type mix --iter 0 \
    --pre tagbert_origin_init_seed123.bin \
    --num_shots 5 --epochs 20 --batch_size 8 --val_batch_size 64 \
    --learning_rate "$LR" --max_len 128 \
    --seed "$SEED" --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 --run_tag "$TAG" \
    2>&1 | tee "$LOG"
  "$PY" scripts/export_metrics_from_log.py \
    --log "$LOG" --stem "$STEM" --family tagbert \
    --stage "tagbert_5pct_origin_${TAG}" --mode train_sft --overwrite || true
  STATE="${CKPT_DIR}/${STEM}_train_state.bin"
  [ -f "$STATE" ] && rm -f "$STATE"
  touch "$DONE"
done

"$PY" - <<'PY'
import json
import os

met = "outputs/metrics"
out = "logs/baselines/tagbert_5pct_origin_paperfix_summary.md"
lines = [
    "# TAG-BERT 5%-shot Origin 修正后结果（3 seeds 平均）",
    "",
    "论文 Table 2 (Res14, 5%-shot): Origin 51.64。",
    "原结果：LR 5e-6 + 全部 122 条 gold（含 46 条无 aspect）= 0.295003。",
    "探针：LR 5e-5、单 seed、未过滤样本 = 0.529640。",
    "本次修正：LR 5e-5 + 只保留 76 条含 aspect 的样本 + 3 seeds。",
    "",
    "| seed | best epoch | Val F1 | Test F1 |",
    "|---:|---:|---:|---:|",
]
vals = []
for seed in [123, 456, 789]:
    p = os.path.join(met, f"tagbert_res_all5_origin_mix_sft_iter0_seed{seed}_paperfix_lr5e5.jsonl")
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

touch "${METRIC_DIR}/done_5pct_tagbert_origin_paperfix_all.marker"
echo "===== TAG-BERT 5% Origin corrected runs finished | $(date) ====="
