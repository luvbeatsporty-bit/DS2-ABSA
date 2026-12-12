#!/usr/bin/env bash
# Paraphrase + MELM 2%-shot rerun with MELM-style entity-augmented data.
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd ${AUTODL_TMP}/DS2-ABSA-main
export DS2_PROJECT_DIR="$(pwd)"
export DS2_OUTPUT_DIR="$(pwd)/outputs"
export DS2_DATA_DIR="$(pwd)/data"
export DS2_SYNTHETIC_NORM_DIR="$(pwd)/data_synthetic_norm"
export DS2_SYNTHETIC_RELEASE_DIR="$(pwd)/data_synthetic_refined"
export DS2_T5_MODEL="${AUTODL_TMP}/models/t5-base"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/paraphrase"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"

TAG="paperfix_melm"
RESUME_FLAG=""
[ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume auto"

echo "===== Paraphrase 2% MELM corrected runs | $(date) ====="

for SEED in 123 456 789; do
  STAMP=$(date +%Y%m%d_%H%M%S)
  STEM="res_all2_melmfix_key_iter0_seed${SEED}"
  DONE="${METRIC_DIR}/done_2pct_paraphrase_melm_${TAG}_seed${SEED}.marker"
  LOG="${LOG_DIR}/2pct_paraphrase_melm_${TAG}_seed${SEED}_${STAMP}.log"
  if [ -f "$DONE" ]; then
    echo "[skip] seed=${SEED} already done"
    continue
  fi
  echo "[run] seed=${SEED} -> ${LOG}"
  export DS2_STAGE="paraphrase_2pct_melm_${TAG}"
  "$PY" -u train_paraphrase.py \
    --model_path "$DS2_T5_MODEL" --domain res --dataset all \
    --mode synthetic_data --engine melmfix --type key --iter 0 \
    --num_shots 2 --epochs 20 --batch_size 8 --val_batch_size 64 \
    --learning_rate 1e-4 --max_len 128 --seed "$SEED" --device cuda \
    --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark $RESUME_FLAG 2>&1 | tee "$LOG"

  "$PY" scripts/export_metrics_from_log.py \
    --log "$LOG" --stem "$STEM" --family paraphrase \
    --stage "paraphrase_2pct_melm_${TAG}" --mode synthetic_data --overwrite || true

  STATE="${CKPT_DIR}/${STEM}_train_state.bin"
  [ -f "$STATE" ] && rm -f "$STATE"
  touch "$DONE"
done

"$PY" - <<'PY'
import json
import os

met = "outputs/metrics"
out = "logs/baselines/paraphrase_2pct_melm_paperfix_summary.md"
lines = [
    "# Paraphrase 2%-shot MELM 修正后结果（3 seeds 平均）",
    "",
    "论文 Table 2 (Res14, 2%-shot): Origin 53.40, MELM 57.11。",
    "原实现：用普通 BERT-MLM 遮盖非 aspect 词；修正后：按 MELM 原文遮盖 aspect 实体子词，"
    "加入 BIO 风格情感标签特殊 token，训练 masked-entity BERT 后采样 top-5 生成 5 倍增强数据。",
    "原单 seed 结果：0.508238。",
    "",
    "| seed | best epoch | Val F1 | Test F1 |",
    "|---:|---:|---:|---:|",
]
vals = []
for seed in [123, 456, 789]:
    stem = f"paraphrase_res_all2_melmfix_key_iter0_seed{seed}.jsonl"
    path = os.path.join(met, stem)
    if not os.path.exists(path):
        continue
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        continue
    b = max(rows, key=lambda r: r.get("val", {}).get("f1") or 0)
    vals.append(b["test"]["f1"])
    lines.append(f"| {seed} | {b['epoch']} | {b['val']['f1']:.6f} | {b['test']['f1']:.6f} |")
if vals:
    lines.append(f"| **3-seed avg** | — | — | **{sum(vals)/len(vals):.6f}** |")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print(out)
PY

touch "${METRIC_DIR}/done_2pct_paraphrase_melm_paperfix_all.marker"
echo "===== Paraphrase 2% MELM corrected runs finished | $(date) ====="
