#!/usr/bin/env bash
# INSTRUCTABSA + MELM 2%-shot rerun on MELM augmentation v3 (masked-entity, balanced negatives).
# The original 2% run used a plain BERT-MLM over non-aspect words, which is the
# opposite of the MELM recipe ("linearize and embed labels ... masked entity
# prediction", see paper B.2). This script trains on all2_melmv3_key.json and
# reports a 3-seed average, matching the paper's protocol.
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
export DS2_INSTRUCT_MODEL="${AUTODL_TMP}/models/tk-instruct-large-def-pos"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/instructabsa"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"

TAG="melmv3"
RESUME_FLAG=""
[ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume auto"

DATA_FILE="data_synthetic_norm/res/all2_melmv3_key.json"
if [ ! -s "$DATA_FILE" ]; then
  echo "[data] missing $DATA_FILE, generating with scripts/make_melm_paperfix.py"
  "$PY" scripts/make_melmfix_v3b.py --output "$DATA_FILE" > "$LOG_DIR/make_melmv3_instructabsa.log" 2>&1
fi
"$PY" - <<'PY'
import json
d = json.load(open("data_synthetic_norm/res/all2_melmv3_key.json", encoding="utf-8-sig"))
print(f"[data] all2_melmv3_key.json records={len(d)}")
PY

echo "===== INSTRUCTABSA 2% MELM v3 runs | $(date) ====="

for SEED in 123 456 789; do
  STAMP=$(date +%Y%m%d_%H%M%S)
  STEM="res_all2_melmv3_key_iter0_seed${SEED}"
  DONE="${METRIC_DIR}/done_2pct_instructabsa_${TAG}_seed${SEED}.marker"
  LOG="${LOG_DIR}/2pct_instructabsa_melm_${TAG}_seed${SEED}_${STAMP}.log"
  if [ -f "$DONE" ]; then
    echo "[skip] seed=${SEED} already done"
    continue
  fi
  echo "[run] seed=${SEED} -> ${LOG}"
  export DS2_STAGE="instructabsa_2pct_${TAG}"
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" --domain res --dataset all \
    --mode synthetic_data --engine melmv3 --type key --iter 0 \
    --num_shots 2 --epochs 20 --batch_size 8 --val_batch_size 32 \
    --learning_rate 1e-4 --max_len 108 --seed "$SEED" --device cuda \
    --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark --no_save_state $RESUME_FLAG 2>&1 | tee "$LOG"

  "$PY" scripts/export_metrics_from_log.py \
    --log "$LOG" --stem "$STEM" --family instructabsa \
    --stage "instructabsa_2pct_melm_${TAG}" --mode synthetic_data --overwrite || true

  STATE="${CKPT_DIR}/${STEM}_train_state.bin"
  [ -f "$STATE" ] && rm -f "$STATE"
  touch "$DONE"
done

"$PY" - <<'PY'
import json
import os

met = "outputs/metrics"
out = "logs/baselines/instructabsa_2pct_melmv3_summary.md"
lines = [
    "# INSTRUCTABSA 2%-shot MELM v3 结果（3 seeds 平均）",
    "",
    "论文 Table 2 (Res14, 2%-shot): Origin 63.36, MELM 64.24。",
    "数据：`scripts/make_melmfix_v3b.py` 生成的 `all2_melmv3_key.json`（229 条）。",
    "相较 v2（219 条、负例仅 6.8%、8 条重复 aspect、部分极性错配）：",
    "v3 负例同样复制 5 份（负例占 39.3%，接近官方 5% MELM 的 39.2%），",
    "按 aspect 轮转做多实体替换、候选词排除句内词与反向极性词、替换后校验 span 与重复 aspect。",
    "上一版（melmfix/v2）3 seed 平均：0.6318；Origin 单 seed：0.6411。",
    "",
    "| seed | best epoch | Val F1 | Test F1 |",
    "|---:|---:|---:|---:|",
]
vals = []
for seed in [123, 456, 789]:
    stem = f"instructabsa_res_all2_melmv3_key_iter0_seed{seed}.jsonl"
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

touch "${METRIC_DIR}/done_2pct_instructabsa_melmv3_all.marker"
echo "===== INSTRUCTABSA 2% MELM v3 runs finished | $(date) ====="
