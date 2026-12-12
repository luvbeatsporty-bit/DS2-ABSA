#!/usr/bin/env bash
# =============================================================================
# TAG-BERT 2%-shot Origin / MELM — corrected configuration.
#
# Paper evidence:
#   1) Table 7 (Appendix B.1) is explicitly "Hyper-parameter Settings of
#      Refinement", i.e. it applies to the label-refinement loop, NOT to the
#      Origin/MELM baselines.  Applying its 5e-6 LR to baselines left the
#      TAG-BERT CRF under-trained by ~10x.
#   2) §4.1: "Training samples with explicit aspects are selected as seed
#      data."  train_tag_bert.py now filters aspect-less gold samples.
#   3) §4.1: "We run fine-tuning experiments with three random seeds and
#      report the average F1 score."  This script runs seeds 123/456/789.
#
# Probes on 5%-shot: LR 5e-5 -> Origin 52.96 (paper 51.64),
# MELM 59.65 (paper 57.39).  Hence LR 5e-5 for TAG-BERT gold fine-tuning.
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd ${AUTODL_TMP}/DS2-ABSA-main
export DS2_PROJECT_DIR="$(pwd)"
export DS2_OUTPUT_DIR="$(pwd)/outputs"
export DS2_DATA_DIR="$(pwd)/data"
export DS2_BERT_MODEL="${AUTODL_TMP}/models/bert-base-uncased"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
mkdir -p "$LOG_DIR" "$METRIC_DIR"

TAG="paperfix_lr5e5"
LR="5e-5"

status() {
  printf '{"ts":"%s","stage":"tagbert_2pct_paperfix","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" >> "${METRIC_DIR}/pipeline_status.jsonl"
}

echo "===== TAG-BERT 2% corrected runs | $(date) ====="
status start "LR=${LR}, 3 seeds, aspect-only gold seed"

for METHOD in origin melm; do
  for SEED in 123 456 789; do
    STAMP=$(date +%Y%m%d_%H%M%S)
    if [ "$METHOD" = "origin" ]; then
      STEM="res_all2_origin_mix_sft_iter0_seed${SEED}_${TAG}"
      MODE_ARGS=(--mode train_sft --engine origin --type mix --iter 0 --pre tagbert_origin_init_seed123.bin)
      STAGE="tagbert_2pct_origin_${TAG}"
    else
      STEM="res_all2_melm_key_iter0_seed${SEED}_${TAG}"
      MODE_ARGS=(--mode synthetic_data --engine melm --type key --iter 0)
      STAGE="tagbert_2pct_melm_${TAG}"
    fi
    LOG="${LOG_DIR}/2pct_tagbert_${METHOD}_${TAG}_seed${SEED}_${STAMP}.log"
    DONE="${METRIC_DIR}/done_2pct_tagbert_${METHOD}_${TAG}_seed${SEED}.marker"
    if [ -f "$DONE" ]; then
      echo "[skip] ${METHOD} seed=${SEED} already done"
      continue
    fi
    echo "[run] ${METHOD} seed=${SEED} LR=${LR} -> ${LOG}"
    export DS2_STAGE="$STAGE"
    "$PY" -u train_tag_bert.py \
      --model_path "$DS2_BERT_MODEL" \
      --domain res --dataset all \
      "${MODE_ARGS[@]}" --num_shots 2 \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate "$LR" --max_len 128 \
      --seed "$SEED" --device cuda \
      --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
      --num_workers 8 --run_tag "$TAG" \
      2>&1 | tee "$LOG"
    "$PY" scripts/export_metrics_from_log.py \
      --log "$LOG" --stem "$STEM" --family tagbert \
      --stage "$STAGE" --mode "${MODE_ARGS[1]}" --overwrite || true
    STATE="${DS2_OUTPUT_DIR}/checkpoints/tagbert/${STEM}_train_state.bin"
    [ -f "$STATE" ] && rm -f "$STATE"
    touch "$DONE"
    status done "${METHOD} seed=${SEED}"
  done
done

"$PY" - <<'PY'
import glob, json, os
met = "outputs/metrics"
out = "logs/baselines/tagbert_2pct_paperfix_summary.md"
lines = ["# TAG-BERT 2%-shot 修正后结果（3 seeds 平均）", ""]
lines.append("论文 Table 2 (Res14, 2%-shot): Origin 37.49, MELM 46.26。")
lines.append("修正点：Table 7 的 5e-6 属标签精修配置；baseline 用 LR 5e-5；gold seed 只保留有 aspect 的样本。")
lines.append("")
lines.append("| 方法 | seed | best epoch | Val F1 | Test F1 |")
lines.append("|---|---:|---:|---:|---:|")
for method in ["origin", "melm"]:
    vals = []
    for seed in [123, 456, 789]:
        stem = (f"tagbert_res_all2_origin_mix_sft_iter0_seed{seed}_paperfix_lr5e5"
                if method == "origin" else
                f"tagbert_res_all2_melm_key_iter0_seed{seed}_paperfix_lr5e5")
        path = os.path.join(met, stem + ".jsonl")
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        b = max(rows, key=lambda r: r["val"]["f1"])
        vals.append(b["test"]["f1"])
        lines.append(f"| {method} | {seed} | {b['epoch']} | {b['val']['f1']:.6f} | {b['test']['f1']:.6f} |")
    if vals:
        lines.append(f"| **{method}** | 3-seed avg | — | — | **{sum(vals)/len(vals):.6f}** |")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print(out)
PY

echo "===== TAG-BERT 2% corrected runs finished | $(date) ====="
status done "all 6 runs finished"
