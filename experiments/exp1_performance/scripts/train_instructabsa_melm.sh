#!/usr/bin/env bash
# =============================================================================
# INSTRUCTABSA + MELM baseline —— AutoDL 服务器 (RTX 4080 SUPER 32GB / 17 CPU)
#
# 论文 Table 2 中 MELM 是 data augmentation baseline（†），与 Origin 使用同一
# ABSA 模型、相同训练配置，唯一差别是训练数据（MELM 704 条 vs Origin 122 条）。
# 因此按公平对比配置：BS8 / LR1e-4 / 20ep，而不是附录 Table 7 中仅供
# DS2-ABSA refinement 使用的 Synthetic 5ep 配置。
#
# 每轮指标由 utils/seq2seq_train.py 实时追加到 outputs/metrics/*.jsonl，
# 每轮保存 train_state，best 按 Val F1 更新；--resume auto 可从断点继续。
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd "$(dirname "$0")/.."

export DS2_PROJECT_DIR="${DS2_PROJECT_DIR:-$(pwd)}"
export DS2_OUTPUT_DIR="${DS2_OUTPUT_DIR:-$(pwd)/outputs}"
export DS2_DATA_DIR="${DS2_DATA_DIR:-$(pwd)/data}"
export DS2_SYNTHETIC_NORM_DIR="${DS2_SYNTHETIC_NORM_DIR:-$(pwd)/data_synthetic_norm}"
export DS2_INSTRUCT_MODEL="${DS2_INSTRUCT_MODEL:-${AUTODL_TMP}/models/tk-instruct-large-def-pos}"
export DS2_STAGE="melm_baseline"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
mkdir -p "$LOG_DIR" "$METRIC_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="${LOG_DIR}/instructabsa_melm_${STAMP}.log"

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

echo "===== INSTRUCTABSA + MELM | $(date) | log=${LOG} ====="
status "inst_melm" "start" "BS8 LR1e-4 20ep, engine=melm type=key, log=${LOG}"

"$PY" -u train_instructabsa.py \
  --model_path "$DS2_INSTRUCT_MODEL" \
  --domain res --dataset all \
  --mode synthetic_data \
  --engine melm --num_shots 5 --type key --iter 0 \
  --epochs 20 \
  --batch_size 8 --grad_accum_steps 1 \
  --val_batch_size 32 \
  --learning_rate 1e-4 --max_len 108 \
  --seed 123 --device cuda \
  --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --persistent_workers --prefetch_factor 4 \
  --non_blocking_transfer \
  --generate_chunk 32 --eval_cache_clear epoch \
  --tf32 --cudnn_benchmark \
  $RESUME_FLAG 2>&1 | tee "$LOG"

# 训练成功后 best checkpoint 已保存；train_state 仅用于中断续跑，成功后清理省磁盘。
STATE="${DS2_OUTPUT_DIR}/checkpoints/instructabsa/res_all5_melm_key_iter0_seed123_train_state.bin"
if [ -f "$STATE" ]; then rm -f "$STATE" && echo "[cleanup] removed $(basename "$STATE")"; fi

"$PY" scripts/export_metrics_from_log.py \
  --log "$LOG" \
  --stem res_all5_melm_key_iter0_seed123 \
  --family instructabsa --stage melm_baseline --mode synthetic_data --overwrite

status "inst_melm" "done" "best=res_all5_melm_key_iter0_seed123_best.bin"
echo "===== INSTRUCTABSA + MELM finished | $(date) ====="
