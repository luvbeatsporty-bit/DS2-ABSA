#!/usr/bin/env bash
# =============================================================================
# 诊断实验（不覆盖正式结果）：TAG-BERT + DS²-ABSA 的最终 teacher 阶段
# 只把 gold SFT 的 LR 从论文的 5e-6 换成 5e-5，其余完全不变
# （从正式链路的 iter1 noisy student best 出发，20ep / BS8 / seed123）
#
# 目的：验证 TAG-BERT 在论文 LR=5e-6、20ep、122 条 gold（320 步）下
#       是否只是欠拟合；输出后缀 _diag_lr5e5，不占用正式 checkpoint 名。
#
# 用法：bash scripts/probe_tagbert_ds2_final_lr5e5.sh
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
export DS2_BERT_MODEL="${DS2_BERT_MODEL:-${AUTODL_TMP}/models/bert-base-uncased}"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/tagbert"
mkdir -p "$LOG_DIR" "$CKPT_DIR"

SYN1="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
STEM="res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_diag_lr5e5"
export DS2_STAGE="tagbert_diag_sft1_lr5e5"
LOG="${LOG_DIR}/tagbert_diag_sft1_lr5e5_$(date +%Y%m%d_%H%M%S).log"

echo "===== TAG-BERT DS2 final teacher, LR=5e-5 (diagnostic) | $(date) | ${LOG} ====="

"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode train_sft \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 1 \
  --pre "${SYN1}_best.bin" \
  --epochs 20 --batch_size 8 --val_batch_size 64 \
  --learning_rate 5e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag diag_lr5e5 2>&1 | tee "$LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$LOG" --stem "$STEM" \
  --family tagbert --stage tagbert_diag_sft1_lr5e5 --mode train_sft --overwrite

echo "===== diagnostic finished | $(date) | checkpoint=${STEM}_best.bin ====="
