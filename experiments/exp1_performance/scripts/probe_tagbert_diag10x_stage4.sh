#!/usr/bin/env bash
# 诊断：TAG-BERT + DS² 全链路 LR×10 的 stage4（最终 gold SFT -> T1）
# 仅从已有 diag10x iter1 noisy student best 出发重跑该阶段，
# 因为在 stage4 首次运行时数据盘配额耗尽，epoch1 保存失败。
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
TAG=diag10x
SYN1="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123_${TAG}"
SFT1="res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_${TAG}"
LOG="${LOG_DIR}/tagbert_diag10x_sft1_retry_$(date +%Y%m%d_%H%M%S).log"
export DS2_STAGE="tagbert_diag10x_sft1"

echo "===== [retry] final teacher LR=5e-5 | $(date) | ${LOG} ====="
"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode train_sft \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 1 \
  --pre "${SYN1}_best.bin" \
  --epochs 20 --batch_size 8 --val_batch_size 64 \
  --learning_rate 5e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag "$TAG" 2>&1 | tee "$LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$LOG" --stem "$SFT1" \
  --family tagbert --stage tagbert_diag10x_sft1 --mode train_sft --overwrite

rm -f "${CKPT_DIR}/${SFT1}_train_state.bin"
echo "===== [retry] finished | $(date) ====="
