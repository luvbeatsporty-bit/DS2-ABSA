#!/usr/bin/env bash
# =============================================================================
# 诊断实验（不覆盖正式结果）：TAG-BERT + DS²-ABSA 全链路，LR ×10
#   stage0 synthetic warmup : 5ep / BS32 / 3e-5   (论文 3e-6)
#   stage1 gold SFT -> T0   : 20ep / BS8 / 5e-5   (论文 5e-6)
#   stage2 T0 标注合成数据   : 同正式流程
#   stage3 refine + iter1   : 5ep / BS32 / 3e-5   (论文 3e-6)
#   stage4 gold SFT -> T1   : 20ep / BS8 / 5e-5   (论文 5e-6)
#
# 所有产物后缀 _diag10x，不占用正式 checkpoint 名。
# 注意：stage2/stage3 会写 outputs/predictions 与 outputs/data_synthetic_refined，
#      跑之前请备份这两处，跑完恢复。
#
# 用法：bash scripts/probe_tagbert_ds2_full_lr10x.sh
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
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/tagbert"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
TAG=diag10x

SYN0="res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123_${TAG}"
SFT0="res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123_${TAG}"
SYN1="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123_${TAG}"
SFT1="res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_${TAG}"

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

run_export() {
  local log="$1" stem="$2" stage="$3" mode="$4"
  "$PY" scripts/export_metrics_from_log.py \
    --log "$log" --stem "$stem" \
    --family tagbert --stage "$stage" --mode "$mode" --overwrite
}

cleanup_state() {
  local st="${CKPT_DIR}/$1_train_state.bin"
  if [ -f "$st" ]; then rm -f "$st" && echo "[cleanup] removed $(basename "$st")"; fi
}

echo "===== TAG-BERT DS2 full pipeline, LR x10 (diagnostic) | $(date) ====="

# ---- stage0 ----
export DS2_STAGE="tagbert_diag10x_syn0"
LOG0="${LOG_DIR}/tagbert_diag10x_syn0_${STAMP}.log"
status "tagbert_diag10x_syn0" "start" "5ep BS32 LR3e-5"
"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode synthetic_data \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 0 \
  --epochs 5 --batch_size 32 --val_batch_size 64 \
  --learning_rate 3e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag "$TAG" 2>&1 | tee "$LOG0"
run_export "$LOG0" "$SYN0" "tagbert_diag10x_syn0" "synthetic_data"
cleanup_state "$SYN0"
status "tagbert_diag10x_syn0" "done" "best=${SYN0}_best.bin"

# ---- stage1 ----
export DS2_STAGE="tagbert_diag10x_sft0"
LOG1="${LOG_DIR}/tagbert_diag10x_sft0_${STAMP}.log"
status "tagbert_diag10x_sft0" "start" "20ep BS8 LR5e-5"
"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode train_sft \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 0 \
  --pre "${SYN0}_best.bin" \
  --epochs 20 --batch_size 8 --val_batch_size 64 \
  --learning_rate 5e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag "$TAG" 2>&1 | tee "$LOG1"
run_export "$LOG1" "$SFT0" "tagbert_diag10x_sft0" "train_sft"
cleanup_state "$SFT0"
status "tagbert_diag10x_sft0" "done" "teacher T0=${SFT0}_best.bin"

# ---- stage2 ----
export DS2_STAGE="tagbert_diag10x_infer"
LOG2="${LOG_DIR}/tagbert_diag10x_infer_${STAMP}.log"
status "tagbert_diag10x_infer" "start" "checkpoint=${SFT0}_best.bin"
"$PY" -u infer_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all \
  --num_shots 5 --engine gpt-3.5-turbo-0125 --type mix \
  --pre_iter 0 --checkpoint "${SFT0}_best.bin" \
  --batch_size 64 --max_len 128 \
  --seed 123 --device cuda --num_workers 8 \
  2>&1 | tee "$LOG2"
status "tagbert_diag10x_infer" "done" "predictions written"

# ---- stage3 ----
export DS2_STAGE="tagbert_diag10x_syn1"
LOG3="${LOG_DIR}/tagbert_diag10x_syn1_${STAMP}.log"
status "tagbert_diag10x_syn1" "start" "refine + 5ep BS32 LR3e-5"
for T in key ins; do
  "$PY" -m postprocess.label_refine \
    --family tagbert --iteration 1 \
    --domain res --dataset all --num_shots 5 \
    --engine gpt-3.5-turbo-0125 --type "$T" --model_dtype mix
done
"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode synthetic_data \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 1 --noise \
  --epochs 5 --batch_size 32 --val_batch_size 64 \
  --learning_rate 3e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag "$TAG" 2>&1 | tee "$LOG3"
run_export "$LOG3" "$SYN1" "tagbert_diag10x_syn1" "synthetic_data"
cleanup_state "$SYN1"
status "tagbert_diag10x_syn1" "done" "best=${SYN1}_best.bin"

# ---- stage4 ----
export DS2_STAGE="tagbert_diag10x_sft1"
LOG4="${LOG_DIR}/tagbert_diag10x_sft1_${STAMP}.log"
status "tagbert_diag10x_sft1" "start" "20ep BS8 LR5e-5"
"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all --mode train_sft \
  --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 1 \
  --pre "${SYN1}_best.bin" \
  --epochs 20 --batch_size 8 --val_batch_size 64 \
  --learning_rate 5e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --run_tag "$TAG" 2>&1 | tee "$LOG4"
run_export "$LOG4" "$SFT1" "tagbert_diag10x_sft1" "train_sft"
cleanup_state "$SFT1"
status "tagbert_diag10x_sft1" "done" "final teacher=${SFT1}_best.bin"

echo "===== diagnostic pipeline finished | $(date) ====="
