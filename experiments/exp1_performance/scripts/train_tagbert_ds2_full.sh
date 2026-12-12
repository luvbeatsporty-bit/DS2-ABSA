#!/usr/bin/env bash
# =============================================================================
# TAG-BERT + DS²-ABSA —— 论文完整 self-training 链路（AutoDL 32GB）
#
# stage0 合成数据预热(iter0): 5ep / BS32 / LR3e-6  -> student S0
# stage1 gold SFT(iter0)     : 20ep / BS8 / LR5e-6  -> teacher T0
# stage2 T0 标注合成数据      : infer norm data -> iter1 predictions
# stage3 refine + iter1/noise: 5ep / BS32 / LR3e-6  -> noisy student S1
# stage4 gold SFT(iter1)     : 20ep / BS8 / LR5e-6  -> final teacher T1
#
# 每个阶段成功后写 marker 文件；中断后重跑同一脚本会跳过已完成阶段，
# 未完成阶段用 --resume auto 从 train_state 继续。每轮 JSONL 指标实时落盘。
#
# 用法：bash scripts/train_tagbert_ds2_full.sh          # 顺序跑全部
#       STAGE=3 bash scripts/train_tagbert_ds2_full.sh  # 只跑某阶段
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

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

SYN0="res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123"
SFT0="res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123"
SYN1="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
SFT1="res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
PRED="outputs/predictions/tagbert/res_all5_gpt-3.5-turbo-0125_mix_iter1.csv"

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

marker_done() { [ -f "${METRIC_DIR}/tagbert_ds2_$1.done" ]; }
mark_done() { touch "${METRIC_DIR}/tagbert_ds2_$1.done"; }

cleanup_state() {
  local st="${CKPT_DIR}/$1_train_state.bin"
  if [ -f "$st" ]; then rm -f "$st" && echo "[cleanup] removed $(basename "$st")"; fi
}

run_export() {
  local log="$1" stem="$2" stage="$3" mode="$4"
  "$PY" scripts/export_metrics_from_log.py \
    --log "$log" --stem "$stem" \
    --family tagbert --stage "$stage" --mode "$mode" --overwrite
}

stage0() {
  marker_done stage0 && { echo "[stage0] already done, skip"; return; }
  export DS2_STAGE="tagbert_ds2_syn0"
  local LOG="${LOG_DIR}/tagbert_ds2_syn0_${STAMP}.log"
  echo "[stage0] synthetic warmup (iter0) | $(date) | ${LOG}"
  status "tagbert_ds2_syn0" "start" "5ep BS32 LR3e-6, log=${LOG}"
  "$PY" -u train_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all --mode synthetic_data \
    --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 0 \
    --epochs 5 --batch_size 32 --val_batch_size 64 \
    --learning_rate 3e-6 --max_len 128 \
    --seed 123 --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 $RESUME_FLAG 2>&1 | tee "$LOG"
  run_export "$LOG" "$SYN0" "tagbert_ds2_syn0" "synthetic_data"
  test -s "${CKPT_DIR}/${SYN0}_best.bin"
  cleanup_state "$SYN0"
  mark_done stage0
  status "tagbert_ds2_syn0" "done" "best=${SYN0}_best.bin"
}

stage1() {
  marker_done stage1 && { echo "[stage1] already done, skip"; return; }
  export DS2_STAGE="tagbert_ds2_sft0"
  local LOG="${LOG_DIR}/tagbert_ds2_sft0_${STAMP}.log"
  echo "[stage1] gold SFT -> T0 | $(date) | ${LOG}"
  status "tagbert_ds2_sft0" "start" "20ep BS8 LR5e-6, pre=${SYN0}_best.bin"
  "$PY" -u train_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all --mode train_sft \
    --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 0 \
    --pre "${SYN0}_best.bin" \
    --epochs 20 --batch_size 8 --val_batch_size 64 \
    --learning_rate 5e-6 --max_len 128 \
    --seed 123 --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 $RESUME_FLAG 2>&1 | tee "$LOG"
  run_export "$LOG" "$SFT0" "tagbert_ds2_sft0" "train_sft"
  test -s "${CKPT_DIR}/${SFT0}_best.bin"
  cleanup_state "$SFT0"
  mark_done stage1
  status "tagbert_ds2_sft0" "done" "teacher T0=${SFT0}_best.bin"
}

stage2() {
  marker_done stage2 && { echo "[stage2] already done, skip"; return; }
  export DS2_STAGE="tagbert_ds2_infer"
  local LOG="${LOG_DIR}/tagbert_ds2_infer_${STAMP}.log"
  echo "[stage2] T0 labeling synthetic data | $(date) | ${LOG}"
  status "tagbert_ds2_infer" "start" "checkpoint=${SFT0}_best.bin"
  "$PY" -u infer_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all \
    --num_shots 5 --engine gpt-3.5-turbo-0125 --type mix \
    --pre_iter 0 --checkpoint "${SFT0}_best.bin" \
    --batch_size 64 --max_len 128 \
    --seed 123 --device cuda --num_workers 8 \
    2>&1 | tee "$LOG"
  test -s "$PRED"
  mark_done stage2
  status "tagbert_ds2_infer" "done" "predictions=${PRED}"
}

stage3() {
  marker_done stage3 && { echo "[stage3] already done, skip"; return; }
  export DS2_STAGE="tagbert_ds2_syn1"
  local LOG="${LOG_DIR}/tagbert_ds2_syn1_${STAMP}.log"
  echo "[stage3] label_refine + iter1 noisy student | $(date) | ${LOG}"
  status "tagbert_ds2_syn1" "start" "refine + 5ep BS32 LR3e-6"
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
    --learning_rate 3e-6 --max_len 128 \
    --seed 123 --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 $RESUME_FLAG 2>&1 | tee "$LOG"
  run_export "$LOG" "$SYN1" "tagbert_ds2_syn1" "synthetic_data"
  test -s "${CKPT_DIR}/${SYN1}_best.bin"
  cleanup_state "$SYN1"
  mark_done stage3
  status "tagbert_ds2_syn1" "done" "best=${SYN1}_best.bin"
}

stage4() {
  marker_done stage4 && { echo "[stage4] already done, skip"; return; }
  export DS2_STAGE="tagbert_ds2_sft1"
  local LOG="${LOG_DIR}/tagbert_ds2_sft1_${STAMP}.log"
  echo "[stage4] gold SFT -> final T1 | $(date) | ${LOG}"
  status "tagbert_ds2_sft1" "start" "20ep BS8 LR5e-6, pre=${SYN1}_best.bin"
  "$PY" -u train_tag_bert.py \
    --model_path "$DS2_BERT_MODEL" \
    --domain res --dataset all --mode train_sft \
    --engine gpt-3.5-turbo-0125 --num_shots 5 --type mix --iter 1 \
    --pre "${SYN1}_best.bin" \
    --epochs 20 --batch_size 8 --val_batch_size 64 \
    --learning_rate 5e-6 --max_len 128 \
    --seed 123 --device cuda \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers 8 $RESUME_FLAG 2>&1 | tee "$LOG"
  run_export "$LOG" "$SFT1" "tagbert_ds2_sft1" "train_sft"
  test -s "${CKPT_DIR}/${SFT1}_best.bin"
  cleanup_state "$SFT1"
  mark_done stage4
  status "tagbert_ds2_sft1" "done" "final teacher=${SFT1}_best.bin"
}

echo "===== TAG-BERT + DS2-ABSA full pipeline | STAGE=${STAGE:-all} | $(date) ====="
case "${STAGE:-all}" in
  0) stage0 ;;
  1) stage1 ;;
  2) stage2 ;;
  3) stage3 ;;
  4) stage4 ;;
  all) stage0; stage1; stage2; stage3; stage4 ;;
  *) echo "Unknown STAGE=${STAGE}" >&2; exit 2 ;;
esac
echo "===== TAG-BERT + DS2-ABSA stage ${STAGE:-all} finished | $(date) ====="
