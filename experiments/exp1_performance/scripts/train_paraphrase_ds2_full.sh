#!/usr/bin/env bash
# =============================================================================
# Paraphrase + DS²-ABSA —— 论文完整两阶段（AutoDL RTX 4080 SUPER 32GB / 17 CPU）
#
# stage0 合成数据预热：DS²-ABSA refined data (iter1/noise), 5ep, 有效 BS32, LR3e-5
# stage1 金标准数据微调：以上述 best student 初始化，5% gold, 20ep, BS8, LR1e-4
# 最终评测模型 = stage1 gold SFT teacher T1。
#
# 仅改变运行方式（micro batch + 梯度累积保持有效 batch、worker、TF32、生成分块），
# 不改模型/损失/评测/数据/超参。每轮实时写 JSONL 指标，每轮保存 train_state，
# best 按 Val F1 更新；RESUME=1 时 --resume auto 可从断点继续。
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
export DS2_SYNTHETIC_RELEASE_DIR="${DS2_SYNTHETIC_RELEASE_DIR:-$(pwd)/data_synthetic_refined}"
export DS2_T5_MODEL="${DS2_T5_MODEL:-${AUTODL_TMP}/models/t5-base}"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
mkdir -p "$LOG_DIR" "$METRIC_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

cleanup_state() {
  local st="${DS2_OUTPUT_DIR}/checkpoints/paraphrase/$1_train_state.bin"
  if [ -f "$st" ]; then rm -f "$st" && echo "[cleanup] removed $(basename "$st")"; fi
}

SYN_STEM="res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
SFT_STEM="res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
SYN_LOG="${LOG_DIR}/paraphrase_ds2_syn_${STAMP}.log"
SFT_LOG="${LOG_DIR}/paraphrase_ds2_gold_${STAMP}.log"

echo "===== Paraphrase + DS2-ABSA full two-stage | $(date) ====="
status "para_ds2_syn" "start" "5ep effBS32 LR3e-5, log=${SYN_LOG}"

# ---------- stage0: synthetic warmup (iter1 noisy student) ----------
export DS2_STAGE="synthetic_warmup"
"$PY" -u train_paraphrase.py \
  --model_path "$DS2_T5_MODEL" \
  --domain res --dataset all \
  --mode synthetic_data \
  --engine gpt-3.5-turbo-0125 \
  --num_shots 5 --type mix --iter 1 --noise \
  --epochs 5 \
  --batch_size 32 --grad_accum_steps 1 \
  --val_batch_size 64 \
  --learning_rate 3e-5 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --persistent_workers --prefetch_factor 4 \
  --non_blocking_transfer \
  --generate_chunk 32 --eval_cache_clear epoch \
  --tf32 --cudnn_benchmark \
  $RESUME_FLAG 2>&1 | tee "$SYN_LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$SYN_LOG" --stem "$SYN_STEM" \
  --family paraphrase --stage synthetic_warmup --mode synthetic_data --overwrite
test -s "${DS2_OUTPUT_DIR}/checkpoints/paraphrase/${SYN_STEM}_best.bin"
cleanup_state "$SYN_STEM"
status "para_ds2_syn" "done" "best=${SYN_STEM}_best.bin"

# ---------- stage1: gold SFT -> final teacher T1 ----------
echo "[stage1] gold SFT -> final T1 | $(date)"
status "para_ds2_gold" "start" "20ep BS8 LR1e-4, pre=${SYN_STEM}_best.bin, log=${SFT_LOG}"
export DS2_STAGE="gold_sft"
"$PY" -u train_paraphrase.py \
  --model_path "$DS2_T5_MODEL" \
  --domain res --dataset all \
  --mode train_sft \
  --pre "${SYN_STEM}_best.bin" \
  --engine gpt-3.5-turbo-0125 \
  --num_shots 5 --type mix --iter 1 \
  --epochs 20 \
  --batch_size 8 --grad_accum_steps 1 \
  --val_batch_size 64 \
  --learning_rate 1e-4 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 --persistent_workers --prefetch_factor 4 \
  --non_blocking_transfer \
  --generate_chunk 32 --eval_cache_clear epoch \
  --tf32 --cudnn_benchmark \
  $RESUME_FLAG 2>&1 | tee "$SFT_LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$SFT_LOG" --stem "$SFT_STEM" \
  --family paraphrase --stage gold_sft --mode train_sft --overwrite
test -s "${DS2_OUTPUT_DIR}/checkpoints/paraphrase/${SFT_STEM}_best.bin"
cleanup_state "$SFT_STEM"
status "para_ds2_gold" "done" "final teacher=${SFT_STEM}_best.bin"

echo "===== Paraphrase + DS2-ABSA full two-stage finished | $(date) ====="
status "para_ds2_all" "done" "final checkpoint=${SFT_STEM}_best.bin"
