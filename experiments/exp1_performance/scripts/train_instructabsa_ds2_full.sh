#!/usr/bin/env bash
# =============================================================================
# INSTRUCTABSA + DS2-ABSA —— 严格对齐论文 noisy self-training 完整链路
# AutoDL 服务器 (RTX 4080 SUPER 32GB / 17 CPU)
#
# 完整链路（论文 §3.3 / README 137-204 行）：
#   stage0  iter0 initial student : 合成数据(norm) 训练 5ep  [BS24 eff, LR2e-5]
#   stage1  gold SFT -> teacher T0: 5% gold 微调 20ep        [BS8, LR1e-4]
#   stage2  T0 标注合成数据          : infer norm data -> pred CSV
#   stage3  refine + iter1 student : label_refine + 合成数据训练 5ep(+noise) [BS24 eff, LR2e-5]
#   stage4  gold SFT -> teacher T1  : 5% gold 微调 20ep        [BS8, LR1e-4]  <-- 最终评测模型
#   stage5  evaluate T1 on test 800
#
# 只调整"运行方式"（micro batch + 梯度累积保持有效 batch 不变、worker、TF32），
# 不改变模型结构、损失、评测口径、数据或训练超参。
#
# 用法：
#   STAGE=all bash scripts/train_instructabsa_ds2_full.sh       # 顺序跑全部阶段
#   STAGE=0 bash scripts/train_instructabsa_ds2_full.sh         # 只跑某阶段
#   RESUME=1 STAGE=0 bash scripts/train_instructabsa_ds2_full.sh
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd "$(dirname "$0")/.."

# ---- 路径（数据盘）----
export DS2_PROJECT_DIR="${DS2_PROJECT_DIR:-$(pwd)}"
export DS2_OUTPUT_DIR="${DS2_OUTPUT_DIR:-$(pwd)/outputs}"
export DS2_DATA_DIR="${DS2_DATA_DIR:-$(pwd)/data}"
export DS2_SYNTHETIC_NORM_DIR="${DS2_SYNTHETIC_NORM_DIR:-$(pwd)/data_synthetic_norm}"
export DS2_SYNTHETIC_RELEASE_DIR="${DS2_SYNTHETIC_RELEASE_DIR:-$(pwd)/data_synthetic_refined}"
export DS2_INSTRUCT_MODEL="${DS2_INSTRUCT_MODEL:-${AUTODL_TMP}/models/tk-instruct-large-def-pos}"

DOMAIN=res
DATASET=all
SHOTS=5
ENGINE=gpt-3.5-turbo-0125
SEED=123
DEVICE=cuda
MAX_LEN=108          # Res14 INSTRUCTABSA（脚本默认 108；res16 才是 140）
MICRO_BS=8           # 合成阶段 micro batch（显存安全）
SYN_ACCUM=3          # 8*3=24 = 论文合成阶段有效 BS
SFT_MICRO_BS=8
SFT_ACCUM=1          # 8*1=8 = 论文 gold 阶段有效 BS
WORKERS=8

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

COMMON_OPT="--num_workers ${WORKERS} --persistent_workers --prefetch_factor 4 \
  --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
  --tf32 --cudnn_benchmark --grad_accum_steps"

echo "===== INSTRUCTABSA + DS2-ABSA full pipeline | STAGE=${STAGE:-all} | $(date) ====="

# 训练正常完成后删除该阶段 train_state（含 ~6G optimizer 状态）。
# best.bin 才是后续阶段需要的模型；train_state 只在中断续跑时有用，
# 完整链路顺序执行不需要。磁盘 50G，不清理会被多个阶段的断点撑爆。
cleanup_state() {
  local name="$1"
  local st="${DS2_OUTPUT_DIR}/checkpoints/instructabsa/${name}_train_state.bin"
  if [ -f "$st" ]; then
    rm -f "$st" && echo "[cleanup] removed ${name}_train_state.bin"
  fi
}

# ---------- stage0: iter0 initial student (合成数据 5ep) ----------
stage0() {
  local LOG="${LOG_DIR}/inst_stage0_iter0_${STAMP}.log"
  export DS2_STAGE=0
  echo "[stage0] initial student on normalized synthetic data -> $LOG"
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" \
    --domain "$DOMAIN" --dataset "$DATASET" \
    --mode synthetic_data \
    --engine "$ENGINE" --num_shots "$SHOTS" --type mix --iter 0 \
    --epochs 5 \
    --batch_size "$MICRO_BS" --grad_accum_steps "$SYN_ACCUM" \
    --val_batch_size 32 \
    --learning_rate 2e-5 --max_len "$MAX_LEN" \
    --seed "$SEED" --device "$DEVICE" \
    --log_step 50 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers "$WORKERS" --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark \
    $RESUME_FLAG 2>&1 | tee "$LOG"
  cleanup_state "res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123"
}

# ---------- stage1: gold SFT -> teacher T0 ----------
stage1() {
  local PRE="${1:?pass iter0 student best checkpoint filename}"
  local LOG="${LOG_DIR}/inst_stage1_gold_T0_${STAMP}.log"
  export DS2_STAGE=1
  echo "[stage1] gold SFT -> teacher T0 from $PRE -> $LOG"
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" \
    --domain "$DOMAIN" --dataset "$DATASET" \
    --mode train_sft --pre "$PRE" \
    --engine "$ENGINE" --num_shots "$SHOTS" --type mix --iter 0 \
    --epochs 20 \
    --batch_size "$SFT_MICRO_BS" --grad_accum_steps "$SFT_ACCUM" \
    --val_batch_size 32 \
    --learning_rate 1e-4 --max_len "$MAX_LEN" \
    --seed "$SEED" --device "$DEVICE" \
    --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers "$WORKERS" --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark \
    $RESUME_FLAG 2>&1 | tee "$LOG"
  cleanup_state "res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123"
}

# ---------- stage2: T0 标注合成数据 ----------
stage2() {
  local CKPT="${1:?pass teacher T0 checkpoint filename}"
  local LOG="${LOG_DIR}/inst_stage2_infer_T0_${STAMP}.log"
  export DS2_STAGE=2
  echo "[stage2] T0 labeling synthetic data -> $LOG"
  "$PY" -u infer_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" \
    --domain "$DOMAIN" --dataset "$DATASET" \
    --num_shots "$SHOTS" --engine "$ENGINE" --type mix \
    --pre_iter 0 --checkpoint "$CKPT" \
    --batch_size 32 --max_len "$MAX_LEN" \
    --seed "$SEED" --device "$DEVICE" --num_workers "$WORKERS" \
    2>&1 | tee "$LOG"
}

# ---------- stage3: refine + iter1 noisy student ----------
stage3() {
  local LOG="${LOG_DIR}/inst_stage3_iter1_${STAMP}.log"
  export DS2_STAGE=3
  echo "[stage3] label_refine + iter1 noisy student -> $LOG"
  # 3a. label_refine: T0 预测 CSV + iter0 norm 数据 -> iter1 refined 数据
  for T in key ins; do
    "$PY" -m postprocess.label_refine \
      --family instructabsa --iteration 1 \
      --domain "$DOMAIN" --dataset "$DATASET" \
      --num_shots "$SHOTS" --engine "$ENGINE" \
      --type "$T" --model_dtype mix
  done
  # 3b. 在 refined 数据上训练 iter1 student (+noise)
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" \
    --domain "$DOMAIN" --dataset "$DATASET" \
    --mode synthetic_data \
    --engine "$ENGINE" --num_shots "$SHOTS" --type mix --iter 1 --noise \
    --epochs 5 \
    --batch_size "$MICRO_BS" --grad_accum_steps "$SYN_ACCUM" \
    --val_batch_size 32 \
    --learning_rate 2e-5 --max_len "$MAX_LEN" \
    --seed "$SEED" --device "$DEVICE" \
    --log_step 50 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers "$WORKERS" --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark \
    $RESUME_FLAG 2>&1 | tee "$LOG"
  cleanup_state "res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
}

# ---------- stage4: gold SFT -> teacher T1 (最终模型) ----------
stage4() {
  local PRE="${1:?pass iter1 student best checkpoint filename}"
  local LOG="${LOG_DIR}/inst_stage4_gold_T1_${STAMP}.log"
  export DS2_STAGE=4
  echo "[stage4] gold SFT -> teacher T1 (FINAL) from $PRE -> $LOG"
  "$PY" -u train_instructabsa.py \
    --model_path "$DS2_INSTRUCT_MODEL" \
    --domain "$DOMAIN" --dataset "$DATASET" \
    --mode train_sft --pre "$PRE" \
    --engine "$ENGINE" --num_shots "$SHOTS" --type mix --iter 1 \
    --epochs 20 \
    --batch_size "$SFT_MICRO_BS" --grad_accum_steps "$SFT_ACCUM" \
    --val_batch_size 32 \
    --learning_rate 1e-4 --max_len "$MAX_LEN" \
    --seed "$SEED" --device "$DEVICE" \
    --log_step 20 --num_warmup_steps 0 --max_grad_norm 1.0 \
    --num_workers "$WORKERS" --persistent_workers --prefetch_factor 4 \
    --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
    --tf32 --cudnn_benchmark \
    $RESUME_FLAG 2>&1 | tee "$LOG"
  cleanup_state "res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
}

case "${STAGE:-all}" in
  0) stage0 ;;
  1) stage1 "${PRE:?}" ;;
  2) stage2 "${CKPT:?}" ;;
  3) stage3 ;;
  4) stage4 "${PRE:?}" ;;
  all)
    echo "NOTE: STAGE=all runs stage0/3 automatically; SFT/infer stages need checkpoint names."
    echo "Recommended: run stages one by one (see README)."
    stage0
    ;;
  *) echo "Unknown STAGE=${STAGE}"; exit 2 ;;
esac

echo "===== pipeline stage ${STAGE:-all} done | $(date) ====="
