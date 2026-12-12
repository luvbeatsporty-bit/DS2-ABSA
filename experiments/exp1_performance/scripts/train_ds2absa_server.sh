#!/usr/bin/env bash
# =============================================================================
# Paraphrase + DS2-ABSA —— AutoDL 服务器 (RTX 4080 32GB / 17 CPU) 高性能运行脚本
#
# 仅调整"运行方式"，不改变模型结构、损失函数、评测口径、数据或训练超参。
# 有效 batch 仍为论文 BS32；本机因 MPS 内存小才用 BS8 x accum4，服务器显存充足，
# 直接用 BS32 x accum1，减少 3/4 的 Python 循环与 kernel 启动开销。
#
# 用法：
#   cd ${AUTODL_TMP}/DS2-ABSA-main
#   bash scripts/train_ds2absa_server.sh            # 从头训练
#   RESUME=1 bash scripts/train_ds2absa_server.sh   # 从 train_state 自动续跑
# =============================================================================
set -euo pipefail

# 激活 conda base（非交互 SSH 不加载 PATH）
source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd "$(dirname "$0")/.."

# ---- 路径配置（数据盘 ${AUTODL_TMP}，避免撑爆 30G 系统盘）----
export DS2_PROJECT_DIR="${DS2_PROJECT_DIR:-$(pwd)}"
export DS2_OUTPUT_DIR="${DS2_OUTPUT_DIR:-${AUTODL_TMP}/DS2-ABSA-main/outputs}"
export DS2_DATA_DIR="${DS2_DATA_DIR:-$(pwd)/data}"
export DS2_SYNTHETIC_NORM_DIR="${DS2_SYNTHETIC_NORM_DIR:-$(pwd)/data_synthetic_norm}"
export DS2_SYNTHETIC_RELEASE_DIR="${DS2_SYNTHETIC_RELEASE_DIR:-$(pwd)/data_synthetic_refined}"
export DS2_T5_MODEL="${DS2_T5_MODEL:-${AUTODL_TMP}/models/t5-base}"

# ---- 运行优化开关 ----
RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then
  RESUME_FLAG="--resume auto"
fi

# 日志与内存/时间记录
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/ds2absa_server_${STAMP}.log"

echo "Log: $LOG_FILE"
echo "Device: cuda | Effective BS: 32 (BS32 x accum1) | workers: 8 | TF32: on"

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
  $RESUME_FLAG \
  2>&1 | tee "$LOG_FILE"
