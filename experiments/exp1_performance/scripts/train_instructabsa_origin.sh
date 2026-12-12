#!/usr/bin/env bash
# =============================================================================
# INSTRUCTABSA + Origin baseline —— AutoDL 服务器 (RTX 4080 SUPER 32GB / 17 CPU)
#
# 论文 Table 2 中 Origin 是「只用 5% gold 数据直接训练」的 baseline。
# 论文附录 Table 7 的 Few-shot Gold 配置：BS 8 / LR 1e-4 / 20 epoch。
# 数据：data/res/sample5_all.json（Res14 5%-shot，122 条）。
# 初始化：预训练 tk-instruct-large-def-pos（不使用 --pre，即不加载任何学生权重）。
#
# 断点续跑：
#   RESUME=1（默认）时传 --resume auto；若 outputs/checkpoints/instructabsa/
#   下存在 res_all5_origin_mix_sft_iter0_seed123_train_state.bin，会从上次
#   完成的那一轮继续；不存在则自动全新开始。
#   KEEP_STATE=1（默认）训练成功后保留 train_state 供下次续跑；
#   设为 0 则删除该断点文件以释放约 9.4G 磁盘。
#
# 结果落盘：
#   - 每轮 best（按 Val F1）→ outputs/checkpoints/instructabsa/res_all5_origin_mix_sft_iter0_seed123_best.bin
#   - 每轮完整断点 → 同目录 *_train_state.bin（含 optimizer/scheduler/RNG/next_epoch）
#   - 每轮指标 → outputs/metrics/instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl
#   - 阶段状态 → outputs/metrics/pipeline_status.jsonl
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
export DS2_STAGE="instructabsa_origin"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
mkdir -p "$LOG_DIR" "$METRIC_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="${LOG_DIR}/instructabsa_origin_${STAMP}.log"

DOMAIN="${DOMAIN:-res}"
STEM="${DOMAIN}_all5_origin_mix_sft_iter0_seed123"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/instructabsa"
STATE="${CKPT_DIR}/${STEM}_train_state.bin"
BEST="${CKPT_DIR}/${STEM}_best.bin"

RESUME_FLAG=""
if [ "${RESUME:-1}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

echo "===== INSTRUCTABSA + Origin | $(date) | log=${LOG} ====="
echo "[config] gold 5% (122), BS8, LR1e-4, 20ep, max_len 108, seed 123"
if [ -f "$STATE" ]; then
  echo "[resume] found $(basename "$STATE") -> continue from last finished epoch"
else
  echo "[resume] no train_state -> fresh run"
fi
status "inst_origin" "start" "gold 122, BS8 LR1e-4 20ep, log=${LOG}"

"$PY" -u train_instructabsa.py \
  --model_path "$DS2_INSTRUCT_MODEL" \
  --domain "$DOMAIN" --dataset all \
  --mode train_sft \
  --engine origin --num_shots 5 --type mix --iter 0 \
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

# best checkpoint 已按 Val F1 保存；train_state 默认保留以便续跑。
if [ "${KEEP_STATE:-1}" = "0" ] && [ -f "$STATE" ]; then
  rm -f "$STATE" && echo "[cleanup] removed $(basename "$STATE")"
elif [ -f "$STATE" ]; then
  echo "[keep] $(basename "$STATE") ($(du -h "$STATE" | cut -f1)) retained for future resume"
fi

# 导出逐轮指标。续跑时本次日志只含续跑的轮次，必须把所有同配置日志
# 按时间顺序拼接后再解析，否则 --overwrite 会丢掉中断前的轮次记录。
EXPORT_LOG="$LOG"
if ls "${LOG_DIR}"/instructabsa_origin_*.log >/dev/null 2>&1; then
  EXPORT_LOG="/tmp/instructabsa_origin_merged_${STAMP}.log"
  # shellcheck disable=SC2046
  cat $(ls -tr "${LOG_DIR}"/instructabsa_origin_*.log) > "$EXPORT_LOG"
  echo "[metrics] merged $(ls -1 "${LOG_DIR}"/instructabsa_origin_*.log | wc -l) logs -> ${EXPORT_LOG}"
fi

"$PY" scripts/export_metrics_from_log.py \
  --log "$EXPORT_LOG" \
  --stem "$STEM" \
  --family instructabsa --stage instructabsa_origin --mode train_sft --overwrite

status "inst_origin" "done" "best=${STEM}_best.bin"
echo "===== INSTRUCTABSA + Origin finished | $(date) ====="
