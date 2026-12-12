#!/usr/bin/env bash
# =============================================================================
# Table 5 —— "Analysis of text-label alignment" (5%-shot, DS2-ABSA(Para))
#
# 表的结构：2 数据集 × 2 数据流 × 2 标签状态 = 8 个独立训练
#
#   行                      训练数据
#   Key-point-driven        data_synthetic_norm/{lap,res}/all5_..._key.json
#   w/ label refinement     data_synthetic_refined/instructabsa/{lap,res}/all5_..._key.json
#   Instance-driven         data_synthetic_norm/{lap,res}/all5_..._ins.json
#   w/ label refinement     data_synthetic_refined/instructabsa/{lap,res}/all5_..._ins.json
#
# 训练口径（论文附录 Table 7 的 Synthetic Data + INSTRUCTABSA 一行）：
#   有效 BS 24（micro 8 × accum 3）/ LR 2e-5 / 5 epoch / max_len 108 / seed 123
#   **只用单条数据流的合成数据，不混入 gold，也不做 gold SFT** —— 这样测到的
#   才是「合成数据标签和文本对不对得上」，而不是下游任务性能。
#
# 评测口径（论文 Table 5 的三列）：
#   Asp   = aspect 抽取 F1（忽略极性）
#   Senti = 极性 macro-F1（默认在数据实际出现的类别上做 macro，另存 3 类版本）
#   Pair  = (aspect, polarity) 联合 F1
#
# 用法：
#   bash scripts/run_table5.sh                 # 跑全部 8 格
#   DOMAINS=lap bash scripts/run_table5.sh     # 只跑 Lap14
#   TYPES=ins ITERS=0 bash scripts/run_table5.sh
#   NOISE_ITER1=1 bash scripts/run_table5.sh   # 精炼行加 token 删除噪声（附录对照）
#   FORCE=1 bash scripts/run_table5.sh         # 忽略已有 checkpoint，重训
#   SKIP_TRAIN=1 bash scripts/run_table5.sh    # 只对已有 checkpoint 重算指标
#   SAVE_STATE=0 CLEAN_CKPT=1 bash scripts/run_table5.sh
#                                              # 磁盘紧张时：不写 9G 断点、评分后删
#                                              # checkpoint，峰值占用仅 ~1.5G/格
#
# 产物：
#   logs/table5/{stem}.log                     单格训练日志
#   logs/table5/table5_metrics.jsonl           单格 best-checkpoint 的三指标（可重复追加）
#   logs/table5/status.jsonl                   逐格状态
#   outputs/metrics/instructabsa_{stem}.jsonl  训练循环逐轮三指标（trainer 自动写）
#   outputs/checkpoints/instructabsa/{stem}_best.bin
# =============================================================================
set -euo pipefail

if [ -z "${BASH_VERSION:-}" ]; then
  echo "This script needs bash (uses PIPESTATUS); run: bash scripts/run_table5.sh" >&2
  exit 1
fi

cd "$(dirname "$0")/.."

# ---- Python / 设备 ----
if [ -z "${PYTHON:-}" ]; then
  if [ -x "${CONDA_PREFIX}/bin/python" ]; then PYTHON=${CONDA_PREFIX}/bin/python
  elif command -v python3 >/dev/null 2>&1; then PYTHON=python3
  else echo "python not found; set PYTHON=..." >&2; exit 1; fi
fi
DEVICE="${DEVICE:-cuda}"

# ---- 路径 ----
export DS2_PROJECT_DIR="${DS2_PROJECT_DIR:-$(pwd)}"
export DS2_OUTPUT_DIR="${DS2_OUTPUT_DIR:-$(pwd)/outputs}"
export DS2_DATA_DIR="${DS2_DATA_DIR:-$(pwd)/data}"
export DS2_SYNTHETIC_NORM_DIR="${DS2_SYNTHETIC_NORM_DIR:-$(pwd)/data_synthetic_norm}"
export DS2_SYNTHETIC_RELEASE_DIR="${DS2_SYNTHETIC_RELEASE_DIR:-$(pwd)/data_synthetic_refined}"
if [ -z "${DS2_INSTRUCT_MODEL:-}" ]; then
  # 优先本地权重（服务器通常没配 HF 镜像），否则退回 HuggingFace ID。
  for cand in \
    ${AUTODL_TMP}/models/tk-instruct-large-def-pos \
    "$(pwd)/../models/tk-instruct-large-def-pos" \
    "$(pwd)/models/tk-instruct-large-def-pos"; do
    if [ -d "$cand" ]; then DS2_INSTRUCT_MODEL="$cand"; break; fi
  done
fi
export DS2_INSTRUCT_MODEL="${DS2_INSTRUCT_MODEL:-allenai/tk-instruct-large-def-pos}"
# 精炼那两行必须读「仓库发布的」refined 数据（论文用的就是它）。若本机此前跑过
# 自训练、outputs/data_synthetic_refined/ 下存在同名文件，会默认覆盖发布版，
# 因此这里强制走发布版。
export DS2_FORCE_RELEASE_REFINED=1

# ---- 实验配置 ----
DOMAINS="${DOMAINS:-lap res}"
TYPES="${TYPES:-key ins}"
ITERS="${ITERS:-0 1}"
ENGINE="${ENGINE:-gpt-3.5-turbo-0125}"
SHOTS="${SHOTS:-5}"
SEED="${SEED:-123}"
EPOCHS="${EPOCHS:-5}"
MAX_LEN="${MAX_LEN:-108}"
MICRO_BS="${MICRO_BS:-8}"
ACCUM="${ACCUM:-3}"          # 8 x 3 = 24，与论文 Synthetic Data 行一致
VAL_BS="${VAL_BS:-32}"
WORKERS="${WORKERS:-8}"
NOISE_ITER1="${NOISE_ITER1:-0}"   # 1 = 精炼行额外加输入噪声（对照实验）
FORCE="${FORCE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
# 磁盘管理：8 格 × (best 1.5G + train_state 2G) ≈ 28G。空间紧张时按需清理。
KEEP_STATE="${KEEP_STATE:-1}"     # 0 = 每格评分后删 train_state（放弃断点续跑）
CLEAN_CKPT="${CLEAN_CKPT:-0}"     # 1 = 评分后连 best 一起删（只留指标）
SAVE_STATE="${SAVE_STATE:-1}"     # 0 = 不写 ~9G 的断点状态（磁盘紧张时必开）
DUMP_PREDS="${DUMP_PREDS:-1}"     # 1 = 每格保留预测 CSV（几百 KB，删 ckpt 后仍可重算指标）

LOG_DIR="${TABLE5_LOG_DIR:-logs/table5}"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/instructabsa"
METRIC_JOURNAL="${LOG_DIR}/table5_metrics.jsonl"
mkdir -p "$LOG_DIR" "$CKPT_DIR" "$(dirname "$METRIC_JOURNAL")"

RESUME_FLAG=""
STATE_FLAG=""
if [ "${SAVE_STATE}" = "0" ]; then
  STATE_FLAG="--no_save_state"
elif [ "${RESUME:-1}" = "1" ]; then
  RESUME_FLAG="--resume auto"
fi

status() {
  printf '{"ts":"%s","cell":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${LOG_DIR}/status.jsonl"
}

for DOMAIN in $DOMAINS; do
  for TYPE in $TYPES; do
    for ITER in $ITERS; do
      NOISE_FLAG=""
      NOISE_SUFFIX=""
      if [ "$ITER" = "1" ] && [ "$NOISE_ITER1" = "1" ]; then
        NOISE_FLAG="--noise"
        NOISE_SUFFIX="_noise"
      fi
      STEM="${DOMAIN}_all${SHOTS}_${ENGINE}_${TYPE}_iter${ITER}${NOISE_SUFFIX}_seed${SEED}"
      BEST="${CKPT_DIR}/${STEM}_best.bin"
      STATE="${CKPT_DIR}/${STEM}_train_state.bin"
      LOG="${LOG_DIR}/${STEM}.log"

      echo "=============================================================="
      echo "Cell ${DOMAIN}/${TYPE}/iter${ITER}${NOISE_SUFFIX} | $(date)"
      echo "  ckpt : ${BEST}"
      AVAIL_KB=$(df -Pk "$CKPT_DIR" | awk 'NR==2{print $4}')
      if [ "${AVAIL_KB:-99999999}" -lt 4000000 ]; then
        echo "  [warn] only $((AVAIL_KB / 1024)) MB free under ${CKPT_DIR}; one cell needs ~3.5 GB"
      fi
      "$PYTHON" - "$DOMAIN" "$TYPE" "$ITER" "$SHOTS" "$ENGINE" <<'PY' || true
import sys
sys.path.insert(0, ".")
from utils.utils import synthetic_file
domain, dtype, it, shots, engine = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
print(f"  data : {synthetic_file(domain, 'all', shots, engine, dtype, it, 'instructabsa')}")
PY
      status "$STEM" "start" "iter=${ITER} noise=${NOISE_ITER1}"

      if [ "$SKIP_TRAIN" = "1" ]; then
        echo "  [skip] SKIP_TRAIN=1"
      elif [ "$FORCE" != "1" ] && [ -f "$BEST" ]; then
        echo "  [skip] best checkpoint exists (FORCE=1 to retrain)"
      else
        set +e
        DS2_STAGE="table5_${DOMAIN}_${TYPE}_iter${ITER}" \
        "$PYTHON" -u train_instructabsa.py \
          --model_path "$DS2_INSTRUCT_MODEL" \
          --domain "$DOMAIN" --dataset all \
          --mode synthetic_data --engine "$ENGINE" \
          --num_shots "$SHOTS" --type "$TYPE" --iter "$ITER" $NOISE_FLAG \
          --epochs "$EPOCHS" \
          --batch_size "$MICRO_BS" --grad_accum_steps "$ACCUM" \
          --val_batch_size "$VAL_BS" \
          --learning_rate 2e-5 --max_len "$MAX_LEN" \
          --seed "$SEED" --device "$DEVICE" \
          --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
          --select_metric pair \
          --num_workers "$WORKERS" --persistent_workers --prefetch_factor 4 \
          --non_blocking_transfer --generate_chunk 32 --eval_cache_clear epoch \
          --tf32 --cudnn_benchmark \
          $STATE_FLAG $RESUME_FLAG 2>&1 | tee "$LOG"
        TRAIN_RC=${PIPESTATUS[0]}
        set -e
        if [ "$TRAIN_RC" != "0" ]; then
          echo "  [fail] training exited with ${TRAIN_RC}; see ${LOG}" >&2
          status "$STEM" "train_failed" "rc=${TRAIN_RC} log=${LOG}"
          continue
        fi
      fi

      if [ ! -f "$BEST" ]; then
        echo "  [fail] checkpoint missing, cannot score: ${BEST}" >&2
        status "$STEM" "no_checkpoint" "expected=${BEST}"
        continue
      fi

      echo "  [eval] three-metric scoring on test"
      set +e
      "$PYTHON" scripts/eval_table5.py \
        --family instructabsa --domain "$DOMAIN" --type "$TYPE" --iter "$ITER" $NOISE_FLAG \
        --seed "$SEED" --split test --ckpt "$BEST" \
        --max_len "$MAX_LEN" --batch_size "$VAL_BS" --device "$DEVICE" \
        $( [ "$DUMP_PREDS" = "1" ] && echo --dump_preds "${LOG_DIR}/preds/${STEM}" ) \
        --out "$METRIC_JOURNAL" 2>&1 | tee -a "$LOG"
      EVAL_RC=${PIPESTATUS[0]}
      set -e
      if [ "$EVAL_RC" != "0" ]; then
        echo "  [fail] evaluation exited with ${EVAL_RC}; see ${LOG}" >&2
        status "$STEM" "eval_failed" "rc=${EVAL_RC} log=${LOG}"
        continue
      fi

      status "$STEM" "done" "metrics appended to ${METRIC_JOURNAL}"

      if [ "$KEEP_STATE" = "0" ] && [ -f "$STATE" ]; then
        rm -f "$STATE" && echo "  [cleanup] removed $(basename "$STATE")"
      fi
      if [ "$CLEAN_CKPT" = "1" ] && [ -f "$BEST" ]; then
        rm -f "$BEST" && echo "  [cleanup] removed $(basename "$BEST") (metrics already recorded)"
      fi
    done
  done
done

echo "=============================================================="
echo "All Table-5 cells finished | $(date)"
echo "Next: python scripts/summarize_table5.py"
