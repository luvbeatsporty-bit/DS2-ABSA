#!/usr/bin/env bash
# =============================================================================
# TAG-BERT + Origin / MELM baseline —— AutoDL RTX 4080 SUPER 32GB
#
# 论文 Table 7 Few-shot Gold / TAG-BERT: BS8 / LR5e-6 / 20ep。
# MELM 是 data augmentation baseline（†），与 Origin 同模型同配置，仅数据不同
# （Origin 122 条 gold；MELM 704 条增强），故同样用 BS8 / LR5e-6 / 20ep。
#
# 用法：DATA=origin|melm RESUME=0|1 bash scripts/train_tagbert_baselines.sh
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

DATA="${DATA:?pass origin or melm}"
case "$DATA" in
  origin)
    export DS2_STAGE="tagbert_origin"
    MODE="train_sft"; ENGINE="origin"; TYPE="mix"; PRE="tagbert_origin_init_seed123.bin"
    STEM="res_all5_origin_mix_sft_iter0_seed123"
    ;;
  melm)
    export DS2_STAGE="tagbert_melm"
    MODE="synthetic_data"; ENGINE="melm"; TYPE="key"; PRE=""
    STEM="res_all5_melm_key_iter0_seed123"
    ;;
  *) echo "DATA must be origin or melm" >&2; exit 2 ;;
esac

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
mkdir -p "$LOG_DIR" "$METRIC_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="${LOG_DIR}/tagbert_${DATA}_${STAMP}.log"

RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then RESUME_FLAG="--resume auto"; fi

status() {
  printf '{"ts":"%s","stage":"%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

echo "===== TAG-BERT + ${DATA} | $(date) | log=${LOG} ====="
status "tagbert_${DATA}" "start" "BS8 LR5e-6 20ep, log=${LOG}"

PRE_FLAG=()
if [ -n "$PRE" ]; then PRE_FLAG=(--pre "$PRE"); fi

"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all \
  --mode "$MODE" \
  --engine "$ENGINE" --num_shots 5 --type "$TYPE" --iter 0 \
  "${PRE_FLAG[@]}" \
  --epochs 20 \
  --batch_size 8 \
  --val_batch_size 64 \
  --learning_rate 5e-6 --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 \
  $RESUME_FLAG 2>&1 | tee "$LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$LOG" --stem "$STEM" \
  --family tagbert --stage "tagbert_${DATA}" --mode "$MODE" --overwrite

STATE="${DS2_OUTPUT_DIR}/checkpoints/tagbert/${STEM}_train_state.bin"
if [ -f "$STATE" ]; then rm -f "$STATE" && echo "[cleanup] removed $(basename "$STATE")"; fi

status "tagbert_${DATA}" "done" "best=${STEM}_best.bin"
echo "===== TAG-BERT + ${DATA} finished | $(date) ====="
