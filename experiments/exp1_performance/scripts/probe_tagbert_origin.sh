#!/usr/bin/env bash
# =============================================================================
# TAG-BERT + Origin 诊断探针：定位「论文 51.64 vs 本机 29.50」的原因
#
# 固定不变：数据 sample5_all.json(122)、BS8、bs8、seed123、max_len128、
#           init=tagbert_origin_init_seed123.bin、评测口径
# 只改两点（分别验证）：
#   A) LR 5e-5（10x），20ep  -> 验证「学习率是否是瓶颈」
#   B) LR 5e-6（论文值），60ep -> 验证「步数是否是瓶颈」
#
# 探针使用独立 engine 名，不覆盖正式结果 res_all5_origin_mix_sft_iter0_seed123。
# 用法：bash scripts/probe_tagbert_origin.sh A|B
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python
cd "$(dirname "$0")/.."

export DS2_PROJECT_DIR="${DS2_PROJECT_DIR:-$(pwd)}"
export DS2_OUTPUT_DIR="${DS2_OUTPUT_DIR:-$(pwd)/outputs}"
export DS2_DATA_DIR="${DS2_DATA_DIR:-$(pwd)/data}"
export DS2_BERT_MODEL="${DS2_BERT_MODEL:-${AUTODL_TMP}/models/bert-base-uncased}"

MODE="${1:?pass A or B}"
case "$MODE" in
  A) ENGINE="probe_lr5e5"; LR=5e-5; EP=20 ;;
  B) ENGINE="probe_ep60";  LR=5e-6; EP=60 ;;
  *) echo "mode must be A or B" >&2; exit 2 ;;
esac

LOG="logs/baselines/tagbert_${ENGINE}_$(date +%Y%m%d_%H%M%S).log"
export DS2_STAGE="tagbert_${ENGINE}"
echo "===== probe $MODE | lr=$LR ep=$EP | $(date) | $LOG ====="

"$PY" -u train_tag_bert.py \
  --model_path "$DS2_BERT_MODEL" \
  --domain res --dataset all \
  --mode train_sft \
  --engine "$ENGINE" --num_shots 5 --type mix --iter 0 \
  --pre tagbert_origin_init_seed123.bin \
  --epochs "$EP" \
  --batch_size 8 --val_batch_size 64 \
  --learning_rate "$LR" --max_len 128 \
  --seed 123 --device cuda \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 \
  --num_workers 8 \
  2>&1 | tee "$LOG"

"$PY" scripts/export_metrics_from_log.py \
  --log "$LOG" --stem "res_all5_${ENGINE}_mix_sft_iter0_seed123" \
  --family tagbert --stage "tagbert_${ENGINE}" --mode train_sft --overwrite

rm -f "outputs/checkpoints/tagbert/res_all5_${ENGINE}_mix_sft_iter0_seed123_train_state.bin"
echo "===== probe $MODE done | $(date) ====="
