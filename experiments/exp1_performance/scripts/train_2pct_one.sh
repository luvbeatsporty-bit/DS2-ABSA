#!/usr/bin/env bash
# =============================================================================
# One 2%-shot experiment: backbone x {origin, melm, ds2}.
# Resumable: every stage writes per-epoch JSONL immediately; --resume auto
# continues from the last finished epoch; a .done marker skips finished jobs.
# Usage: bash scripts/train_2pct_one.sh tagbert origin
# =============================================================================
set -euo pipefail

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate base
PY=${CONDA_PREFIX}/bin/python

cd ${AUTODL_TMP}/DS2-ABSA-main

export DS2_PROJECT_DIR="$(pwd)"
export DS2_OUTPUT_DIR="$(pwd)/outputs"
export DS2_DATA_DIR="$(pwd)/data"
export DS2_SYNTHETIC_NORM_DIR="$(pwd)/data_synthetic_norm"
export DS2_SYNTHETIC_RELEASE_DIR="$(pwd)/data_synthetic_refined"
export DS2_BERT_MODEL="${AUTODL_TMP}/models/bert-base-uncased"
export DS2_T5_MODEL="${AUTODL_TMP}/models/t5-base"
export DS2_INSTRUCT_MODEL="${AUTODL_TMP}/models/tk-instruct-large-def-pos"

BACKBONE="${1:?backbone: tagbert|paraphrase|instructabsa}"
METHOD="${2:?method: origin|melm|ds2}"

LOG_DIR="${DS2_OUTPUT_DIR}/../logs/baselines"
METRIC_DIR="${DS2_OUTPUT_DIR}/metrics"
CKPT_DIR="${DS2_OUTPUT_DIR}/checkpoints/${BACKBONE}"
mkdir -p "$LOG_DIR" "$METRIC_DIR" "$CKPT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
DONE="${METRIC_DIR}/done_2pct_${BACKBONE}_${METHOD}.marker"
RESUME_FLAG=""
[ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume auto"

status() {
  printf '{"ts":"%s","stage":"2pct_%s_%s","status":"%s","detail":"%s"}\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "$BACKBONE" "$METHOD" "$1" "$2" \
    >> "${METRIC_DIR}/pipeline_status.jsonl"
}

export_metrics() {
  local log="$1" stem="$2" stage="$3" mode="$4"
  "$PY" scripts/export_metrics_from_log.py \
    --log "$log" --stem "$stem" --family "$BACKBONE" \
    --stage "$stage" --mode "$mode" --overwrite || true
}

cleanup_state() {
  local st="${CKPT_DIR}/$1_train_state.bin"
  if [ -f "$st" ]; then rm -f "$st" && echo "[cleanup] removed $(basename "$st")"; fi
}

marker_done() { [ -f "${METRIC_DIR}/$1.done" ]; }
mark_done() { touch "${METRIC_DIR}/$1.done"; }

if [ -f "$DONE" ]; then
  echo "[skip] 2%-shot ${BACKBONE}+${METHOD} already done ($DONE)"
  exit 0
fi

echo "===== 2%-shot ${BACKBONE} + ${METHOD} | $(date) ====="
status start "log prefix=logs/baselines/2pct_${BACKBONE}_${METHOD}_*"

# ---------------------------------------------------------------- TAG-BERT
if [ "$BACKBONE" = "tagbert" ]; then
  if [ "$METHOD" = "origin" ]; then
    STEM="res_all2_origin_mix_sft_iter0_seed123"
    LOG="${LOG_DIR}/2pct_tagbert_origin_${STAMP}.log"
    export DS2_STAGE="tagbert_2pct_origin"
    "$PY" -u train_tag_bert.py \
      --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
      --mode train_sft --engine origin --num_shots 2 --type mix --iter 0 \
      --pre tagbert_origin_init_seed123.bin \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate 5e-6 --max_len 128 \
      --seed 123 --device cuda --log_step 30 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$STEM" "tagbert_2pct_origin" "train_sft"
    cleanup_state "$STEM"

  elif [ "$METHOD" = "melm" ]; then
    STEM="res_all2_melm_key_iter0_seed123"
    LOG="${LOG_DIR}/2pct_tagbert_melm_${STAMP}.log"
    export DS2_STAGE="tagbert_2pct_melm"
    "$PY" -u train_tag_bert.py \
      --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
      --mode synthetic_data --engine melm --num_shots 2 --type key --iter 0 \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate 5e-6 --max_len 128 \
      --seed 123 --device cuda --log_step 30 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$STEM" "tagbert_2pct_melm" "synthetic_data"
    cleanup_state "$STEM"

  elif [ "$METHOD" = "ds2" ]; then
    SYN0="res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123"
    SFT0="res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123"
    SYN1="res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
    SFT1="res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
    PRED="outputs/predictions/tagbert/res_all2_gpt-3.5-turbo-0125_mix_iter1.csv"

    if ! marker_done tagbert_ds2_2pct_stage0; then
      LOG="${LOG_DIR}/2pct_tagbert_ds2_syn0_${STAMP}.log"
      export DS2_STAGE="tagbert_2pct_ds2_syn0"
      "$PY" -u train_tag_bert.py \
        --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
        --mode synthetic_data --engine gpt-3.5-turbo-0125 \
        --num_shots 2 --type mix --iter 0 \
        --epochs 5 --batch_size 32 --val_batch_size 64 \
        --learning_rate 3e-6 --max_len 128 \
        --seed 123 --device cuda --log_step 30 \
        --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
        $RESUME_FLAG 2>&1 | tee "$LOG"
      export_metrics "$LOG" "$SYN0" "tagbert_2pct_ds2_syn0" "synthetic_data"
      test -s "${CKPT_DIR}/${SYN0}_best.bin"
      cleanup_state "$SYN0"
      mark_done tagbert_ds2_2pct_stage0
    fi

    if ! marker_done tagbert_ds2_2pct_stage1; then
      LOG="${LOG_DIR}/2pct_tagbert_ds2_sft0_${STAMP}.log"
      export DS2_STAGE="tagbert_2pct_ds2_sft0"
      "$PY" -u train_tag_bert.py \
        --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
        --mode train_sft --engine gpt-3.5-turbo-0125 \
        --num_shots 2 --type mix --iter 0 --pre "${SYN0}_best.bin" \
        --epochs 20 --batch_size 8 --val_batch_size 64 \
        --learning_rate 5e-6 --max_len 128 \
        --seed 123 --device cuda --log_step 30 \
        --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
        $RESUME_FLAG 2>&1 | tee "$LOG"
      export_metrics "$LOG" "$SFT0" "tagbert_2pct_ds2_sft0" "train_sft"
      test -s "${CKPT_DIR}/${SFT0}_best.bin"
      cleanup_state "$SFT0"
      mark_done tagbert_ds2_2pct_stage1
    fi

    if ! marker_done tagbert_ds2_2pct_stage2; then
      LOG="${LOG_DIR}/2pct_tagbert_ds2_infer_${STAMP}.log"
      export DS2_STAGE="tagbert_2pct_ds2_infer"
      "$PY" -u infer_tag_bert.py \
        --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
        --num_shots 2 --engine gpt-3.5-turbo-0125 --type mix \
        --pre_iter 0 --checkpoint "${SFT0}_best.bin" \
        --batch_size 64 --max_len 128 --seed 123 --device cuda \
        --num_workers 8 2>&1 | tee "$LOG"
      test -s "$PRED"
      mark_done tagbert_ds2_2pct_stage2
    fi

    if ! marker_done tagbert_ds2_2pct_stage3; then
      LOG="${LOG_DIR}/2pct_tagbert_ds2_syn1_${STAMP}.log"
      export DS2_STAGE="tagbert_2pct_ds2_syn1"
      for T in key ins; do
        "$PY" -m postprocess.label_refine \
          --family tagbert --iteration 1 --domain res --dataset all \
          --num_shots 2 --engine gpt-3.5-turbo-0125 --type "$T" --model_dtype mix
      done
      "$PY" -u train_tag_bert.py \
        --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
        --mode synthetic_data --engine gpt-3.5-turbo-0125 \
        --num_shots 2 --type mix --iter 1 --noise \
        --epochs 5 --batch_size 32 --val_batch_size 64 \
        --learning_rate 3e-6 --max_len 128 \
        --seed 123 --device cuda --log_step 30 \
        --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
        $RESUME_FLAG 2>&1 | tee "$LOG"
      export_metrics "$LOG" "$SYN1" "tagbert_2pct_ds2_syn1" "synthetic_data"
      test -s "${CKPT_DIR}/${SYN1}_best.bin"
      cleanup_state "$SYN1"
      mark_done tagbert_ds2_2pct_stage3
    fi

    LOG="${LOG_DIR}/2pct_tagbert_ds2_sft1_${STAMP}.log"
    export DS2_STAGE="tagbert_2pct_ds2_sft1"
    "$PY" -u train_tag_bert.py \
      --model_path "$DS2_BERT_MODEL" --domain res --dataset all \
      --mode train_sft --engine gpt-3.5-turbo-0125 \
      --num_shots 2 --type mix --iter 1 --pre "${SYN1}_best.bin" \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate 5e-6 --max_len 128 \
      --seed 123 --device cuda --log_step 30 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$SFT1" "tagbert_2pct_ds2_sft1" "train_sft"
    test -s "${CKPT_DIR}/${SFT1}_best.bin"
    cleanup_state "$SFT1"
    mark_done tagbert_ds2_2pct_stage4
  fi
fi

# --------------------------------------------------------------- PARAPHRASE
if [ "$BACKBONE" = "paraphrase" ]; then
  if [ "$METHOD" = "origin" ] || [ "$METHOD" = "melm" ]; then
    if [ "$METHOD" = "origin" ]; then
      STEM="res_all2_origin_mix_sft_iter0_seed123"
      EXTRA=(--mode train_sft --engine origin --type mix --iter 0)
      STAGE="paraphrase_2pct_origin"
    else
      STEM="res_all2_melm_key_iter0_seed123"
      EXTRA=(--mode synthetic_data --engine melm --type key --iter 0)
      STAGE="paraphrase_2pct_melm"
    fi
    LOG="${LOG_DIR}/2pct_paraphrase_${METHOD}_${STAMP}.log"
    export DS2_STAGE="$STAGE"
    "$PY" -u train_paraphrase.py \
      --model_path "$DS2_T5_MODEL" --domain res --dataset all \
      "${EXTRA[@]}" --num_shots 2 \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate 1e-4 --max_len 128 \
      --seed 123 --device cuda --log_step 20 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$STEM" "$STAGE" "${EXTRA[0]}"
    cleanup_state "$STEM"

  elif [ "$METHOD" = "ds2" ]; then
    SYN="res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
    SFT="res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
    LOG="${LOG_DIR}/2pct_paraphrase_ds2_syn_${STAMP}.log"
    export DS2_STAGE="paraphrase_2pct_ds2_syn"
    "$PY" -u train_paraphrase.py \
      --model_path "$DS2_T5_MODEL" --domain res --dataset all \
      --mode synthetic_data --engine gpt-3.5-turbo-0125 \
      --num_shots 2 --type mix --iter 1 --noise \
      --epochs 5 --batch_size 32 --val_batch_size 64 \
      --learning_rate 3e-5 --max_len 128 \
      --seed 123 --device cuda --log_step 20 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$SYN" "paraphrase_2pct_ds2_syn" "synthetic_data"
    test -s "${CKPT_DIR}/${SYN}_best.bin"
    cleanup_state "$SYN"

    LOG="${LOG_DIR}/2pct_paraphrase_ds2_gold_${STAMP}.log"
    export DS2_STAGE="paraphrase_2pct_ds2_gold"
    "$PY" -u train_paraphrase.py \
      --model_path "$DS2_T5_MODEL" --domain res --dataset all \
      --mode train_sft --engine gpt-3.5-turbo-0125 \
      --num_shots 2 --type mix --iter 1 --pre "${SYN}_best.bin" \
      --epochs 20 --batch_size 8 --val_batch_size 64 \
      --learning_rate 1e-4 --max_len 128 \
      --seed 123 --device cuda --log_step 20 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$SFT" "paraphrase_2pct_ds2_gold" "train_sft"
    test -s "${CKPT_DIR}/${SFT}_best.bin"
    cleanup_state "$SFT"
  fi
fi

# ------------------------------------------------------------- INSTRUCTABSA
if [ "$BACKBONE" = "instructabsa" ]; then
  if [ "$METHOD" = "origin" ] || [ "$METHOD" = "melm" ]; then
    if [ "$METHOD" = "origin" ]; then
      STEM="res_all2_origin_mix_sft_iter0_seed123"
      EXTRA=(--mode train_sft --engine origin --type mix --iter 0)
      STAGE="instructabsa_2pct_origin"
    else
      STEM="res_all2_melm_key_iter0_seed123"
      EXTRA=(--mode synthetic_data --engine melm --type key --iter 0)
      STAGE="instructabsa_2pct_melm"
    fi
    LOG="${LOG_DIR}/2pct_instructabsa_${METHOD}_${STAMP}.log"
    export DS2_STAGE="$STAGE"
    "$PY" -u train_instructabsa.py \
      --model_path "$DS2_INSTRUCT_MODEL" --domain res --dataset all \
      "${EXTRA[@]}" --num_shots 2 \
      --epochs 20 --batch_size 8 --val_batch_size 32 \
      --learning_rate 1e-4 --max_len 108 \
      --seed 123 --device cuda --log_step 20 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$STEM" "$STAGE" "${EXTRA[0]}"
    cleanup_state "$STEM"

  elif [ "$METHOD" = "ds2" ]; then
    SYN="res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123"
    SFT="res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123"
    LOG="${LOG_DIR}/2pct_instructabsa_ds2_syn_${STAMP}.log"
    export DS2_STAGE="instructabsa_2pct_ds2_syn"
    "$PY" -u train_instructabsa.py \
      --model_path "$DS2_INSTRUCT_MODEL" --domain res --dataset all \
      --mode synthetic_data --engine gpt-3.5-turbo-0125 \
      --num_shots 2 --type mix --iter 1 --noise \
      --epochs 5 --batch_size 8 --grad_accum_steps 3 --val_batch_size 32 \
      --learning_rate 2e-5 --max_len 108 \
      --seed 123 --device cuda --log_step 50 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$SYN" "instructabsa_2pct_ds2_syn" "synthetic_data"
    test -s "${CKPT_DIR}/${SYN}_best.bin"
    cleanup_state "$SYN"

    LOG="${LOG_DIR}/2pct_instructabsa_ds2_gold_${STAMP}.log"
    export DS2_STAGE="instructabsa_2pct_ds2_gold"
    "$PY" -u train_instructabsa.py \
      --model_path "$DS2_INSTRUCT_MODEL" --domain res --dataset all \
      --mode train_sft --engine gpt-3.5-turbo-0125 \
      --num_shots 2 --type mix --iter 1 --pre "${SYN}_best.bin" \
      --epochs 20 --batch_size 8 --val_batch_size 32 \
      --learning_rate 1e-4 --max_len 108 \
      --seed 123 --device cuda --log_step 20 \
      --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 8 \
      --persistent_workers --prefetch_factor 4 --non_blocking_transfer \
      --generate_chunk 32 --eval_cache_clear epoch \
      --tf32 --cudnn_benchmark \
      $RESUME_FLAG 2>&1 | tee "$LOG"
    export_metrics "$LOG" "$SFT" "instructabsa_2pct_ds2_gold" "train_sft"
    test -s "${CKPT_DIR}/${SFT}_best.bin"
    cleanup_state "$SFT"
  fi
fi

touch "$DONE"
status done "2%-shot ${BACKBONE}+${METHOD} finished"
echo "===== 2%-shot ${BACKBONE} + ${METHOD} finished | $(date) ====="
