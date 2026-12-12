#!/usr/bin/env bash
# =============================================================================
# Generate DS2-ABSA dual-stream synthetic data with a chosen LLM backbone,
# then normalize both streams into data_synthetic_norm/.
#
# Usage:
#   bash scripts/run_synthesis_backbone.sh <backend> <engine> <domain> <shots> [model]
#
#   backend : openai | hf
#   engine  : label written into file names (deepseek-v3 / llama-3-8b-instruct / qwen2.5-7b-instruct)
#   domain  : lap | res | res15 | res16
#   shots   : 2 | 5
#   model   : API model id (openai) or local directory (hf)
#
# Examples:
#   # DeepSeek-V3 API
#   export DEEPSEEK_API_KEY=sk-...
#   bash scripts/run_synthesis_backbone.sh openai deepseek-v3 res 5 deepseek-chat
#   # (then also export API_BASE=https://api.deepseek.com)
#
#   # Local Llama-3-8B-Instruct
#   bash scripts/run_synthesis_backbone.sh hf llama-3-8b-instruct res 5 \
#        ${AUTODL_TMP}/models/llama-3-8b-instruct
#
#   # Local Qwen2.5-7B-Instruct
#   bash scripts/run_synthesis_backbone.sh hf qwen2.5-7b-instruct res 5 \
#        ${AUTODL_TMP}/models/qwen2.5-7b-instruct
#
# Tunables (env): NUM_SAMPLES (default 20000), NUM_THREADS (8), API_BASE,
#                 DEVICE (cuda), DTYPE (bfloat16), BATCH_SIZE (8), PYTHON.
# =============================================================================
set -euo pipefail

if [[ $# -lt 4 ]]; then
    sed -n '2,30p' "$0"
    exit 1
fi

BACKEND="$1"
ENGINE="$2"
DOMAIN="$3"
SHOTS="$4"
MODEL="${5:-}"

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
NUM_SAMPLES="${NUM_SAMPLES:-20000}"
NUM_THREADS="${NUM_THREADS:-8}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
BATCH_SIZE="${BATCH_SIZE:-8}"

# Training reads ``data_synthetic_norm`` at the project root by default, while
# label_refine writes ``outputs/data_synthetic_norm``; pin it so the two agree.
export DS2_NORMALIZED_OUTPUT_DIR="${DS2_NORMALIZED_OUTPUT_DIR:-data_synthetic_norm}"

COMMON=(--domain "${DOMAIN}" --dataset all --num_shots "${SHOTS}" --engine "${ENGINE}")
if [[ "${BACKEND}" == "hf" ]]; then
    if [[ -z "${MODEL}" ]]; then
        echo "[error] backend=hf requires a local model directory as the 5th argument" >&2
        exit 1
    fi
    COMMON+=(--backend hf --model "${MODEL}" --device "${DEVICE}" --dtype "${DTYPE}" --batch_size "${BATCH_SIZE}")
else
    COMMON+=(--backend openai --api_base "${API_BASE:-https://api.openai.com/v1}"
             --model "${MODEL:-${ENGINE}}" --num_threads "${NUM_THREADS}")
fi

echo "== [1/4] key-point stream (${ENGINE}, ${DOMAIN} ${SHOTS}%) =="
"${PYTHON}" scripts/generate_synthetic_data.py --type key "${COMMON[@]}" \
    --num_samples "${NUM_SAMPLES}" --max_new_tokens 160 \
    --progress_every 200 --checkpoint_every --resume

echo "== [2/4] instance-driven stream (${ENGINE}, ${DOMAIN} ${SHOTS}%) =="
"${PYTHON}" scripts/generate_synthetic_data.py --type ins "${COMMON[@]}" \
    --max_new_tokens 512 \
    --progress_every 200 --checkpoint_every --resume

echo "== [3/4] normalize key stream =="
"${PYTHON}" -m postprocess.label_refine --domain "${DOMAIN}" --dataset all \
    --num_shots "${SHOTS}" --engine "${ENGINE}" --type key --iteration 0

echo "== [4/4] normalize instance stream =="
"${PYTHON}" -m postprocess.label_refine --domain "${DOMAIN}" --dataset all \
    --num_shots "${SHOTS}" --engine "${ENGINE}" --type ins --iteration 0

echo "done -> ${DS2_NORMALIZED_OUTPUT_DIR}/${DOMAIN}/all${SHOTS}_${ENGINE}_{key,ins}.json"
