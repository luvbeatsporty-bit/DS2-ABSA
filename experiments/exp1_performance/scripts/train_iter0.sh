#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DOMAIN=${1:-res}
NUM_SHOTS=${2:-5}
ENGINE=${3:-gpt-3.5-turbo-0125}
DEVICE=${4:-${DS2_DEVICE:-cuda:0}}
DATASET=${DS2_DATASET:-all}
EPOCHS=${DS2_EPOCHS:-5}
SEED=${DS2_SEED:-123}
PYTHON=${PYTHON:-python3}
BERT_MODEL=${DS2_BERT_MODEL:-bert-base-uncased}
T5_MODEL=${DS2_T5_MODEL:-t5-base}
INSTRUCT_MODEL=${DS2_INSTRUCT_MODEL:-allenai/tk-instruct-large-def-pos}
if [[ "${DOMAIN}" == "res16" ]]; then
    INSTRUCT_MAX_LEN=${DS2_INSTRUCT_MAX_LEN:-140}
else
    INSTRUCT_MAX_LEN=${DS2_INSTRUCT_MAX_LEN:-108}
fi

"${PYTHON}" train_tag_bert.py \
    --model_path "${BERT_MODEL}" \
    --domain "${DOMAIN}" \
    --dataset "${DATASET}" \
    --mode synthetic_data \
    --engine "${ENGINE}" \
    --num_shots "${NUM_SHOTS}" \
    --type mix \
    --iter 0 \
    --epochs "${EPOCHS}" \
    --batch_size 32 \
    --learning_rate 3e-6 \
    --seed "${SEED}" \
    --device "${DEVICE}"

"${PYTHON}" train_paraphrase.py \
    --model_path "${T5_MODEL}" \
    --domain "${DOMAIN}" \
    --dataset "${DATASET}" \
    --mode synthetic_data \
    --engine "${ENGINE}" \
    --num_shots "${NUM_SHOTS}" \
    --type mix \
    --iter 0 \
    --epochs "${EPOCHS}" \
    --batch_size 32 \
    --learning_rate 3e-5 \
    --seed "${SEED}" \
    --device "${DEVICE}"

"${PYTHON}" train_instructabsa.py \
    --model_path "${INSTRUCT_MODEL}" \
    --domain "${DOMAIN}" \
    --dataset "${DATASET}" \
    --mode synthetic_data \
    --engine "${ENGINE}" \
    --num_shots "${NUM_SHOTS}" \
    --type mix \
    --iter 0 \
    --epochs "${EPOCHS}" \
    --batch_size 24 \
    --learning_rate 2e-5 \
    --max_len "${INSTRUCT_MAX_LEN}" \
    --seed "${SEED}" \
    --device "${DEVICE}"
