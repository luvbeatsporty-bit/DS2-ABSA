#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

FAMILY=${1:?Pass tagbert, paraphrase, or instructabsa}
DOMAIN=${2:-res}
NUM_SHOTS=${3:-5}
ENGINE=${4:-gpt-3.5-turbo-0125}
ITER=${5:-0}
PRE_CKPT=${6:?Pass the validation-selected student checkpoint filename or path}
DEVICE=${7:-${DS2_DEVICE:-cuda:0}}
DATASET=${DS2_DATASET:-all}
EPOCHS=${DS2_SFT_EPOCHS:-20}
SEED=${DS2_SEED:-123}
PYTHON=${PYTHON:-python3}

case "${FAMILY}" in
    tagbert)
        PROGRAM=train_tag_bert.py
        MODEL=${DS2_BERT_MODEL:-bert-base-uncased}
        LR=5e-6
        MAX_LEN=128
        ;;
    paraphrase)
        PROGRAM=train_paraphrase.py
        MODEL=${DS2_T5_MODEL:-t5-base}
        LR=1e-4
        MAX_LEN=128
        ;;
    instructabsa)
        PROGRAM=train_instructabsa.py
        MODEL=${DS2_INSTRUCT_MODEL:-allenai/tk-instruct-large-def-pos}
        LR=1e-4
        if [[ "${DOMAIN}" == "res16" ]]; then
            MAX_LEN=${DS2_INSTRUCT_MAX_LEN:-140}
        else
            MAX_LEN=${DS2_INSTRUCT_MAX_LEN:-108}
        fi
        ;;
    *)
        echo "Unsupported family: ${FAMILY}" >&2
        exit 2
        ;;
esac

"${PYTHON}" "${PROGRAM}" \
    --model_path "${MODEL}" \
    --domain "${DOMAIN}" \
    --dataset "${DATASET}" \
    --mode train_sft \
    --engine "${ENGINE}" \
    --num_shots "${NUM_SHOTS}" \
    --type mix \
    --iter "${ITER}" \
    --pre "${PRE_CKPT}" \
    --epochs "${EPOCHS}" \
    --batch_size 8 \
    --learning_rate "${LR}" \
    --max_len "${MAX_LEN}" \
    --seed "${SEED}" \
    --device "${DEVICE}"
