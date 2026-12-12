#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

FAMILY=${1:?Pass tagbert, paraphrase, or instructabsa}
DOMAIN=${2:-res}
NUM_SHOTS=${3:-5}
ENGINE=${4:-gpt-3.5-turbo-0125}
PRE_ITER=${5:-0}
CHECKPOINT=${6:?Pass the validation-selected teacher checkpoint filename or path}
DEVICE=${7:-${DS2_DEVICE:-cuda:0}}
DATASET=${DS2_DATASET:-all}
SEED=${DS2_SEED:-123}
PYTHON=${PYTHON:-python3}

case "${FAMILY}" in
    tagbert)
        PROGRAM=infer_tag_bert.py
        MODEL=${DS2_BERT_MODEL:-bert-base-uncased}
        MAX_LEN=128
        ;;
    paraphrase)
        PROGRAM=infer_paraphrase.py
        MODEL=${DS2_T5_MODEL:-t5-base}
        MAX_LEN=128
        ;;
    instructabsa)
        PROGRAM=infer_instructabsa.py
        MODEL=${DS2_INSTRUCT_MODEL:-allenai/tk-instruct-large-def-pos}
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
    --num_shots "${NUM_SHOTS}" \
    --engine "${ENGINE}" \
    --type mix \
    --pre_iter "${PRE_ITER}" \
    --checkpoint "${CHECKPOINT}" \
    --seed "${SEED}" \
    --batch_size 64 \
    --max_len "${MAX_LEN}" \
    --device "${DEVICE}"
