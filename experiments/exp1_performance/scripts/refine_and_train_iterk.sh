#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

FAMILY=${1:?Pass tagbert, paraphrase, or instructabsa}
DOMAIN=${2:-res}
NUM_SHOTS=${3:-5}
ENGINE=${4:-gpt-3.5-turbo-0125}
ITER=${5:-1}
DEVICE=${6:-${DS2_DEVICE:-cuda:0}}
DATASET=${DS2_DATASET:-all}
EPOCHS=${DS2_EPOCHS:-5}
SEED=${DS2_SEED:-123}
PYTHON=${PYTHON:-python3}

for TYPE in key ins; do
    "${PYTHON}" -m postprocess.label_refine \
        --family "${FAMILY}" \
        --iteration "${ITER}" \
        --domain "${DOMAIN}" \
        --dataset "${DATASET}" \
        --num_shots "${NUM_SHOTS}" \
        --engine "${ENGINE}" \
        --type "${TYPE}" \
        --model_dtype mix
done

case "${FAMILY}" in
    tagbert)
        PROGRAM=train_tag_bert.py
        MODEL=${DS2_BERT_MODEL:-bert-base-uncased}
        LR=3e-6
        BATCH_SIZE=32
        MAX_LEN=128
        ;;
    paraphrase)
        PROGRAM=train_paraphrase.py
        MODEL=${DS2_T5_MODEL:-t5-base}
        LR=3e-5
        BATCH_SIZE=32
        MAX_LEN=128
        ;;
    instructabsa)
        PROGRAM=train_instructabsa.py
        MODEL=${DS2_INSTRUCT_MODEL:-allenai/tk-instruct-large-def-pos}
        LR=2e-5
        BATCH_SIZE=24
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
    --mode synthetic_data \
    --engine "${ENGINE}" \
    --num_shots "${NUM_SHOTS}" \
    --type mix \
    --iter "${ITER}" \
    --noise \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate "${LR}" \
    --max_len "${MAX_LEN}" \
    --seed "${SEED}" \
    --device "${DEVICE}"
