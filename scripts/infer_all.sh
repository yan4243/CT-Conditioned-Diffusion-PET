#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${1:?Usage: scripts/infer_all.sh CHECKPOINT [OUTPUT_DIR] [GPU]}"
OUTPUT_DIR="${2:-outputs}"
GPU="${3:-0}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/train.yaml}"
: "${PET_DATA_ROOT:?Set PET_DATA_ROOT to the directory containing the PET/CT DICOM files}"
: "${PET_LIST_PATH:?Set PET_LIST_PATH to the paired manifest directory}"

for setting in 8mm 12mm; do
  python infer.py \
    --config "${TRAIN_CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --model_type crossattn \
    --cond ct+lrpet \
    --sampler ddim \
    --ddim_steps 50 \
    --seed 42 \
    --phase test \
    --gpu "${GPU}" \
    --out_dir "${OUTPUT_DIR}/${setting}" \
    --out_dir_name "" \
    --dc_config "configs/infer_${setting}.yaml" \
    --unit case
done
