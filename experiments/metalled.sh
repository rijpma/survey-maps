#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Running this file runs both experiments in order.
# Optional: pin to GPU 0 if the server doesn't assign a GPU.
# export CUDA_VISIBLE_DEVICES=0

# B3 baseline
uv run --locked python src/segformer_rc.py \
    --masks-dir masks_metalled \
    --model nvidia/mit-b3 \
    --loss ce \
    --num-epochs 20 \
    --output-dir metalled-b3-ce "$@"

# B3 with the original 7:1 road weight
uv run --locked python src/segformer_rc.py \
    --masks-dir masks_metalled \
    --model nvidia/mit-b3 \
    --loss weighted-ce \
    --class-weight-object 7 \
    --num-epochs 20 \
    --output-dir metalled-b3-wce7 "$@"
