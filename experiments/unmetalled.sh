#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Optional: pin to GPU 0 if the server doesn't assign a GPU.
# export CUDA_VISIBLE_DEVICES=0

uv run --locked python src/segformer_rc.py \
    --masks-dir masks_unmetalled \
    --model nvidia/mit-b3 \
    --loss weighted-ce \
    --class-weight-object 7 \
    --num-epochs 30 \
    --output-dir unmetalled-b3-wce7 "$@"
