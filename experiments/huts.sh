#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Running this file runs all three experiments in order.
# Optional: pin to GPU 0 if the server doesn't assign a GPU.
# export CUDA_VISIBLE_DEVICES=0

# B2 baseline: avoid painting synthetic text over small hut symbols.
uv run --locked python src/segformer_rc.py \
    --target huts \
    --model nvidia/mit-b2 \
    --loss ce \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir huts-b2-ce "$@"

# B3 baseline
uv run --locked python src/segformer_rc.py \
    --target huts \
    --model nvidia/mit-b3 \
    --loss ce \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir huts-b3-ce "$@"

# B3 with extra weight on hut pixels to reduce missed detections
uv run --locked python src/segformer_rc.py \
    --target huts \
    --model nvidia/mit-b3 \
    --loss weighted-ce \
    --class-weight-object 3 \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir huts-b3-wce3 "$@"
