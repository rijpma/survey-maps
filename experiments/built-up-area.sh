#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Running this file runs all three experiments in order.
# Optional: pin to GPU 0 if the server doesn't assign a GPU.
# export CUDA_VISIBLE_DEVICES=0

# B2 baseline: preserve settlement colours and avoid obscuring shapes with text.
uv run --locked python src/segformer_rc.py \
    --target built-up-area \
    --model nvidia/mit-b2 \
    --loss ce \
    --bw-probability 0 \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir built-up-area-b2-ce "$@"

# B3 baseline
uv run --locked python src/segformer_rc.py \
    --target built-up-area \
    --model nvidia/mit-b3 \
    --loss ce \
    --bw-probability 0 \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir built-up-area-b3-ce "$@"

# B3 with an additional Dice loss for shape overlap
uv run --locked python src/segformer_rc.py \
    --target built-up-area \
    --model nvidia/mit-b3 \
    --loss ce-dice \
    --dice-weight 0.5 \
    --bw-probability 0 \
    --text-probability 0 \
    --num-epochs 20 \
    --output-dir built-up-area-b3-ce-dice "$@"
