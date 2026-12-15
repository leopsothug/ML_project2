#!/bin/bash
# Usage: bash recipe.sh <NANOCHAT_BASE_DIR> <base checkpoint tag>
# Applies the best post-training recipe (SFT S3 + RL math 1e7) to a finished pretrained checkpoint.
set -ex
BASE="$1"; TAG="$2"; NAME="magic_${TAG}"
cd /scratch/hmir/ML_project2
exec > "log_${NAME}.txt" 2>&1
git config --global --add safe.directory /scratch/hmir/ML_project2
pip install -q uv
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="$BASE" PYTHONUNBUFFERED=1
flock "$BASE/.hector_data.lock" bash -c '
  for s in tinygsm_big metamathqa; do
    [ -d "$NANOCHAT_BASE_DIR/data/sft/$s" ] || python -m scripts.prepare_data --config configs/data/mathcode_v2.json --only $s
  done
  python -m scripts.prepare_data --rl'
SKIP_PRETRAIN=1 TAG="$TAG" SFT_TAG="${NAME}_sft" \
  SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm_big:1,metamathqa:0.1,smoltalk:1" \
  RL_MATH_TOKENS=1e7 RL_TAG="${NAME}_rl" bash runs/experiment.sh
