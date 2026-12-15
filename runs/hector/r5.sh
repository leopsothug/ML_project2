#!/bin/bash
set -ex
cd /scratch/hmir/ML_project2
exec > log_r5.txt 2>&1
git config --global --add safe.directory /scratch/hmir/ML_project2
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/karlsson/nanochat_cache
export PYTHONUNBUFFERED=1
python -m scripts.chat_rl --model-tag=hector_sft_tinygsmbig --output-tag=hector_rl_math6e7 --math-tokens=6e7 --code-tokens=0
python -m scripts.evaluate --model rl:hector_rl_math6e7 --output results/hector_rl_math6e7.json
