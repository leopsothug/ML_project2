#!/bin/bash
set -ex
cd /scratch/hmir/ML_project2
exec > log_s3r4.txt 2>&1
git config --global --add safe.directory /scratch/hmir/ML_project2
pip install -q uv
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/karlsson/nanochat_cache
export PYTHONUNBUFFERED=1
SKIP_PRETRAIN=1 TAG=d12_mathcode_v1 SFT_TAG=hector_sft_metamath \
  SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm_big:1,metamathqa:0.1,smoltalk:1" \
  RL_MATH_TOKENS=1e7 RL_TAG=hector_rl_metamath bash runs/experiment.sh
