#!/bin/bash
# =============================================================================
# EXPERIMENT 7 -- THE SFT AXIS: post-training data, off an existing base checkpoint
#
# The only run that changes the SFT mixture instead of the pretraining mixture, so it needs no pretraining of its
# own: it fine-tunes the best base checkpoint produced by exp1-exp6 and costs ~5 minutes instead of 1.8 hours.
# Because pretraining is shared with that run, any score difference is attributable to post-training data alone.
#
# Three changes from the baseline SFT mixture, all aimed at the two weakest subsets:
#   smoltalk 1 -> 0.1            about three quarters of the baseline's SFT tokens are general chat
#   tinygsm -> tinygsm_big       10x more UNIQUE python_math-format data (21K -> 200K conversations)
#   mbpp 8 -> 16, + magicoder:2  the only real lever for mbpp_easy, which reads 0.0 at baseline
# A weight is an EPOCH COUNT over that source (tasks/registry.py:69), not a token share: `mbpp:16` trains on
# sixteen copies of MBPP. Scaling every weight therefore scales C_SFT.
#
# Unlike the other runs this one still BUILDS DATA -- its SFT sources (tinygsm_big, magicoder) are new -- it just
# has no pretraining stage. Run it with the winning base checkpoint:
#
#   TAG=d12_exp3_eduweb bash runs/exp7_sftmix.sh          # 1 GPU, ~5 min
#   TAG=d12_exp3_eduweb NPROC=8 bash runs/exp7_sftmix.sh  # must match the GPU count the base checkpoint was
#                                                         # trained with: the optimizer state is sharded per rank
#                                                         # (otherwise pass LOAD_OPTIMIZER=0, and say so in the report)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:?set TAG to the base checkpoint to fine-tune, e.g. TAG=d12_exp3_eduweb}"
SFT_TAG="${SFT_TAG:-d12_exp7_sftmix}"
LOAD_OPTIMIZER="${LOAD_OPTIMIZER:-1}"
mkdir -p "$NANOCHAT_BASE_DIR" results

# ---- the recipe under test ----------------------------------------------------------------------------------
SFT_MIXTURE="gsm8k:4,mbpp:16,tinygsm_big:1,magicoder:2,smoltalk:0.1"
echo ">>> $SFT_TAG: SFT-only, from base checkpoint $TAG"
echo ">>> sft: $SFT_MIXTURE"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Data: only the SFT sources of the mixture (the pretraining data already exists in $TAG's build)
SOURCES="$(echo "$SFT_MIXTURE" | tr ',' '\n' | sed 's/:.*//' | grep -v '^$' | sort -u | paste -sd, -)"
echo ">>> building SFT sources: $SOURCES"
python -m scripts.prepare_data --config configs/data/ours.json --only "$SOURCES"

# -----------------------------------------------------------------------------
# SFT (no pretraining stage in this experiment)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$SFT_MIXTURE" \
    --load-optimizer=$LOAD_OPTIMIZER \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Official evaluation (greedy decoding, the fixed solver) + the full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
# Error analysis on the RAW generations: calculator-call rate, truncation, empty programs. Inference only, free.
$LAUNCH scripts.diagnose $SEP --model sft:$SFT_TAG \
    --output results/${SFT_TAG}_diag.json --save-raw results/${SFT_TAG}_raw.jsonl

echo ">>> done: results/${SFT_TAG}.json   |   table: python -m scripts.collect_results"
