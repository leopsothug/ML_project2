#!/bin/bash
# =============================================================================
# Experiment runner: rebuilds our model from scratch (data -> tokenizer -> pretraining -> SFT -> eval -> packaging).
# Defaults = the full run (recipe mathcode_v1, 6800 steps, ~92% of the budget).
# Exploration runs override the defaults with environment variables, e.g.:
#   SKIP_DATA=1 ITERS=2520 MIXTURE=configs/mixtures/grid_math.json TAG=d12_grid_math bash runs/experiment.sh
#   SKIP_PRETRAIN=1 TAG=d12_mathcode_full SFT_TAG=d12_full_sftB SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1" bash runs/experiment.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_mathcode_full}"                                   # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"                                        # tag of the SFT checkpoint
MIXTURE="${MIXTURE:-configs/mixtures/mathcode_v1.json}"           # pretraining mixture
ITERS="${ITERS:-6800}"                                            # pretraining steps: 6800 ~ 92% of B, 2520 ~ 34%
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}" # SFT mixture
SKIP_DATA="${SKIP_DATA:-}"             # set to 1 if the data and the tokenizer are already built
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
if [ -z "$SKIP_DATA" ]; then
# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests): configs/data/mathcode_v2.json
python -m scripts.prepare_data --config configs/data/mathcode_v2.json

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train
fi

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=$MIXTURE \
    --num-iterations=$ITERS --save-every=1000 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$SFT_MIXTURE" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package it like a submission (then fill in its data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out submission_${SFT_TAG}