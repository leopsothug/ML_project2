#!/bin/bash
# =============================================================================
# Experiment runner: rebuilds our model from scratch (data -> tokenizer -> pretraining -> SFT -> optional RL -> eval -> packaging).
# Defaults = our submitted model: data ours.json, mixture final_code40_webq, 6800 steps, SFT with MetaMathQA 0.2, RL on 3e7 math tokens (~96% of the budget).
# Exploration runs override the defaults with environment variables, e.g.:
#   SKIP_DATA=1 ITERS=2520 MIXTURE=configs/mixtures/grid_math.json TAG=d12_grid_math bash runs/experiment.sh
#   SKIP_PRETRAIN=1 TAG=d12_grid_math SFT_TAG=d12_gm_sftB SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1" bash runs/experiment.sh
#   ... and RL after the SFT: add RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7 (RL checkpoint: ${SFT_TAG}_rl)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-final}"                                               # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"                                        # tag of the SFT checkpoint
MIXTURE="${MIXTURE:-configs/mixtures/final_code40_webq.json}"     # pretraining mixture
ITERS="${ITERS:-6800}"                                            # pretraining steps: 6800 ~ 92% of B
DEPTH="${DEPTH:-12}"                                              # model depth: 12 (110M scaling params), 14 (164M), 16 (235M)
DEVICE_BATCH="${DEVICE_BATCH:-32}"                                # sequences per GPU micro-batch: 16 for d14/d16 (40 GB GPU)
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm_big:1,metamathqa:0.2,smoltalk:1}" # SFT mixture
RL_MATH_TOKENS="${RL_MATH_TOKENS:-3e7}"                           # RL tokens on math (GSM8K). RL runs only if this
RL_CODE_TOKENS="${RL_CODE_TOKENS:-}"                              #   or RL_CODE_TOKENS (TinyGSM + MBPP) is set
RL_TAG="${RL_TAG:-${SFT_TAG}_rl}"                                 # tag of the RL checkpoint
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
# Data, built with the standard pipeline (dedup + decontamination + manifests): only the sources our model uses
python -m scripts.prepare_data --config configs/data/ours.json --only fineweb,web_q,finemath,codeparrot,gsm8k,mbpp,tinygsm_big,metamathqa,smoltalk
# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train
fi

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture=$MIXTURE \
    --num-iterations=$ITERS --save-every=1000 \
    --device-batch-size=$DEVICE_BATCH \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$SFT_MIXTURE" \
    --device-batch-size=$DEVICE_BATCH \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
FINAL_MODEL="sft:$SFT_TAG"
FINAL_TAG="$SFT_TAG"

# -----------------------------------------------------------------------------
# RL (optional, fixed pipeline), from the SFT checkpoint: only if RL_MATH_TOKENS and/or RL_CODE_TOKENS is set
if [ -n "$RL_MATH_TOKENS$RL_CODE_TOKENS" ]; then
    # The fixed RL problems (CPU, skipped if already built). Two runs must not build them at the same time:
    # to launch several RL runs in parallel, build them once before.
    python -m scripts.prepare_data --rl
    $LAUNCH scripts.chat_rl $SEP \
        --model-tag=$SFT_TAG --output-tag=$RL_TAG \
        --math-tokens=${RL_MATH_TOKENS:-0} --code-tokens=${RL_CODE_TOKENS:-0} \
        --run=$WANDB_RUN
    $LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output results/${RL_TAG}.json
    FINAL_MODEL="rl:$RL_TAG"
    FINAL_TAG="$RL_TAG"
fi

# Package it like a submission (then fill in its data_card.json)
python -m scripts.make_submission --model $FINAL_MODEL --runner runs/experiment.sh --out submission_${FINAL_TAG}