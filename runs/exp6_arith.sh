#!/bin/bash
# =============================================================================
# EXPERIMENT 6 -- TARGETED SELECTION: arithmetic-dense documents
#
# H1: the `arithmetic` subset is 25% of the grade and the baseline scores 2% on it, yet no catalog dataset
# contains arithmetic problems. my_filters:arithmetic_qa selects FineMath documents that actually do arithmetic on
# explicit numbers, in words ("90 times 37") and in symbols ("90 * 37 = 3330") -- the eval asks in words while the
# calculator tool only accepts symbols, so documents showing both teach the translation.
# Read results/*_diag.json for the calculator-call rate, not only the score: that is what H1 is about.
#
# NOTE: weights are renormalized (nanochat/dataset.py:load_mixture), so adding arith_qa:0.05 on top of weights that
# already sum to 1 dilutes the others slightly. That is the honest fixed-token-budget comparison.
#
# Pretraining is IDENTICAL to runs/baseline.sh -- d12, context 1024, 2520 steps, --batch-size omitted so
# base_train auto-computes 512 sequences (2520 x 512 x 1024 = 1.32e9 tokens = 12 tokens/param = 1.0e18 FLOPs =
# 35.2% of B). The only difference from the winning run is the added arith_qa share.
# This run is its own checkpoint lineage, so it does not accumulate against B: only the submitted model counts.
#
#   bash runs/exp6_arith.sh                    # 1 GPU, ~1.8h on an A100-80GB
#   NPROC=8 bash runs/exp6_arith.sh            # 8 GPUs on one node
#   SKIP_PRETRAIN=1 bash runs/exp6_arith.sh    # reuse the base checkpoint $TAG (data, tokenizer, pretraining skipped)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_exp6_arith}"              # base checkpoint tag
SFT_TAG="${SFT_TAG:-d12_exp6_arith}"      # SFT checkpoint tag (also the name of the results file)
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
mkdir -p "$NANOCHAT_BASE_DIR" results

# ---- the recipe under test ----------------------------------------------------------------------------------
# >>> EDIT AFTER THE EARLIER RUNS: set this to the best pretraining mixture found so far (exp2-exp5). <<<
WINNER_MIXTURE="fineweb:0.35,finemath:0.40,codeparrot:0.25"
PRETRAIN_MIXTURE="${WINNER_MIXTURE},arith_qa:0.05"
SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"   # unchanged from exp1
export NANOCHAT_PACK_REMAINDER=0   # nanochat/dataloader.py: keep the tails of cropped documents?
echo ">>> d12_exp6_arith"
echo ">>> pretrain: $PRETRAIN_MIXTURE"
echo ">>> sft:      $SFT_MIXTURE"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# The sources to build are derived from the two mixtures above, so the list can never go stale. 'fineweb' is always
# built: scripts/tok_train.py trains the fixed tokenizer on exactly that 4-shard build and refuses any other.
SOURCES="$(printf 'fineweb,%s,%s' "$PRETRAIN_MIXTURE" "$SFT_MIXTURE" | tr ',' '\n' | sed 's/:.*//' \
          | grep -v '^$' | sort -u | paste -sd, -)"

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data: the standard pipeline (dedup + decontamination + manifests)
echo ">>> building data sources: $SOURCES"
python -m scripts.prepare_data --config configs/data/ours.json --only "$SOURCES"

# Tokenizer: the fixed one, identical for every team (BPE, 32K vocab, 2B characters of FineWeb). CPU, free.
# It is deterministic and does not depend on our mixture, so rebuilding it in every run would only burn node time
# (scripts/tok_train.py has no skip logic of its own). Delete the directory to force a retrain.
[ -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ] || python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=2520 \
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
# Official evaluation (greedy decoding, the fixed solver) + the full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
# Error analysis on the RAW generations: calculator-call rate, truncation, empty programs. Inference only, free.
$LAUNCH scripts.diagnose $SEP --model sft:$SFT_TAG \
    --output results/${SFT_TAG}_diag.json --save-raw results/${SFT_TAG}_raw.jsonl

echo ">>> done: results/${SFT_TAG}.json   |   table: python -m scripts.collect_results"
