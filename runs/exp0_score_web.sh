#!/bin/bash
# =============================================================================
# EXPERIMENT 0 -- MODEL-BASED DATA SELECTION: score FineWeb with an open-weight quality classifier
#
# No training happens here. This is the prerequisite for exp3 and exp5: it scores FineWeb documents with an
# open-weight educational-quality classifier and writes the keep-lists that my_filters:edu_keep reads.
#
# README section 8, rule 5: "your filters may score catalog documents with a model (your own, or an open-weight
# model with a known parameter count) to decide what to keep. Declare 2 x active_params x tokens_scored as
# data_flops of that source ... Closed models behind APIs may not be used." C_data is DECLARED, not charged
# against B. The model only selects: it never rewrites a document and never generates one.
#
# Why a separate pass instead of calling the model inside the filter: filters run per document in a single CPU
# process inside the pipeline's build loop (nanochat/datapipe.py:313), so a GPU forward per document would be
# millions of unbatched calls. Batching needs the documents up front, so scoring happens here and the filter
# becomes a set-membership test on the pipeline's own doc_key.
#
#   PREVIEW_ONLY=1 bash runs/exp0_score_web.sh   # FIRST: 2000 documents, ~1 min, writes nothing.
#                                                # Check the histogram is not degenerate and read the examples --
#                                                # a classifier loaded wrong produces a plausible-looking constant.
#   bash runs/exp0_score_web.sh                  # the real pass: ~1.4h on an A100, resumable (finished shards
#                                                # are skipped), ~13 GB of shard downloads that the data build
#                                                # then reuses from cache
#
# Afterwards: paste the two printed lines (data_flops + notes) into configs/data/ours.json, replacing the
# PLACEHOLDER entries for web_edu and web_edu_strict. The keep-list sha256 belongs in the notes because the spec
# is hashed into the source fingerprint (nanochat/datapipe.py:379), so a new keep-list then forces a rebuild
# instead of silently reusing stale data.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR" results

# ---- what is scored, and how the thresholds are chosen -------------------------------------------------------
SOURCE="${SOURCE:-web_edu}"
MODEL="${MODEL:-HuggingFaceFW/fineweb-edu-classifier}"   # open weights, parameter count MEASURED at load time
BATCH_SIZE="${BATCH_SIZE:-64}"
PREVIEW_ONLY="${PREVIEW_ONLY:-}"

# exp3's operating point: the highest threshold whose kept documents still hold this many tokens. The final run
# needs 0.35 x 3.52e9 web tokens and the packer keeps ~65% of document tokens by default, so 0.35*3.52e9/0.65.
TARGET_TOKENS="${TARGET_TOKENS:-1.9e9}"
# exp5's stricter cut, on the same scoring pass (so it costs no extra data_flops). 3.0 is the FineWeb-Edu headline.
STRICT_THRESHOLD="${STRICT_THRESHOLD:-3.0}"

# Python environment (uv) -- `uv sync` installs transformers, which pyproject.toml declares for exactly this script
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# 1) Sanity preview: a classifier that silently loads wrong still returns numbers, so look at them first.
echo ">>> preview: scoring 2000 documents with $MODEL (nothing is written)"
python -m scripts.score_data --source "$SOURCE" --config configs/data/ours.json \
    --model "$MODEL" --batch-size "$BATCH_SIZE" --max-docs 2000 --preview 10

if [ -n "$PREVIEW_ONLY" ]; then
  echo ">>> PREVIEW_ONLY set: stopping here. Re-run without it for the full pass."
  exit 0
fi

# -----------------------------------------------------------------------------
# 2) The full scoring pass (resumable: a finished shard is skipped on re-run)
echo ">>> full scoring pass"
python -m scripts.score_data --source "$SOURCE" --config configs/data/ours.json \
    --model "$MODEL" --batch-size "$BATCH_SIZE"

# -----------------------------------------------------------------------------
# 3) Turn scores into keep-lists: --from-scores reads the stored scores, so no model and no GPU are needed
# and both thresholds come from the ONE scoring pass above (CPU, seconds, free).
echo ">>> keep-list for exp3 (quality as high as the token budget allows)"
python -m scripts.score_data --source "$SOURCE" --from-scores --out-name web_edu \
    --target-tokens "$TARGET_TOKENS" --write

echo ">>> keep-list for exp5 (stricter threshold, same scores -- no extra data_flops)"
python -m scripts.score_data --source "$SOURCE" --from-scores --out-name web_edu_strict \
    --threshold "$STRICT_THRESHOLD" --write

echo
echo ">>> done. Keep-lists and sidecars are in $NANOCHAT_BASE_DIR/keeplists/"
echo ">>> NEXT: paste the printed data_flops + notes into configs/data/ours.json (web_edu, web_edu_strict),"
echo ">>>       then: python tests/test_configs.py && bash runs/exp3_eduweb.sh"
