#!/bin/bash
# Run the pretraining experiments back to back (~9 GPU-hours).
# Run runs/exp0_score_web.sh FIRST -- exp3 and exp5 need its keep-lists, and without them they train on
# unfiltered FineWeb and still report a normal-looking score.
# No `set -e`: if one run dies, the rest should still get their turn.
cd "$(dirname "$0")/.." || exit 1


bash runs/exp2_domain.sh
bash runs/exp3_eduweb.sh
bash runs/exp4_webq.sh
bash runs/exp5_edustrict.sh
bash runs/exp6_arith.sh
bash runs/exp8_packing.sh

python -m scripts.collect_results
