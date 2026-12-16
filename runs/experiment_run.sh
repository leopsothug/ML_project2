cd "$(dirname "$0")/.." || exit 1


bash runs/exp2_domain.sh
bash runs/exp3_eduweb.sh
bash runs/exp4_webq.sh
bash runs/exp5_edustrict.sh
bash runs/exp6_arith.sh
bash runs/exp8_packing.sh

MIXTURES=(
  configs/mixtures/abl_rawcode.json
  configs/mixtures/baseline.json
  configs/mixtures/full_fm70.json
  configs/mixtures/grid_code.json
  configs/mixtures/grid_code40.json
  configs/mixtures/grid_math.json
  configs/mixtures/grid_math70.json
  configs/mixtures/grid_math80.json
  configs/mixtures/grid_rawweb.json
  configs/mixtures/mathcode_v1.json
)

for MIXTURE in "${MIXTURES[@]}"; do
  tag="d${DEPTH:-12}_$(basename "$MIXTURE" .json)"
  [ -f "results/$tag.json" ] && continue   # already done
  MIXTURE="$MIXTURE" TAG="$tag" bash runs/experiment.sh > "logs/$tag.log" 2>&1 \
    && export SKIP_DATA=1 || echo "FAILED: $tag"
done
python -m scripts.collect_results
