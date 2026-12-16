cd "$(dirname "$0")/.." || exit 1

bash runs/exp0_score_web.sh
bash runs/exp2_domain.sh
bash runs/exp3_eduweb.sh
bash runs/exp4_webq.sh
bash runs/exp5_edustrict.sh
bash runs/exp6_arith.sh
bash runs/exp8_packing.sh

MIXTURES=(
  configs/mixtures/exp7_abl_rawcode.json
  configs/mixtures/exp9_full_fm70.json
  configs/mixtures/exp10_grid_code.json
  configs/mixtures/exp11_grid_code40.json
  configs/mixtures/exp12_grid_math.json
  configs/mixtures/exp13_grid_math70.json
  configs/mixtures/exp14_grid_math80.json
  configs/mixtures/exp15_grid_rawweb.json
  configs/mixtures/exp16_mathcode_v1.json
)

for MIXTURE in "${MIXTURES[@]}"; do
  tag="d${DEPTH:-12}_$(basename "$MIXTURE" .json)"
  [ -f "results/$tag.json" ] && continue   # already done
  MIXTURE="$MIXTURE" TAG="$tag" bash runs/experiment.sh > "logs/$tag.log" 2>&1 \
    && export SKIP_DATA=1 || echo "FAILED: $tag"
done

python -m scripts.collect_results
