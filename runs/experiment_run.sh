cd "$(dirname "$0")/.." || exit 1


bash runs/exp2_domain.sh
bash runs/exp3_eduweb.sh
bash runs/exp4_webq.sh
bash runs/exp5_edustrict.sh
bash runs/exp6_arith.sh
bash runs/exp8_packing.sh

python -m scripts.collect_results
