# Hector — post-training experiments (SFT + RL)

All runs start from a **finished pretrained checkpoint** (no new pretraining) and only change the post-training.
Cluster paths: code in `/scratch/hmir/ML_project2` (branch `test-leo`), data/checkpoints in `NANOCHAT_BASE_DIR`
(`/scratch/karlsson/nanochat_cache` for `d12_mathcode_v1`). Scores: validation suite, 638 problems, greedy decoding.

| ID | Starts from | What changes | SFT mixture / RL | mbpp | py_math | arith | gsm8k | **Final** | % of B |
|---|---|---|---|---|---|---|---|---|---|
| S0 | d12_mathcode_v1 | reference SFT (Karlsson) | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 2.2 | 34.0 | 7.0 | 4.8 | 11.99 | ~35 |
| S1 | d12_mathcode_v1 | TinyGSM 21K -> 200K | `gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1` | 2.2 | 52.0 | 8.0 | 8.2 | 17.59 | 36.38 |
| S2 | d12_mathcode_v1 | S1 + Magicoder | `...,tinygsm_big:1,smoltalk:1,magicoder:0.3` | 2.2 | 52.5 | 3.0 | 6.8 | 16.13 | 36.60 |
| S3 | d12_mathcode_v1 | S1 + MetaMathQA | `gsm8k:4,mbpp:8,tinygsm_big:1,metamathqa:0.1,smoltalk:1` | 3.3 | 50.5 | 5.5 | 15.0 | 18.57 | 36.53 |
| R1 | S1 | + RL math 1e7 | `--math-tokens=1e7 --code-tokens=0` | 1.1 | 53.5 | 33.0 | 16.3 | 25.98 | 36.74 |
| R2 | S1 | + RL math 3e7 | `--math-tokens=3e7 --code-tokens=0` | 0.0 | 58.5 | 33.0 | 21.1 | 28.15 | 37.50 |
| R3 | S1 | + RL math 1e7 + code 1e7 | `--math-tokens=1e7 --code-tokens=1e7` | 4.4 | 54.0 | 21.5 | 12.2 | 23.04 | 37.10 |
| R5 | S1 | + RL math 6e7 | `--math-tokens=6e7 --code-tokens=0` | 0.0 | **0.0** | 39.5 | 23.8 | 15.83 | 38.65 |
| **R4** | **S3** | **+ RL math 1e7** | `--math-tokens=1e7 --code-tokens=0` | 3.3 | 52.0 | **43.0** | 20.4 | **29.68** | 36.89 |
| R6 | S3 | + RL math 3e7 | `--math-tokens=3e7 --code-tokens=0` | 5.5 | **3.0** | 45.5 | 17.0 | 17.75 | ~37.6 |

## Findings
- **TinyGSM 200K in SFT**: python_math 34 -> 52 (TinyGSM solutions are `solution()` Python functions, the python_math format).
- **Magicoder** does not help mbpp and hurts arithmetic (longer answers) -> dropped.
- **MetaMathQA** (text step-by-step solutions) helps gsm8k (8 -> 15).
- **RL on math** is the biggest lever for its cost: arithmetic 8 -> 33, for 0.36% of B.
- **Too much RL collapses code**: python_math -> 0 at 6e7 tokens from S1, and already at 3e7 from S3
  (answers get shorter, the model stops writing Python). Math saturates.
- **RL on code** helps mbpp a little but hurts math.
- **Best recipe: SFT S3 + RL math 1e7 (R4) = 29.68** vs 11.99 for the same pretrained model, for ~2.8% of B.

## How to reproduce
Each experiment is one script (in this folder), launched on RCP with:
`runai submit ... -- bash /scratch/hmir/jobs/<script>.sh` (S1/S2 were launched with `runs/experiment.sh`, see commands below).

- S1: `SKIP_PRETRAIN=1 TAG=d12_mathcode_v1 SFT_TAG=hector_sft_tinygsmbig SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1" bash runs/experiment.sh`
  (after `python -m scripts.prepare_data --config configs/data/mathcode_v2.json --only tinygsm_big`)
- S2: same with `SFT_TAG=hector_sft_magicoder` and `,magicoder:0.3` (after building `--only magicoder`)
- R1/R2/R3/R5: `python -m scripts.chat_rl --model-tag=hector_sft_tinygsmbig --output-tag=<tag> --math-tokens=<..> --code-tokens=<..>` then `scripts.evaluate`
- S3+R4: `s3r4.sh` · R5: `r5.sh` · R6: `r6.sh`
- Recipe on any pretrained checkpoint: `bash recipe.sh <NANOCHAT_BASE_DIR> <base tag>` (SFT S3 + RL math 1e7 + eval + packaging)
