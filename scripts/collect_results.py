"""
Collect the JSON files written by `scripts/evaluate.py --output` into one table: the ablation table of the report.

    python -m scripts.collect_results                                  # every results/*.json, by final score
    python -m scripts.collect_results --glob "results/a*.json" --sort name
    python -m scripts.collect_results --csv results/table.csv

Reads only what evaluate.py writes ({"model", "config", "suite", "summary", "budget"}), so it never needs a GPU and
can run on a laptop while a sweep is still going.
"""

import os
import csv
import json
import glob as globlib
import argparse

SUBSETS = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    summary, budget = blob.get("summary", {}), blob.get("budget", {})
    subsets = summary.get("subsets", {})
    tokens = summary.get("inference_tokens_per_problem", {})
    return {
        "name": os.path.splitext(os.path.basename(path))[0],
        "model": blob.get("model", "?"),
        **{s: 100 * subsets[s]["accuracy"] if s in subsets else None for s in SUBSETS},
        "math": 100 * summary["families"]["math"] if "math" in summary.get("families", {}) else None,
        "code": 100 * summary["families"]["code"] if "code" in summary.get("families", {}) else None,
        "final": 100 * summary["final_score"] if "final_score" in summary else None,
        "n": summary.get("num_problems"),
        "pct_B": 100 * budget["fraction_of_budget"] if "fraction_of_budget" in budget else None,
        "gen_tokens": tokens.get("mean"),
        "within_budget": budget.get("within_budget"),
    }


def fmt(value, width, nd=2):
    if value is None:
        return " " * (width - 1) + "-"
    return f"{value:{width}.{nd}f}" if isinstance(value, float) else f"{value:>{width}}"


def main():
    parser = argparse.ArgumentParser(description="Tabulate evaluate.py result files")
    parser.add_argument("--glob", type=str, default="results/*.json", help="which result files to read")
    parser.add_argument("--sort", type=str, default="final", choices=["final", "name", "pct_B"], help="sort key")
    parser.add_argument("--csv", type=str, default=None, help="also write the table as CSV")
    args = parser.parse_args()

    paths = sorted(globlib.glob(args.glob))
    if not paths:
        raise SystemExit(f"No result files matched {args.glob!r}. Run scripts.evaluate with --output first.")
    rows = []
    for path in paths:
        try:
            rows.append(load(path))
        except (json.JSONDecodeError, KeyError) as e:
            print(f"! skipping {path}: {type(e).__name__}: {e}")
    if args.sort == "name":
        rows.sort(key=lambda r: r["name"])
    else:
        rows.sort(key=lambda r: (r[args.sort] is None, -(r[args.sort] or 0)))

    width = max(len(r["name"]) for r in rows) + 1
    header = (f"| {'run':<{width}} | arith | gsm8k | pymath |  mbpp |  math |  code | FINAL | % of B | tok/prob |")
    print(header)
    print("|" + "-" * (width + 2) + "|-------|-------|--------|-------|-------|-------|-------|--------|----------|")
    for r in rows:
        flag = "" if r["within_budget"] in (True, None) else "  <-- OVER BUDGET"
        print(f"| {r['name']:<{width}} |{fmt(r[SUBSETS[0]], 6, 1)} |{fmt(r[SUBSETS[1]], 6, 1)} |"
              f"{fmt(r[SUBSETS[2]], 7, 1)} |{fmt(r[SUBSETS[3]], 6, 1)} |{fmt(r['math'], 6, 2)} |"
              f"{fmt(r['code'], 6, 2)} |{fmt(r['final'], 6, 2)} |{fmt(r['pct_B'], 7, 1)} |"
              f"{fmt(r['gen_tokens'], 9, 0)} |{flag}")
    print("\nSubset standard error is up to 3.5 points (about 1.5 on a family score): treat gaps under ~4 points on a"
          "\nsubset as noise and re-run with another seed before deciding.")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
