"""
Summarize every data source built in $NANOCHAT_BASE_DIR, from its manifest: documents read, removed by our
filter, duplicates, contaminated (overlap with the evaluation suites), kept (train / val) and training characters.
Used for the data and decontamination tables of the report.

    python -m scripts.data_report               # table + 2 contaminated examples per source
    python -m scripts.data_report --examples 0  # table only
"""
import os
import glob
import json
import argparse

parser = argparse.ArgumentParser(description="Summarize the manifests of all built data sources")
parser.add_argument("--examples", type=int, default=2, help="contaminated examples to print per source")
args = parser.parse_args()

base_dir = os.environ.get("NANOCHAT_BASE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "nanochat")
manifests = []
for path in sorted(glob.glob(os.path.join(base_dir, "data", "**", "manifest.json"), recursive=True)):
    with open(path, encoding="utf-8") as f:
        manifests.append(json.load(f))

print(f"{'kind':8s} {'source':16s} {'read':>10s} {'filtered':>10s} {'duplicates':>10s} {'contam.':>7s} "
      f"{'train':>10s} {'val':>6s} {'train chars':>12s}")
for m in manifests:
    c = m["counts"]
    print(f"{m['kind']:8s} {m['name']:16s} {c.get('raw', 0):>10,} {c.get('filtered', 0):>10,} {c.get('duplicates', 0):>10,} "
          f"{c.get('contaminated', 0):>7,} {c.get('train', 0):>10,} {c.get('val', 0):>6,} {m.get('train_chars', 0) / 1e6:>11.1f}M")

if args.examples > 0:
    print("\nContaminated examples (evaluation items matched, then the start of the removed document):")
    for m in manifests:
        for ex in m.get("decontamination", {}).get("examples", [])[:args.examples]:
            print(f"  [{m['name']}] {ex.get('eval_items')} :: {ex.get('text', '')[:120]!r}")