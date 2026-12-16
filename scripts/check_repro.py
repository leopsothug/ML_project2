"""
Reproducibility check: does a rebuild match the ORIGINAL model, source by source?

The pipeline fingerprints every data source from its spec (notes included) AND the documents it kept, and every
checkpoint records the fingerprints it was trained on in its compute ledger. So a rebuild is faithful iff:
  - every spec in the data config equals the spec of the original source,
  - every rebuilt source has the fingerprint recorded in the original model's ledger,
  - the tokenizer files are identical,
  - the rebuilt model went through the same stages (steps, mixtures, RL tokens, % of the budget).

  # 0) find the tag of the original model (lists the checkpoints of a base dir, with their % of the budget)
  python -m scripts.check_repro --ref $ORIG --list
  # 1) BEFORE rebuilding (seconds): do our committed specs match the original sources?
  python -m scripts.check_repro --ref $ORIG --ckpt rl:<tag>
  # 2) after the data build (DATA_ONLY=1 bash runs/experiment.sh): same fingerprints, same tokenizer?
  python -m scripts.check_repro --ref $ORIG --ckpt rl:<tag> --new $REPRO
  # 3) after the full rebuild: also compare the two models' compute ledgers
  python -m scripts.check_repro --ref $ORIG --ckpt rl:<tag> --new $REPRO --new-ckpt rl:d12_final_rl
(ORIG: the NANOCHAT_BASE_DIR the original model was trained in; REPRO: a fresh one for the rebuild)

Read-only, standard library only (no torch, no venv needed). Exit code 1 if anything differs.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys

BUDGET = 3e18  # B, as in nanochat/compute.py (TOTAL_BUDGET_FLOPS)
CKPT_DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def canon(spec):
    """The exact JSON the pipeline hashes (key order does not matter, 0 vs 0.0 does)."""
    return json.dumps(spec, sort_keys=True)


def manifest(base, kind, name):
    path = os.path.join(base, "data", name) if kind == "pretrain" else os.path.join(base, "data", kind, name)
    path = os.path.join(path, "manifest.json")
    try:
        return load_json(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        print(f"  !! cannot read {path}: {e}")
        return None


def step_of(path):
    return int(re.findall(r"(\d+)", os.path.basename(path))[-1])


def resolve_meta(base, ckpt):
    """'rl:TAG' / 'sft:TAG' / 'base:TAG' (under base), a checkpoint directory or a meta_*.json -> latest meta path."""
    path = ckpt
    if not os.path.exists(path) and ":" in ckpt:
        kind, _, tag = ckpt.partition(":")
        assert kind in CKPT_DIRS, f"--ckpt: expected base:TAG, sft:TAG or rl:TAG, got {ckpt}"
        path = os.path.join(base, CKPT_DIRS[kind], tag)
    if os.path.isfile(path):
        return path
    metas = glob.glob(os.path.join(path, "meta_*.json"))
    assert metas, f"no checkpoint metadata (meta_*.json) in {path}"
    return max(metas, key=step_of)


def ledger_of(meta_path):
    meta = load_json(meta_path)
    ledger = meta.get("compute_ledger") or {"stages": [], "train_flops": 0.0}
    fps = {}  # (kind, name) -> fingerprint the model was trained on
    for st in ledger["stages"]:
        for kind, names in (st.get("data") or {}).items():
            for name, fp in names.items():
                fps[(kind, name)] = fp
    return ledger, fps


def describe(st):
    out = [f"{st['stage']:<10}", f"tag={st.get('model_tag')}", f"step={st.get('step')}",
           f"{100 * float(st['flops']) / BUDGET:6.2f}% of B"]
    if st.get("tokens") is not None:
        out.append(f"tokens={float(st['tokens']):.3e}")
    if st.get("mixture") is not None:
        mix = st["mixture"]
        out.append("mixture=" + (", ".join(f"{k}={v:.3f}" for k, v in mix.items()) if isinstance(mix, dict) else str(mix)))
    if st["stage"] == "rl":
        out.append(f"math_tokens={st.get('math_tokens')} code_tokens={st.get('code_tokens')}")
    return "  ".join(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_checkpoints(base):
    print(f"== checkpoints in {base}")
    for kind, sub in CKPT_DIRS.items():
        root = os.path.join(base, sub)
        if not os.path.isdir(root):
            continue
        for tag in sorted(os.listdir(root)):
            metas = glob.glob(os.path.join(root, tag, "meta_*.json"))
            if not metas:
                continue
            last = max(metas, key=step_of)
            try:
                ledger, _ = ledger_of(last)
                when = ledger["stages"][-1].get("finished_at", "?") if ledger["stages"] else "?"
                pct = 100 * float(ledger["train_flops"]) / BUDGET
                print(f"  {kind}:{tag:<40} step {step_of(last):>6}  {pct:6.2f}% of B  finished {when}")
            except Exception as e:  # a half-written checkpoint must not stop the listing
                print(f"  {kind}:{tag:<40} step {step_of(last):>6}  (unreadable: {e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="NANOCHAT_BASE_DIR the original model was trained in")
    ap.add_argument("--config", default="configs/data/final.json", help="data config of the rebuild")
    ap.add_argument("--ckpt", default=None, help="original final model: rl:TAG, sft:TAG, base:TAG (under --ref) or a path")
    ap.add_argument("--new", default=None, help="NANOCHAT_BASE_DIR of the rebuild")
    ap.add_argument("--new-ckpt", default=None, help="rebuilt final model: rl:TAG ... (under --new) or a path")
    ap.add_argument("--list", action="store_true", help="list the checkpoints of --ref and exit")
    args = ap.parse_args()

    if args.list:
        list_checkpoints(args.ref)
        return 0

    problems = []
    config = load_json(args.config)
    ledger_fps = {}
    if args.ckpt:
        meta_path = resolve_meta(args.ref, args.ckpt)
        ledger, ledger_fps = ledger_of(meta_path)
        print(f"== original model: {meta_path}  ({100 * float(ledger['train_flops']) / BUDGET:.2f}% of B)")
        for st in ledger["stages"]:
            print("  " + describe(st))

    # ---- data sources of the config ----
    print(f"\n== data sources of {args.config}")
    print(f"  {'kind':<8} {'source':<14} {'spec=ref':<9} {'ref fp':<13} {'ledger':<8} {'new fp':<13} {'new=orig':<9} train docs ref / new")
    seen = set()
    for kind in ("pretrain", "sft"):
        for name, spec in (config.get(kind) or {}).items():
            seen.add((kind, name))
            ref = manifest(args.ref, kind, name)
            new = manifest(args.new, kind, name) if args.new else None
            ref_fp = ref["fingerprint"] if ref else None
            led_fp = ledger_fps.get((kind, name))
            target = led_fp or ref_fp  # the fingerprint a rebuild must reproduce (None: a source the original never had)
            if ref is None:
                # not in the original base dir: a NEW source (fine), unless the original model was trained on it
                spec_col = "NEW" if led_fp is None else "MISSING"
            else:
                spec_col = "OK" if canon(ref["spec"]) == canon(spec) else "DIFF"
            led = "-" if (led_fp is None or ref is None) else ("OK" if led_fp == ref_fp else "DIFF")
            if not args.new:
                new_status = "-"
            elif target is None:
                new_status = "built" if new is not None else "not built"
            else:
                new_status = "not built" if new is None else ("OK" if new["fingerprint"] == target else "DIFF")
            counts = f"{ref['counts']['train']:,}" if ref else "-"
            counts += f" / {new['counts']['train']:,}" if new else ""
            print(f"  {kind:<8} {name:<14} {spec_col:<9} "
                  f"{(ref_fp or '-')[:12]:<13} {led:<8} {(new['fingerprint'][:12] if new else '-'):<13} {new_status:<9} {counts}")
            if spec_col == "MISSING":
                problems.append(f"{kind}/{name}: the original model was trained on it, but --ref has no manifest (cannot compare)")
            elif spec_col == "DIFF":
                problems.append(f"{kind}/{name}: spec differs from the original\n      config:   {canon(spec)}\n      original: {canon(ref['spec'])}")
            if led == "DIFF":
                problems.append(f"{kind}/{name}: the --ref source was REBUILT after the model was trained (manifest {ref_fp[:12]} != ledger {led_fp[:12]})")
            if target is not None and new_status in ("DIFF", "not built"):
                problems.append(f"{kind}/{name}: rebuilt source {new_status} (expected fingerprint {(target or '?')[:12]})")
            if ref and new and new_status == "DIFF":
                problems[-1] += f"\n      counts original {ref['counts']}\n      counts rebuild  {new['counts']}"

    for (kind, name), fp in sorted(ledger_fps.items()):
        if kind != "rl" and (kind, name) not in seen:
            problems.append(f"{kind}/{name}: the original model was trained on it, but {args.config} does not build it")

    # ---- RL problems (built by prepare_data --rl, fixed by the course) ----
    rl_names = sorted({name for (kind, name) in ledger_fps if kind == "rl"} |
                      {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(args.ref, "data", "rl", "*", "manifest.json"))})
    if rl_names:
        print("\n== RL problems")
        for name in rl_names:
            ref = manifest(args.ref, "rl", name)
            new = manifest(args.new, "rl", name) if args.new else None
            target = ledger_fps.get(("rl", name)) or (ref["fingerprint"] if ref else None)
            status = "-" if not args.new else ("not built" if new is None else ("OK" if new["fingerprint"] == target else "DIFF"))
            print(f"  rl       {name:<14} orig {(target or '-')[:12]:<13} new {(new['fingerprint'][:12] if new else '-'):<13} {status}")
            if status == "DIFF":
                problems.append(f"rl/{name}: rebuilt RL problems differ from the original")

    # ---- tokenizer ----
    if args.new:
        print("\n== tokenizer")
        ref_dir, new_dir = os.path.join(args.ref, "tokenizer"), os.path.join(args.new, "tokenizer")
        files = sorted(set(os.listdir(ref_dir) if os.path.isdir(ref_dir) else []) | set(os.listdir(new_dir) if os.path.isdir(new_dir) else []))
        if not files:
            print("  (no tokenizer yet)")
        for f in files:
            a, b = os.path.join(ref_dir, f), os.path.join(new_dir, f)
            ha = sha256(a)[:12] if os.path.isfile(a) else "-"
            hb = sha256(b)[:12] if os.path.isfile(b) else "-"
            print(f"  {f:<22} orig {ha:<13} new {hb:<13} {'OK' if ha == hb else 'DIFF'}")
            if ha != hb:
                problems.append(f"tokenizer/{f}: differs from the original")

    # ---- rebuilt model ----
    if args.new_ckpt:
        assert args.new, "--new-ckpt needs --new"
        meta_path = resolve_meta(args.new, args.new_ckpt)
        ledger, fps = ledger_of(meta_path)
        print(f"\n== rebuilt model: {meta_path}  ({100 * float(ledger['train_flops']) / BUDGET:.2f}% of B)")
        for st in ledger["stages"]:
            print("  " + describe(st))
        for key, fp in sorted(fps.items()):
            if ledger_fps and ledger_fps.get(key) != fp:
                problems.append(f"{key[0]}/{key[1]}: the rebuilt model was trained on {fp[:12]}, the original on {(ledger_fps.get(key) or 'nothing')[:12]}")

    print()
    if problems:
        print(f"!! {len(problems)} problem(s):")
        for p in problems:
            print("  - " + p)
        return 1
    print("ALL OK: specs" + (", data fingerprints and tokenizer" if args.new else "") + " match the original")
    return 0


if __name__ == "__main__":
    sys.exit(main())
