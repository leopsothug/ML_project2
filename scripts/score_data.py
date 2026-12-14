"""
Model-based data selection: score a catalog source's documents with an open-weight quality classifier, and turn
those scores into the keep-list that my_filters:edu_keep reads.

    # 1. sanity first: 2000 documents, nothing written, prints the histogram and example documents
    python -m scripts.score_data --source web_edu --max-docs 2000 --preview 10
    # 2. the real scoring pass (GPU, resumable: finished shards are skipped)
    python -m scripts.score_data --source web_edu
    # 3. choose thresholds and write keep-lists (CPU, seconds, no GPU and no transformers needed)
    python -m scripts.score_data --source web_edu --from-scores --target-tokens 1.9e9 --out-name web_edu --write
    python -m scripts.score_data --source web_edu --from-scores --threshold 3.0 --out-name web_edu_strict --write

Step 3 reads the stored scores instead of the model, so any number of thresholds costs one GPU pass. Pass
--from-scores with no threshold to just print the threshold/keep-rate/token table.

README section 8, rule 5: "your filters may score catalog documents with a model (your own, or an open-weight model
with a known parameter count) to decide what to keep. Declare 2 x active_params x tokens_scored as data_flops of
that source in your data config (declared, not counted in B). Closed models behind APIs may not be used."
So this script MEASURES the parameter count of whatever model it loads (never a number from memory) and writes the
resulting data_flops into a sidecar for the data config and the data card. The model only selects: it never
rewrites a document and never generates one (synthetic data is forbidden, prepare_data.py:check_catalog).

Why scoring is a separate pass from the filter at all: filters run per document in a single CPU process inside the
pipeline's build loop (nanochat/datapipe.py:313), so a GPU forward per document would be millions of unbatched
calls. Batching needs the documents up front, so the filter degenerates to a set-membership test.

Output under $NANOCHAT_BASE_DIR:
    scores/<source>/part_00000.bin ...   (key uint64, score float16, tokens uint32) per document
    scores/<source>/meta.json            model id, MEASURED active_params, tokens scored, data_flops, histogram
    keeplists/<out-name>.npy             sorted unique uint64 keys, what my_filters:edu_keep probes
    keeplists/<out-name>.json            threshold, keep rate, kept tokens, sha256 of the .npy

The key is nanochat/datapipe.py:doc_key truncated to 8 bytes -- the pipeline's own document identity -- so the keys
cannot drift from the ones dedup and my_filters see.
"""

import os
import glob
import json
import time
import hashlib
import argparse

import numpy as np
import torch

from nanochat.common import get_base_dir
from scripts.prepare_data import pretrain_parts
from my_filters import key_u64

# (key, score, tokens) per document: 14 bytes. tokens is the source's own token_count when it has one.
RECORD = np.dtype([("key", "<u8"), ("score", "<f2"), ("tokens", "<u4")])
DEFAULT_MODEL = "HuggingFaceFW/fineweb-edu-classifier"   # 0-5 educational quality, the model FineWeb-Edu was built with
CHARS_PER_TOKEN = 4.3   # only used for sources that do not ship a token_count


def load_scorer(model_id, device, dtype):
    """Load an open-weight sequence classifier and MEASURE its parameter count (never quote one from memory)."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model = model.to(device=device, dtype=dtype).eval()
    active_params = sum(p.numel() for p in model.parameters())
    print(f"model {model_id}: {active_params:,} parameters, {model.config.num_labels} label(s), dtype {dtype}")
    return tokenizer, model, active_params

@torch.no_grad()
def score_texts(tokenizer, model, texts, device, max_length):
    """Return (scores float32 [B], tokens_scored int) for a batch of documents."""
    batch = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    logits = model(**batch).logits.float()
    if logits.shape[-1] == 1:
        scores = logits.squeeze(-1)                     # regression head (fineweb-edu-classifier)
    else:                                               # classification head: expected label value
        index = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
        scores = (logits.softmax(-1) * index).sum(-1)
    return scores.cpu().numpy().astype(np.float32), int(batch["attention_mask"].sum())


def histogram(scores):
    edges = np.arange(-1.0, 6.5, 0.5)
    counts, _ = np.histogram(scores, bins=edges)
    return {f"[{edges[i]:.1f},{edges[i + 1]:.1f})": int(counts[i]) for i in range(len(counts)) if counts[i]}


def load_scores(source):
    scores_dir = os.path.join(get_base_dir(), "scores", source)
    paths = sorted(glob.glob(os.path.join(scores_dir, "part_*.bin")))
    assert paths, f"No scores in {scores_dir}. Run: python -m scripts.score_data --source {source}"
    records = np.concatenate([np.fromfile(p, dtype=RECORD) for p in paths])
    meta_path = os.path.join(scores_dir, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    # The same document can appear in several shards; the pipeline dedups within a source, so the keep-list holds
    # unique keys. Keep the first occurrence of each key (np.unique sorts, which is what the filter needs anyway).
    _, first = np.unique(records["key"], return_index=True)
    unique = records[np.sort(first)]
    print(f"{len(paths)} shard file(s): {len(records):,} scored documents, {len(unique):,} unique keys")
    return unique, meta


def threshold_table(records, grid):
    total_docs, total_tokens = len(records), int(records["tokens"].sum())
    rows = []
    for t in grid:
        kept = records["score"] >= t
        n = int(kept.sum())
        tok = int(records["tokens"][kept].sum())
        rows.append({"threshold": float(t), "docs": n, "keep_rate": n / max(1, total_docs),
                     "tokens": tok, "token_rate": tok / max(1, total_tokens)})
    return rows, total_docs, total_tokens


def write_keeplist(records, threshold, out_name, meta, total_docs, total_tokens):
    """Write the sorted uint64 keys my_filters:edu_keep probes, plus a sidecar recording how they were chosen."""
    kept = records["score"] >= threshold
    keys = np.sort(records["key"][kept]).astype(np.uint64)
    kept_tokens = int(records["tokens"][kept].sum())
    keep_rate = len(keys) / max(1, total_docs)
    out_dir = os.path.join(get_base_dir(), "keeplists")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{out_name}.npy")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, keys)   # pass a FILE OBJECT: np.save(path, ...) appends '.npy' to a name that lacks it,
    os.replace(tmp, path)  # which would write <name>.npy.tmp.npy and make this rename fail
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    with open(os.path.join(out_dir, f"{out_name}.json"), "w", encoding="utf-8") as f:
        json.dump({"out_name": out_name, "threshold": threshold, "documents": int(len(keys)),
                   "keep_rate": keep_rate, "tokens": kept_tokens, "scored_documents": total_docs,
                   "scored_tokens_total": total_tokens, "sha256": digest, "scoring": meta}, f, indent=2)
    print(f"Wrote {path} ({len(keys):,} documents, {100 * keep_rate:.1f}%, {kept_tokens:,} tokens) and its sidecar")

    # The line to paste into the data config. Emitted as real JSON so it cannot be malformed, and carrying the
    # keep-list's sha256: the spec is hashed into the source fingerprint (nanochat/datapipe.py:379), so a new
    # keep-list then forces a rebuild instead of silently reusing data selected by the old threshold.
    spec = meta.get("spec", {})
    entry = {out_name: {
        "registry": spec.get("registry", "fineweb"),
        "num_shards": spec.get("num_shards", 6),
        "filter": "my_filters:edu_keep" if out_name == "web_edu" else "my_filters:edu_keep_strict",
        "data_flops": float(f"{meta.get('data_flops', 0.0):.4e}"),
        "notes": (f"{meta.get('model', '?')} score >= {threshold}, kept {100 * keep_rate:.1f}% of "
                  f"{total_docs:,} scored documents ({kept_tokens:,} tokens), keep-list sha256 {digest[:16]}"),
    }}
    print("\nPaste into configs/data/ours.json, replacing that source's PLACEHOLDER entry:")
    print(json.dumps(entry, indent=2))


def run_scoring(args):
    """Phase 1 (GPU): score every document of the source with the classifier. Returns True if scores were written."""
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    assert args.source in config.get("pretrain", {}), (
        f"'{args.source}' is not a pretrain source of {args.config} (have: {sorted(config.get('pretrain', {}))})")
    spec = dict(config["pretrain"][args.source])
    if args.num_shards > 0:
        spec["num_shards"] = args.num_shards
    for key in ("filter", "data_flops", "notes"):
        spec.pop(key, None)   # we are producing the filter's input, so do not apply it

    device_type = args.device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_type)
    dtype = torch.bfloat16 if device_type == "cuda" else torch.float32
    tokenizer, model, active_params = load_scorer(args.model, device, dtype)

    out_dir = os.path.join(get_base_dir(), "scores", args.source)
    os.makedirs(out_dir, exist_ok=True)
    print(f"source '{args.source}' spec {spec} -> {out_dir}")
    parts, to_doc = pretrain_parts(args.source, spec, args.num_workers)
    print(f"{len(parts)} shard(s) to score")

    writing = args.preview == 0 and args.max_docs < 0
    total_docs, total_tokens_scored, all_scores, examples = 0, 0, [], []
    t0 = time.time()

    for part_idx, (info, read) in enumerate(parts):
        part_path = os.path.join(out_dir, f"part_{part_idx:05d}.bin")
        if writing and os.path.exists(part_path):
            done = np.fromfile(part_path, dtype=RECORD)
            all_scores.append(done["score"].astype(np.float32))
            total_docs += len(done)
            print(f"[shard {part_idx}] already scored ({len(done):,} documents), skipping")
            continue
        records, batch_texts, batch_meta = [], [], []

        def flush():
            nonlocal total_tokens_scored
            if not batch_texts:
                return
            scores, tokens_scored = score_texts(tokenizer, model, batch_texts, device, args.max_length)
            total_tokens_scored += tokens_scored
            for (key, ntok, text), score in zip(batch_meta, scores):
                records.append((key, np.float16(score), ntok))
                if args.preview:
                    examples.append((float(score), text[:400]))
            batch_texts.clear()
            batch_meta.clear()

        for record in read():
            doc = to_doc(record)
            if doc is None or not str(doc).strip():
                continue
            text = str(doc)
            ntok = record.get("token_count") or int(len(text) / CHARS_PER_TOKEN)
            batch_texts.append(text)
            batch_meta.append((key_u64(doc), int(ntok), text))
            if len(batch_texts) >= args.batch_size:
                flush()
                total_docs += args.batch_size
                if total_docs % (args.batch_size * 50) == 0:
                    rate = total_docs / max(1e-9, time.time() - t0)
                    print(f"[shard {part_idx}] {total_docs:,} documents | {rate:.0f} docs/s | "
                          f"{total_tokens_scored:,} tokens scored")
            if 0 < args.max_docs <= total_docs:
                break
        flush()

        array = np.array(records, dtype=RECORD)
        all_scores.append(array["score"].astype(np.float32))
        if writing:
            tmp = part_path + ".tmp"
            array.tofile(tmp)
            os.replace(tmp, part_path)   # atomic: a crash never leaves a half-written shard behind
            print(f"[shard {part_idx}] wrote {len(array):,} documents to {part_path}")
        if 0 < args.max_docs <= total_docs:
            break

    scores = np.concatenate(all_scores) if all_scores else np.zeros(0, dtype=np.float32)
    data_flops = 2.0 * active_params * total_tokens_scored
    print(f"\nscored {len(scores):,} documents, {total_tokens_scored:,} tokens, in {time.time() - t0:.0f}s")
    print(f"score mean {scores.mean():.3f}  std {scores.std():.3f}  min {scores.min():.2f}  max {scores.max():.2f}")
    print("histogram:", json.dumps(histogram(scores), indent=2))
    print(f"data_flops = 2 x {active_params:,} params x {total_tokens_scored:,} tokens = {data_flops:.3e}")
    if scores.std() < 1e-3:
        print("!!! the scores are nearly constant: the model or its head is probably not what this script assumes")

    if args.preview:
        examples.sort()
        print(f"\n===== {args.preview} LOWEST scoring documents =====")
        for score, text in examples[:args.preview]:
            print(f"--- {score:.2f} ---\n{text}\n")
        print(f"===== {args.preview} HIGHEST scoring documents =====")
        for score, text in examples[-args.preview:]:
            print(f"--- {score:.2f} ---\n{text}\n")

    if writing:
        meta = {"source": args.source, "spec": spec, "model": args.model, "active_params": active_params,
                "num_labels": int(model.config.num_labels), "max_length": args.max_length,
                "num_documents": int(len(scores)), "tokens_scored": total_tokens_scored,
                "data_flops": data_flops, "score_histogram": histogram(scores),
                "score_mean": float(scores.mean()), "score_std": float(scores.std())}
        meta_path = os.path.join(out_dir, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Wrote {meta_path}")
    else:
        print("\n(preview/--max-docs run: nothing written)")
    return writing


def run_keeplist(args):
    """Phase 2 (CPU): read the stored scores, show the trade-off, optionally write a keep-list. No model loaded."""
    records, meta = load_scores(args.source)
    grid = np.arange(0.0, 5.01, 0.25)
    rows, total_docs, total_tokens = threshold_table(records, grid)

    print(f"\n{'score >=':>9} {'documents':>12} {'keep %':>8} {'tokens':>15} {'tokens %':>9}")
    print("-" * 58)
    for r in rows:
        print(f"{r['threshold']:9.2f} {r['docs']:12,} {100 * r['keep_rate']:7.1f}% {r['tokens']:15,} "
              f"{100 * r['token_rate']:8.1f}%")
    print(f"{'total':>9} {total_docs:12,} {'100.0%':>8} {total_tokens:15,} {'100.0%':>9}")

    threshold = args.threshold
    if args.target_tokens is not None:
        assert threshold is None, "pass --threshold or --target-tokens, not both"
        feasible = [r for r in rows if r["tokens"] >= args.target_tokens]
        assert feasible, (f"even threshold 0 yields only {total_tokens:,} tokens < target {args.target_tokens:,.0f}. "
                          f"Score more shards (--num-shards) or lower the target.")
        threshold = max(feasible, key=lambda r: r["threshold"])["threshold"]
        print(f"\n--target-tokens {args.target_tokens:,.0f} -> highest threshold that still clears it: {threshold}")
    if threshold is None:
        print("\n(no --threshold or --target-tokens: table only)")
        return
    if not args.write:
        kept = records["score"] >= threshold
        print(f"\nthreshold {threshold}: {int(kept.sum()):,} documents, "
              f"{int(records['tokens'][kept].sum()):,} tokens. (dry run: pass --write to create the keep-list)")
        return
    write_keeplist(records, threshold, args.out_name or args.source, meta, total_docs, total_tokens)


def main():
    parser = argparse.ArgumentParser(description="Score a source with a quality classifier, and build keep-lists")
    parser.add_argument("--source", type=str, required=True, help="source name in the data config, e.g. web_edu")
    parser.add_argument("--config", type=str, default="configs/data/ours.json", help="data config declaring it")
    # phase 1: scoring (GPU)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="open-weight HF sequence classifier")
    parser.add_argument("--num-shards", type=int, default=-1, help="override the config's num_shards (-1 = use it)")
    parser.add_argument("--batch-size", type=int, default=64, help="documents per forward pass")
    parser.add_argument("--max-length", type=int, default=512, help="tokens scored per document")
    parser.add_argument("--max-docs", type=int, default=-1, help="stop after this many documents (-1 = all)")
    parser.add_argument("--preview", type=int, default=0, help="print N best and N worst documents, write nothing")
    parser.add_argument("--num-workers", type=int, default=8, help="parallel shard downloads")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu (empty = autodetect)")
    # phase 2: thresholding (CPU, reads the stored scores -- no model is loaded, so no GPU and no transformers)
    parser.add_argument("--from-scores", action="store_true", help="skip scoring; use the scores already on disk")
    parser.add_argument("--threshold", type=float, default=None, help="keep documents scoring >= this")
    parser.add_argument("--target-tokens", type=float, default=None,
                        help="instead pick the highest threshold whose kept documents hold this many tokens")
    parser.add_argument("--out-name", type=str, default=None, help="keep-list name (default: --source)")
    parser.add_argument("--write", action="store_true", help="actually write the keep-list")
    args = parser.parse_args()

    wants_keeplist = args.from_scores or args.threshold is not None or args.target_tokens is not None
    if not args.from_scores:
        wrote_scores = run_scoring(args)
        if wants_keeplist and not wrote_scores:
            print("\n(preview run: not building a keep-list from a partial scoring pass)")
            return
    if wants_keeplist:
        run_keeplist(args)


if __name__ == "__main__":
    main()
