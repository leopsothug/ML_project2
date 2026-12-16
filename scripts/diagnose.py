"""
Per-subset error analysis: why the model gets problems wrong, not just how often.

    python -m scripts.diagnose --model sft:a2_d6 --output results/a2_diag.json --save-raw results/a2_raw.jsonl
    python -m scripts.diagnose --model sft:a2_d6 --subsets arithmetic --max-problems 200

Why this exists instead of `evaluate.py --save-outputs`: the official solver post-processes before anything is
saved. For math it returns "#### <answer>" (solvers/default.py:aggregate_math) and for code only the extracted
program, so the RAW generation -- and with it every calculator call the model made -- is gone by the time the
records are written. The headline hypothesis of this project (that the `arithmetic` subset is bottlenecked by
whether the model fires the calculator tool on a short prompt, not by its arithmetic ability) can only be measured
on raw text.

This script reproduces the official inference exactly -- same prompts (MeteredLM.render_chat), same greedy decoding
with max 512 new tokens, same per-problem seeds (item_seed) -- and keeps the raw completions. Its `accuracy` column
should therefore match scripts/evaluate.py on the same checkpoint; if it does not, trust evaluate.py and treat this
script as broken. It never modifies a fixed file, and inference is not charged against B.

Reported per subset:
    accuracy        correctness via tasks/eval_suite.py:score_item (the official scorer)
    calc_rate       fraction of answers containing a <|python_start|> ... <|python_end|> calculator call
    calc_valid      fraction whose FIRST call is one nanochat/engine.py:use_calculator would actually evaluate
    calc_answered   fraction where the engine fed a result back (an <|output_start|> block appears)
    truncated       fraction that hit the 512-token cap (a cut-off answer usually scores 0)
    no_program      code only: fraction with no extractable Python
    mean_tokens     mean generated tokens (the baseline averages 307: rambling costs accuracy and eval time)
"""

import os
import re
import json
import argparse
from collections import defaultdict

import torch

from nanochat.common import compute_init, compute_cleanup, print0, get_dist_info, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, item_seed
from tasks.eval_suite import load_suite, score_item, extract_program, extract_math_answer

MAX_NEW_TOKENS = 512          # the official configuration (scripts/evaluate.py:OFFICIAL_CONFIG)
TEMPERATURE, TOP_K = 0.0, 50

CALL_RE = re.compile(r"<\|python_start\|>(.*?)<\|python_end\|>", re.DOTALL)
# mirrors the pure-arithmetic branch of nanochat/engine.py:use_calculator (that function is Unix-only at import of
# signal.SIGALRM time on some platforms, and calling it here would be a side effect, so the rule is restated)
CALC_CHARS = set("0123456789*+-/.() ")


def calculator_expression_is_valid(expr):
    expr = expr.replace(",", "")
    return bool(expr.strip()) and all(c in CALC_CHARS for c in expr) and "**" not in expr


def analyse(item, text, num_tokens):
    calls = CALL_RE.findall(text)
    correct, extracted = score_item(item, text)
    row = {
        "id": item["id"], "family": item["family"], "subset": item["subset"],
        "correct": bool(correct), "extracted": extracted if item["family"] == "math" else None,
        "tokens": num_tokens, "truncated": num_tokens >= MAX_NEW_TOKENS,
        "calls": len(calls),
        "calc_valid": bool(calls) and calculator_expression_is_valid(calls[0]),
        "calc_answered": "<|output_start|>" in text,
        "no_program": item["family"] == "code" and not extract_program(text).strip(),
        "math_answer": extract_math_answer(text) if item["family"] == "math" else None,
    }
    return row


def summarize(rows):
    by_subset = defaultdict(list)
    for r in rows:
        by_subset[f"{r['family']}/{r['subset']}"].append(r)
    out = {}
    for key, rs in sorted(by_subset.items()):
        n = len(rs)
        mean = lambda f: sum(1 for r in rs if f(r)) / n
        out[key] = {
            "n": n,
            "accuracy": mean(lambda r: r["correct"]),
            "calc_rate": mean(lambda r: r["calls"] > 0),
            "calc_valid": mean(lambda r: r["calc_valid"]),
            "calc_answered": mean(lambda r: r["calc_answered"]),
            "truncated": mean(lambda r: r["truncated"]),
            "no_program": mean(lambda r: r["no_program"]),
            "mean_tokens": sum(r["tokens"] for r in rs) / n,
        }
    return out


def format_summary(summary):
    head = (f"{'subset':>20s} {'n':>5s} {'acc%':>7s} {'calc%':>7s} {'valid%':>7s} {'answd%':>7s} "
            f"{'trunc%':>7s} {'noprog%':>8s} {'tokens':>7s}")
    lines = [head, "-" * len(head)]
    for key, s in summary.items():
        lines.append(f"{key:>20s} {s['n']:5d} {100 * s['accuracy']:7.2f} {100 * s['calc_rate']:7.1f} "
                     f"{100 * s['calc_valid']:7.1f} {100 * s['calc_answered']:7.1f} {100 * s['truncated']:7.1f} "
                     f"{100 * s['no_program']:8.1f} {s['mean_tokens']:7.0f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Per-subset error analysis on raw generations")
    parser.add_argument("--model", type=str, required=True, help="base:<tag>[:<step>], sft:<tag>[:<step>], or a checkpoint dir")
    parser.add_argument("--suite", type=str, default="data/val", help="evaluation suite directory")
    parser.add_argument("--subsets", type=str, default=None, help="comma-separated subsets to keep (default: all)")
    parser.add_argument("--max-problems", type=int, default=-1, help="cap the number of problems (-1 = all)")
    parser.add_argument("--batch-size", type=int, default=256, help="problems generated together (speed only)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--output", type=str, default=None, help="write the per-subset summary as JSON")
    parser.add_argument("--save-raw", type=str, default=None, help="write every raw completion as JSONL")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, ddp_world_size, device = compute_init(device_type)
    model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
    lm = MeteredLM(model, tokenizer)

    items = load_suite(args.suite)
    if args.subsets:
        keep = {s.strip() for s in args.subsets.split(",")}
        items = [it for it in items if it["subset"] in keep]
        assert items, f"no problems left after --subsets {args.subsets}"
    if args.max_problems > 0:
        items = items[:args.max_problems]
    mine = items[ddp_rank::ddp_world_size]
    print0(f"Diagnosing {len(items)} problems from {args.suite} with {args.model}")

    rows, raw = [], []
    with torch.inference_mode():
        for start in range(0, len(mine), args.batch_size):
            batch = mine[start:start + args.batch_size]
            lm.reset()
            prompts = [lm.render_chat(it["question"]) for it in batch]
            completions = lm.generate_many(
                prompts, keys=[it["id"] for it in batch], num_samples=1, max_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE, top_k=TOP_K, seeds=[item_seed(it["id"]) for it in batch])
            for it, comps in zip(batch, completions):
                text = lm.decode(comps[0])
                rows.append(analyse(it, text, len(comps[0])))
                raw.append({"id": it["id"], "subset": it["subset"], "raw": text})
            print0(f"  [{min(start + len(batch), len(mine)) * ddp_world_size}/{len(items)}] done")

    if ddp_world_size > 1:
        import torch.distributed as dist
        for payload in (rows, raw):
            gathered = [None] * ddp_world_size
            dist.all_gather_object(gathered, payload)
            payload[:] = [r for part in gathered for r in part]

    if ddp_rank == 0:
        summary = summarize(rows)
        print0(format_summary(summary))
        print0("\ncalc%  = an answer contained a calculator call | valid% = its first call was evaluable"
               "\nanswd% = the engine fed a result back | trunc% = hit the 512-token cap")
        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump({"model": args.model, "suite": args.suite, "subsets": summary}, f, indent=2)
            print0(f"Wrote {args.output}")
        if args.save_raw:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_raw)), exist_ok=True)
            with open(args.save_raw, "w", encoding="utf-8") as f:
                for r, row in zip(raw, rows):
                    f.write(json.dumps({**r, **{k: v for k, v in row.items() if k != "id"}}) + "\n")
            print0(f"Wrote {args.save_raw}")
    compute_cleanup()


if __name__ == "__main__":
    main()
