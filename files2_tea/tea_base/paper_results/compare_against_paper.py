#!/usr/bin/env python3
"""
Compare full-run results against paper table values (not proxy).

Inputs:
  1) sweep/full result csv from parse_logs.py
  2) paper target csv (fill from paper table)

Usage:
  python paper_results/compare_against_paper.py \
    --results-csv /path/to/sweep_neurips_full_sweep.csv \
    --paper-csv paper_results/paper_targets_template.csv \
    --dataset cifar10c \
    --out-csv paper_results/compare_vs_paper.csv \
    --out-md paper_results/compare_vs_paper.md
"""

import argparse
import csv
from pathlib import Path


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# Full CIFAR-10-C grid: 15 corruptions × 5 severities
FULL_CIFAR10C_CELLS = 75


def is_better_run(
    acc_new: float,
    n_new: int,
    acc_old: float,
    n_old: int,
) -> bool:
    """Prefer complete 75-cell runs; otherwise more cells then higher mean acc."""
    full_new = n_new >= FULL_CIFAR10C_CELLS
    full_old = n_old >= FULL_CIFAR10C_CELLS
    if full_new and not full_old:
        return True
    if full_old and not full_new:
        return False
    if full_new and full_old:
        return acc_new > acc_old
    if n_new != n_old:
        return n_new > n_old
    return acc_new > acc_old


def normalize_method(method_raw: str) -> str:
    """Map parse_logs `method` / log stem to paper CSV keys (source, norm, tent, tea, hf_ws_tta)."""
    s = method_raw.strip().lower()
    if "hf_ws_tta" in s:
        return "hf_ws_tta"
    if "source" in s:
        return "source"
    if "norm" in s:
        return "norm"
    if "tent" in s:
        return "tent"
    if "tea" in s:
        return "tea"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-csv", type=Path, required=True)
    ap.add_argument("--paper-csv", type=Path, required=True)
    ap.add_argument("--dataset", type=str, default="cifar10c")
    ap.add_argument("--out-csv", type=Path, default=Path("paper_results/compare_vs_paper.csv"))
    ap.add_argument("--out-md", type=Path, default=Path("paper_results/compare_vs_paper.md"))
    args = ap.parse_args()

    rows_results = read_csv(args.results_csv)
    rows_paper = [r for r in read_csv(args.paper_csv) if r.get("dataset", "").lower() == args.dataset.lower()]

    paper_by_method = {r["method"].strip().lower(): to_float(r.get("paper_mean_accuracy_pct")) for r in rows_paper}

    # parse_logs method field may contain suffixes; normalize by split first token.
    best_by_method = {}
    for r in rows_results:
        method_raw = (r.get("method") or "").strip().lower()
        method = normalize_method(method_raw)
        acc = to_float(r.get("mean_accuracy_pct"))
        n_cells = int(to_float(r.get("n_corruptions", 0)))
        prev = best_by_method.get(method)
        acc_old = prev["mean_accuracy_pct"] if prev else -1.0
        n_old = prev["n_corruptions"] if prev else 0
        if prev is None or is_better_run(acc, n_cells, acc_old, n_old):
            best_by_method[method] = {
                "method_variant": method_raw,
                "mean_accuracy_pct": acc,
                "n_corruptions": n_cells,
                "log": r.get("log", ""),
            }

    out = []
    for method, paper_acc in paper_by_method.items():
        ours = best_by_method.get(method)
        ours_acc = ours["mean_accuracy_pct"] if ours else 0.0
        ours_n = ours["n_corruptions"] if ours else 0
        out.append(
            {
                "dataset": args.dataset,
                "method": method,
                "paper_mean_accuracy_pct": round(paper_acc, 3),
                "our_best_mean_accuracy_pct": round(ours_acc, 3),
                "our_n_corruptions": ours_n,
                "delta_pct_points": round(ours_acc - paper_acc, 3),
                "our_method_variant": ours["method_variant"] if ours else "",
                "our_log": ours["log"] if ours else "",
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "method",
                "paper_mean_accuracy_pct",
                "our_best_mean_accuracy_pct",
                "our_n_corruptions",
                "delta_pct_points",
                "our_method_variant",
                "our_log",
            ],
        )
        w.writeheader()
        for r in out:
            w.writerow(r)

    lines = [
        f"# Comparison vs Paper ({args.dataset})",
        "",
        "| Method | Paper mean acc (%) | Our best mean acc (%) | Our #cells | Delta (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in out:
        lines.append(
            f"| {r['method']} | {r['paper_mean_accuracy_pct']:.3f} | "
            f"{r['our_best_mean_accuracy_pct']:.3f} | {int(r['our_n_corruptions'])} | "
            f"{r['delta_pct_points']:+.3f} |"
        )
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()
