#!/usr/bin/env python3
"""
Generate supporting visuals from full sweep logs (non-proxy).

Outputs:
  - mean_accuracy_by_method.png
  - gain_vs_tea_by_corruption.png
  - severity_trends_top_methods.png
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ACC_RE = re.compile(r"acc % \[([a-z0-9_]+)(\d+)\]:\s*([\d.]+)%")


def infer_method_from_name(stem: str) -> str:
    s = stem.lower()
    for token in ("hf_ws_tta", "tea", "tent", "norm", "source"):
        if token in s:
            return token
    return s


def parse_log(path: Path):
    rows = []
    txt = path.read_text(encoding="utf-8", errors="replace")
    for m in ACC_RE.finditer(txt):
        rows.append((m.group(1), int(m.group(2)), float(m.group(3))))
    return rows


def mean(lst):
    return sum(lst) / len(lst) if lst else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("paper_results/report_assets"))
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    logs = sorted(args.logs_dir.glob("*.log"))
    if not logs:
        raise FileNotFoundError(f"No logs found in {args.logs_dir}")

    parsed = []
    for log in logs:
        rows = parse_log(log)
        if not rows:
            continue
        method = infer_method_from_name(log.stem)
        parsed.append({"log": log, "method": method, "rows": rows, "mean_acc": mean([r[2] for r in rows])})

    if not parsed:
        raise RuntimeError("No parsable accuracy lines found in logs.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Mean accuracy by best run per method.
    best_by_method = {}
    for p in parsed:
        m = p["method"]
        if m not in best_by_method or p["mean_acc"] > best_by_method[m]["mean_acc"]:
            best_by_method[m] = p

    methods = sorted(best_by_method.keys(), key=lambda x: best_by_method[x]["mean_acc"])
    vals = [best_by_method[m]["mean_acc"] for m in methods]

    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(methods, vals, color=["#B4B2A9", "#85B7EB", "#9FE1CB", "#FAC775", "#D85A30"][: len(methods)])
    plt.ylabel("Mean accuracy (%)")
    plt.title("Best run per method (full protocol)")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out_dir / "mean_accuracy_by_method.png", dpi=180)
    plt.close()

    # 2) Corruption gain vs TEA for best HF.
    if "tea" in best_by_method and "hf_ws_tta" in best_by_method:
        tea_rows = best_by_method["tea"]["rows"]
        hf_rows = best_by_method["hf_ws_tta"]["rows"]
        tea_map = defaultdict(list)
        hf_map = defaultdict(list)
        for corr, sev, acc in tea_rows:
            tea_map[corr].append(acc)
        for corr, sev, acc in hf_rows:
            hf_map[corr].append(acc)
        corrs = sorted(set(tea_map.keys()) & set(hf_map.keys()))
        gains = [mean(hf_map[c]) - mean(tea_map[c]) for c in corrs]

        plt.figure(figsize=(12, 4.8))
        colors = ["#1D9E75" if g >= 0 else "#C44E52" for g in gains]
        plt.bar(corrs, gains, color=colors)
        plt.axhline(0.0, color="black", linewidth=1)
        plt.ylabel("HF - TEA (pp)")
        plt.title("Per-corruption gain vs TEA (best runs)")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.tight_layout()
        plt.savefig(args.out_dir / "gain_vs_tea_by_corruption.png", dpi=180)
        plt.close()

    # 3) Severity trends for top-K runs by mean.
    top_runs = sorted(parsed, key=lambda x: x["mean_acc"], reverse=True)[: args.top_k]
    plt.figure(figsize=(7.5, 5.2))
    for p in top_runs:
        sev_map = defaultdict(list)
        for _, sev, acc in p["rows"]:
            sev_map[sev].append(acc)
        xs = sorted(sev_map.keys())
        ys = [mean(sev_map[s]) for s in xs]
        label = f"{p['method']} | {p['log'].stem[-18:]}"
        plt.plot(xs, ys, marker="o", label=label)
    plt.gca().invert_xaxis()  # severity 5 -> 1 (hard to easy)
    plt.xlabel("Severity")
    plt.ylabel("Mean accuracy (%)")
    plt.title(f"Severity trends (top {len(top_runs)} runs)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(args.out_dir / "severity_trends_top_methods.png", dpi=180)
    plt.close()

    print(f"Wrote visuals to {args.out_dir}")


if __name__ == "__main__":
    main()
