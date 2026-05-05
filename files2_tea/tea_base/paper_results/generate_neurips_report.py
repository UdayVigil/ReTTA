#!/usr/bin/env python3
"""
Generate a publication-oriented report bundle from full runs.

Bundle outputs:
  - report_assets/*.png
  - compare_vs_paper.csv / compare_vs_paper.md
  - neurips_report.md
"""

import argparse
import csv
import subprocess
from pathlib import Path


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(cmd):
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-csv", type=Path, required=True, help="Full sweep csv (from parse_logs)")
    ap.add_argument("--logs-dir", type=Path, required=True, help="Directory containing full-run logs")
    ap.add_argument("--paper-csv", type=Path, required=True, help="Filled paper table values")
    ap.add_argument("--dataset", type=str, default="cifar10c")
    ap.add_argument("--out-dir", type=Path, default=Path("paper_results"))
    args = ap.parse_args()

    out_dir = args.out_dir
    assets_dir = out_dir / "report_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1) Paper comparison table
    compare_csv = out_dir / "compare_vs_paper.csv"
    compare_md = out_dir / "compare_vs_paper.md"
    run(
        [
            "python3",
            "paper_results/compare_against_paper.py",
            "--results-csv",
            str(args.results_csv),
            "--paper-csv",
            str(args.paper_csv),
            "--dataset",
            args.dataset,
            "--out-csv",
            str(compare_csv),
            "--out-md",
            str(compare_md),
        ]
    )

    # 2) Supporting visuals
    run(
        [
            "python3",
            "paper_results/plot_sweep_results.py",
            "--logs-dir",
            str(args.logs_dir),
            "--out-dir",
            str(assets_dir),
        ]
    )

    rows = read_csv(compare_csv)
    best = sorted(rows, key=lambda r: float(r.get("delta_pct_points", 0.0)), reverse=True)

    lines = [
        "# NeurIPS Results Draft",
        "",
        "## Protocol",
        "- Dataset: full CIFAR-10-C (15 corruptions x 5 severities, 10k each).",
        "- Comparison: best full-run results vs paper table values.",
        "",
        "## Top Deltas vs Paper",
        "| Method | Paper (%) | Ours (%) | Our #cells | Delta (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in best:
        ncells = int(float(r.get("our_n_corruptions", 0) or 0))
        lines.append(
            f"| {r['method']} | {float(r['paper_mean_accuracy_pct']):.3f} | "
            f"{float(r['our_best_mean_accuracy_pct']):.3f} | {ncells} | "
            f"{float(r['delta_pct_points']):+.3f} |"
        )

    lines += [
        "",
        "## Artifacts",
        f"- Comparison table: `{compare_csv}`",
        f"- Comparison markdown: `{compare_md}`",
        f"- Mean accuracy chart: `{assets_dir / 'mean_accuracy_by_method.png'}`",
        f"- HF vs TEA corruption gains: `{assets_dir / 'gain_vs_tea_by_corruption.png'}`",
        f"- Severity trends: `{assets_dir / 'severity_trends_top_methods.png'}`",
        "",
        "## Notes",
        "- Fill paper target CSV carefully from the exact table you cite.",
        "- Use only full-run outputs for main claims; keep proxy as appendix/debug.",
        "- `Our #cells` should be **75** for a complete CIFAR-10-C mean; lower counts are partial runs (not comparable to paper).",
    ]

    report_md = out_dir / "neurips_report.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report bundle in {out_dir}")


if __name__ == "__main__":
    main()
