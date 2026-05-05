"""
generate_report.py — reads all results CSVs and produces:
  results_report.md   — paper-ready tables in markdown
  results_tables.csv  — flat CSV with all numbers

Run after orchestrator.py completes:
    python generate_report.py
"""

import csv
import glob
import json
import os
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path("results")
QUEUE_FILE  = "experiments.json"

METHODS_ORDER = [
    "Source", "BN", "DUA", "PL", "SHOT",
    "TENT", "ETA", "EATA", "SAR",
    "TEA",
    "HF-WS-TTA",
]

ABLATIONS = [
    ("Full HF-WS-TTA",           "E2_full"),
    ("w/o wavelet domain",        "E2_no_wavelet"),
    ("w/o LCS term (γ=0)",        "E2_no_lcs"),
    ("w/o validity gate",         "E2_no_gate"),
    ("w/o burn-in (M=0)",         "E2_no_burnin"),
    ("fixed noise schedule",      "E2_fixed_noise"),
]


def load_csv(path: str) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def read_queue() -> dict:
    with open(QUEUE_FILE) as f:
        queue = json.load(f)
    return {e["id"]: e for e in queue}


def format_table(headers: list, rows: list, align: list | None = None) -> str:
    col_w = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_w[i] = max(col_w[i], len(str(cell)))

    sep = "| " + " | ".join("-" * w for w in col_w) + " |"
    hdr = "| " + " | ".join(h.ljust(col_w[i]) for i, h in enumerate(headers)) + " |"
    lines = [hdr, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(c).ljust(col_w[i]) for i, c in enumerate(row)) + " |")
    return "\n".join(lines)


def section(title: str) -> str:
    return f"\n## {title}\n"


def main():
    queue = read_queue()

    report = []
    report.append(f"# HF-WS-TTA — Experiment Results Report")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # ── Experiment status ──────────────────────────────────────────────────────
    report.append(section("Experiment Status"))
    status_rows = []
    for eid, e in sorted(queue.items(), key=lambda x: x[1]["priority"]):
        status_rows.append([
            e["id"], e["status"], e["attempts"],
            f"{e['estimated_hours']:.1f}h", e["description"][:50]
        ])
    report.append(format_table(
        ["Experiment", "Status", "Tries", "Est.", "Description"],
        status_rows
    ))

    # ── Main comparison table ──────────────────────────────────────────────────
    report.append(section("E1 — Main Comparison (CIFAR-10-C, severity 5)"))

    e1_data = load_csv("results/E1_cifar10.csv")
    if e1_data:
        # group by method
        by_method = {}
        for row in e1_data:
            m = row.get("method", "?")
            if m not in by_method:
                by_method[m] = []
            by_method[m].append(row)

        main_rows = []
        for m in METHODS_ORDER:
            if m not in by_method:
                continue
            rows_m = [r for r in by_method[m] if str(r.get("severity", "")) == "5"]
            if not rows_m:
                rows_m = by_method[m]
            acc = sum(float(r.get("accuracy", 0)) for r in rows_m) / len(rows_m)
            mce = sum(float(r.get("mce", 0)) for r in rows_m) / len(rows_m)
            marker = " ★" if m == "HF-WS-TTA" else ""
            main_rows.append([m + marker, f"{acc*100:.2f}", f"{mce:.2f}"])

        report.append(format_table(
            ["Method", "Acc (%) ↑", "mCE ↓"],
            main_rows
        ))
    else:
        report.append("_Results not yet available — run E1_cifar10 first._")

    # CIFAR-100
    report.append(section("E1 — Main Comparison (CIFAR-100-C, severity 5)"))
    e1_100 = load_csv("results/E1_cifar100.csv")
    if e1_100:
        # same structure
        report.append(f"_(see results/E1_cifar100.csv for full table)_")
        acc_ours = [float(r["accuracy"]) for r in e1_100
                    if r.get("method") == "HF-WS-TTA"]
        if acc_ours:
            report.append(f"\nHF-WS-TTA accuracy: **{sum(acc_ours)/len(acc_ours)*100:.2f}%**")
    else:
        report.append("_Results not yet available._")

    # ── Ablation table ────────────────────────────────────────────────────────
    report.append(section("E2 — Ablation Study (CIFAR-10-C, severity 5)"))

    abl_rows = []
    for label, exp_id in ABLATIONS:
        csv_path = f"results/{exp_id}.csv" if exp_id != "E2_full" else "results/E1_cifar10.csv"
        data = load_csv(csv_path)
        rows_ours = [r for r in data
                     if r.get("method") in ("HF-WS-TTA", "") and
                        str(r.get("severity", "5")) == "5"]
        if rows_ours:
            acc = sum(float(r.get("accuracy", 0)) for r in rows_ours) / len(rows_ours)
            mce = sum(float(r.get("mce", 0)) for r in rows_ours) / len(rows_ours)
            abl_rows.append([label, f"{acc*100:.2f}", f"{mce:.2f}"])
        else:
            abl_rows.append([label, "—", "—"])

    report.append(format_table(
        ["Variant", "Acc (%) ↑", "mCE ↓"],
        abl_rows
    ))

    # ── Hyperparam tables ─────────────────────────────────────────────────────
    for sweep_id, param_label in [
        ("E3_sweep_K",     "K (SGLD steps)"),
        ("E3_sweep_L",     "L (DWT levels)"),
        ("E3_sweep_C0",    "C₀ (conf. threshold)"),
        ("E3_sweep_gamma", "γ (LCS weight)"),
    ]:
        report.append(section(f"E3 — Sensitivity to {param_label}"))
        data = load_csv(f"results/{sweep_id}.csv")
        if data:
            hp_rows = [[r["value"], f"{float(r['accuracy'])*100:.2f}", f"{float(r['mce']):.2f}"]
                       for r in data]
            report.append(format_table([param_label, "Acc (%) ↑", "mCE ↓"], hp_rows))
        else:
            report.append("_Results not yet available._")

    # ── Compute table ─────────────────────────────────────────────────────────
    report.append(section("E5 — Compute vs Accuracy (K sweep)"))
    data = load_csv("results/E5_compute.csv")
    if data:
        comp_rows = []
        for r in data:
            row = [r["value"], f"{float(r['accuracy'])*100:.2f}", f"{float(r['mce']):.2f}"]
            if "time_per_sample_ms" in r:
                row.append(f"{float(r['time_per_sample_ms']):.1f}")
            elif "wall_time_s" in r:
                row.append(f"{float(r['wall_time_s'])/60:.1f} min total")
            comp_rows.append(row)
        headers = ["K", "Acc (%) ↑", "mCE ↓", "Time/sample (ms)"]
        report.append(format_table(headers, comp_rows))
    else:
        report.append("_Results not yet available._")

    # ── Confabulation note ────────────────────────────────────────────────────
    report.append(section("E6 — Confabulation Visualizations"))
    if Path("results/confabulation_grid.png").exists():
        report.append("Grid saved: `results/confabulation_grid.png`\n")
        report.append("Column pairs: [corrupted input | confabulation x̃_K] × 4 samples.")
        report.append("Inspect that structural content (shapes, layout) is preserved "
                      "while texture/noise in HF subbands changes.")
    else:
        report.append("_Grid not yet generated._")

    # ── Save report ───────────────────────────────────────────────────────────
    report_text = "\n".join(report)
    out_path = "results_report.md"
    with open(out_path, "w") as f:
        f.write(report_text)

    print(f"Report written to {out_path}")
    print(f"  {len(report)} sections, {len(report_text)} chars")

    # also write flat summary CSV
    flat_rows = []
    for csv_f in sorted(glob.glob("results/E*.csv")):
        data = load_csv(csv_f)
        for r in data:
            r["source_file"] = os.path.basename(csv_f)
            flat_rows.append(r)

    if flat_rows:
        all_keys = list(dict.fromkeys(k for r in flat_rows for k in r.keys()))
        with open("results_tables.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"Flat CSV written to results_tables.csv ({len(flat_rows)} rows)")


if __name__ == "__main__":
    main()
