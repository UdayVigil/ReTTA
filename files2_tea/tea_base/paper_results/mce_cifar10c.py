"""
CIFAR-10-C metrics aligned with RobustBench / paper tables.

`mce_relative` uses the **Standard** (WRN-28-10) reference accuracies from
RobustBench `unaggregated_results.csv` (same checkpoint family as this repo).
This is *not* identical to the original Hendrycks *AlexNet* normalization in
every paper, but gives a **comparable relative mCE** vs the column "mCE" used
with RobustBench-style reporting.

Reference CSV (MIT): https://github.com/RobustBench/robustbench/blob/master/model_info/cifar10/corruptions/unaggregated_results.csv
"""
from __future__ import annotations

import csv
import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Any

ACC_RE = re.compile(r"acc % \[([a-z0-9_]+)(\d+)\]:\s*([\d.]+)%")

RB_URL = (
    "https://raw.githubusercontent.com/RobustBench/robustbench/master/"
    "model_info/cifar10/corruptions/unaggregated_results.csv"
)


def _standard_row_from_csv_text(text: str) -> dict[tuple[str, int], float]:
    lines = text.strip().splitlines()
    if len(lines) < 3:
        raise ValueError("expected at least 3 lines in RobustBench CSV")
    names = lines[0].split(",")[1:]
    sevs = lines[1].split(",")[1:]
    data = None
    for line in lines[2:]:
        if line.startswith("Standard,"):
            data = line.split(",")[1:]
            break
    if data is None:
        raise ValueError("no Standard model row found")
    out: dict[tuple[str, int], float] = {}
    for i, val in enumerate(data):
        if i >= len(names):
            break
        name = names[i].strip()
        sev = int(float(sevs[i]))
        out[(name, sev)] = float(val)
    return out


def load_standard_ref_acc() -> dict[tuple[str, int], float]:
    """(corruption_name, severity 1..5) -> RobustBench Standard model accuracy in [0,1]."""
    try:
        with urllib.request.urlopen(RB_URL, timeout=30) as r:
            text = r.read().decode("utf-8")
    except Exception:
        bundled = Path(__file__).with_name("cifar10c_standard_ref_bundled.csv")
        if bundled.is_file():
            text = bundled.read_text(encoding="utf-8")
        else:
            raise
    return _standard_row_from_csv_text(text)


def parse_log_accs(log_path: Path) -> list[dict[str, Any]]:
    text = log_path.read_text(errors="replace")
    rows = []
    for m in ACC_RE.finditer(text):
        rows.append(
            {
                "corruption": m.group(1),
                "severity": int(m.group(2)),
                "accuracy_pct": float(m.group(3)),
            }
        )
    return rows


def mce_relative_vs_standard(
    rows: list[dict[str, Any]],
    ref: dict[tuple[str, int], float] | None = None,
) -> dict[str, float] | None:
    """
    Relative mean corruption error vs Standard reference:
      NCE_i = (1 - acc_i) / max(1 - ref_i, eps)
    Report mCE = 100 * mean_i NCE_i  (same shape as common tables, different from AlexNet norm).
    """
    if not rows:
        return None
    if ref is None:
        ref = load_standard_ref_acc()
    eps = 1e-8
    nces = []
    for r in rows:
        key = (r["corruption"], r["severity"])
        if key not in ref:
            continue
        acc_m = r["accuracy_pct"] / 100.0
        e_m = 1.0 - acc_m
        e_r = 1.0 - ref[key]
        nces.append(e_m / max(e_r, eps))
    if not nces:
        return None
    return {
        "mce_relative_vs_robustbench_standard": 100.0 * sum(nces) / len(nces),
        "n_cells_used": float(len(nces)),
    }


def mce_severity5_only(
    rows: list[dict[str, Any]], ref: dict[tuple[str, int], float] | None = None
) -> dict[str, float] | None:
    r5 = [r for r in rows if r["severity"] == 5]
    return mce_relative_vs_standard(r5, ref)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path, help="Eval .log with acc %% lines")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    rows = parse_log_accs(args.log)
    ref = load_standard_ref_acc()
    out = {
        "log": str(args.log),
        "n_lines": len(rows),
        "mce_all": mce_relative_vs_standard(rows, ref),
        "mce_sev5": mce_severity5_only(rows, ref),
    }
    print(json.dumps(out, indent=2))
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
