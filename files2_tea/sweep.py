"""
sweep.py — run one experiment across a range of hyperparameter values.

Example:
    python sweep.py --cfg cfgs/cifar10/hf_ws_tta.yaml \
                    --param EBM.STEPS \
                    --values 1 5 10 20 50 \
                    --out results/E3_sweep_K.csv
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def run_one(cfg: str, param: str, value: str, measure_time: bool) -> dict:
    """Run main.py with one parameter value overridden. Returns metrics dict."""
    cmd = f"python main.py --cfg {cfg} {param} {value}"
    print(f"  Running: {cmd}", flush=True)

    t0 = time.time()
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True
    )
    elapsed = time.time() - t0

    stdout = result.stdout + result.stderr

    # parse accuracy from output  (TEA prints: "Accuracy: 0.8334")
    acc_match = re.search(r"Accuracy[:\s]+([\d.]+)", stdout)
    mce_match = re.search(r"mCE[:\s]+([\d.]+)", stdout)

    acc = float(acc_match.group(1)) if acc_match else float("nan")
    mce = float(mce_match.group(1)) if mce_match else float("nan")

    row = {
        "param":      param,
        "value":      value,
        "accuracy":   acc,
        "mce":        mce,
        "returncode": result.returncode,
    }
    if measure_time:
        row["wall_time_s"] = round(elapsed, 2)
        # extract per-sample time if logged
        ts_match = re.search(r"time_per_sample[:\s]+([\d.]+)", stdout)
        if ts_match:
            row["time_per_sample_ms"] = round(float(ts_match.group(1)) * 1000, 2)

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",          required=True)
    parser.add_argument("--param",        required=True, help="Config key e.g. EBM.STEPS")
    parser.add_argument("--values",       nargs="+", required=True)
    parser.add_argument("--out",          required=True, help="Output CSV path")
    parser.add_argument("--measure_time", action="store_true")
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for v in args.values:
        row = run_one(args.cfg, args.param, v, args.measure_time)
        row["cfg"] = args.cfg
        rows.append(row)
        print(f"  {args.param}={v}  acc={row['accuracy']:.4f}  mce={row['mce']:.2f}", flush=True)

    # write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows → {args.out}")


if __name__ == "__main__":
    main()
