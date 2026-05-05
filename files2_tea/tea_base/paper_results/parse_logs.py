#!/usr/bin/env python3
"""Parse TEA eval logs for 'acc % [corruptionseverity]: X.XX%' lines; write summary CSV + JSON."""
import argparse
import ast
import csv
import importlib.util
import json
import re
from pathlib import Path


ACC_RE = re.compile(r"acc % \[([a-z0-9_]+)(\d+)\]:\s*([\d.]+)%")


def parse_log(path: Path):
    rows = []
    text = path.read_text(errors="replace")
    for m in ACC_RE.finditer(text):
        rows.append(
            {
                "corruption": m.group(1),
                "severity": int(m.group(2)),
                "accuracy_pct": float(m.group(3)),
            }
        )
    clean = None
    m2 = re.search(r"Test set Accuracy:\s*([\d.]+)", text)
    if m2:
        clean = float(m2.group(1))
        if clean <= 1.5:
            clean *= 100.0
    hf_stats = None
    m3 = re.search(r"HF-WS-TTA stream stats:\s*(\{[^\n]+\})", text)
    if m3:
        try:
            hf_stats = ast.literal_eval(m3.group(1))
        except (SyntaxError, ValueError):
            hf_stats = m3.group(1)
    return rows, clean, hf_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", type=Path, nargs="?", default=Path(__file__).parent / "logs")
    ap.add_argument("--out-csv", type=Path, default=Path(__file__).parent / "results_proxy.csv")
    ap.add_argument("--out-json", type=Path, default=Path(__file__).parent / "results_proxy.json")
    args = ap.parse_args()

    summaries = []
    logs = sorted(args.log_dir.glob("*.log"))
    for log in logs:
        stem = log.stem
        # Common naming patterns:
        # proxy_<method>_<ts>.log
        # <method>_<ts>.log
        # sweep_<tag>_<method>_<ts>.log
        method = stem
        m_proxy = re.match(r"^proxy_(.+)_\d{6}-\d{6}$", stem)
        if m_proxy:
            method = m_proxy.group(1)
        else:
            m_sweep = re.match(r"^sweep_[^_]+_(.+)_\d{6}-\d{6}$", stem)
            if m_sweep:
                method = m_sweep.group(1)
            else:
                m_plain = re.match(r"^(.+)_\d{6}-\d{6}$", stem)
                if m_plain:
                    method = m_plain.group(1)
        rows, clean, hf_stats = parse_log(log)
        if not rows:
            continue
        mean_acc = sum(r["accuracy_pct"] for r in rows) / len(rows)
        mce_pct = max(100.0 - r["accuracy_pct"] for r in rows)
        mce_rel_all = None
        mce_rel_sev5 = None
        try:
            _mce_path = Path(__file__).resolve().parent / "mce_cifar10c.py"
            _spec = importlib.util.spec_from_file_location("mce_cifar10c", _mce_path)
            _mce = importlib.util.module_from_spec(_spec)
            assert _spec.loader is not None
            _spec.loader.exec_module(_mce)
            a = _mce.mce_relative_vs_standard(rows)
            s5 = _mce.mce_severity5_only(rows)
            if a:
                mce_rel_all = round(a["mce_relative_vs_robustbench_standard"], 3)
            if s5:
                mce_rel_sev5 = round(s5["mce_relative_vs_robustbench_standard"], 3)
        except Exception:
            pass
        rec = {
            "method": method,
            "log": str(log),
            "n_corruptions": len(rows),
            "mean_accuracy_pct": round(mean_acc, 3),
            "mce_pct": round(mce_pct, 3),
            "mce_relative_vs_standard_all": mce_rel_all,
            "mce_relative_vs_standard_sev5": mce_rel_sev5,
            "clean_accuracy": clean,
            "hf_stream_stats": hf_stats,
        }
        summaries.append(rec)

    args.out_json.write_text(json.dumps(summaries, indent=2))
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "mean_accuracy_pct",
                "mce_pct",
                "mce_relative_vs_standard_all",
                "mce_relative_vs_standard_sev5",
                "clean_accuracy",
                "n_corruptions",
                "log",
            ],
        )
        w.writeheader()
        for s in summaries:
            w.writerow(
                {
                    "method": s["method"],
                    "mean_accuracy_pct": s["mean_accuracy_pct"],
                    "mce_pct": s["mce_pct"],
                    "mce_relative_vs_standard_all": s.get("mce_relative_vs_standard_all"),
                    "mce_relative_vs_standard_sev5": s.get("mce_relative_vs_standard_sev5"),
                    "clean_accuracy": s["clean_accuracy"],
                    "n_corruptions": s["n_corruptions"],
                    "log": s["log"],
                }
            )
    print(f"Wrote {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()
