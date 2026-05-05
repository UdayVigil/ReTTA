#!/usr/bin/env python3
"""
Build Table 1–style comparison: CIFAR-10(C), CIFAR-100(C), Tiny-ImageNet(C).
Paper numbers from tea_paper_table1_reference.json; optional eval log fills
HF-WS-TTA CIFAR-10(C) block (mCE columns use mean corrupted error % = mean(100−acc)
from parsed log — not identical to Hendrycks normalized mCE in the paper).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REF_JSON = ROOT / "tea_paper_table1_reference.json"

ACC_RE = re.compile(r"acc % \[([a-z0-9_]+)(\d+)\]:\s*([\d.]+)%")


def parse_eval_log(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    rows = []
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
    sev5 = [r for r in rows if r["severity"] == 5]
    if not rows:
        return {}
    mean_sev5_acc = sum(r["accuracy_pct"] for r in sev5) / len(sev5) if sev5 else None
    mean_all_acc = sum(r["accuracy_pct"] for r in rows) / len(rows)
    mce_sev5 = sum(100.0 - r["accuracy_pct"] for r in sev5) / len(sev5) if sev5 else None
    mce_all = sum(100.0 - r["accuracy_pct"] for r in rows) / len(rows)
    return {
        "clean": clean,
        "sev5_acc": round(mean_sev5_acc, 2) if mean_sev5_acc is not None else None,
        "sev5_mce": round(mce_sev5, 2) if mce_sev5 is not None else None,
        "all_acc": round(mean_all_acc, 2),
        "all_mce": round(mce_all, 2),
        "n_rows": len(rows),
        "n_sev5": len(sev5),
    }


def fmt_cell(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def load_reference() -> dict[str, Any]:
    return json.loads(REF_JSON.read_text())


def method_row_cells(m: dict[str, Any], ds: str) -> list[float | None]:
    b = m.get(ds) or {}
    return [
        b.get("clean"),
        b.get("sev5_acc"),
        b.get("sev5_mce"),
        b.get("all_acc"),
        b.get("all_mce"),
    ]


def best_flags(values: list[float | None], higher_is_better: bool) -> list[bool]:
    """Which indices are best (ties all True). Skip None and '—' logic."""
    nums = [(i, v) for i, v in enumerate(values) if v is not None]
    if not nums:
        return [False] * len(values)
    if higher_is_better:
        best = max(v for _, v in nums)
        return [v == best if v is not None else False for v in values]
    best = min(v for _, v in nums)
    return [v == best if v is not None else False for v in values]


def build_rows(ref: dict[str, Any], ours_c10: dict[str, Any] | None) -> list[tuple[str, dict[str, Any], bool]]:
    """List of (display_name, dataset_blocks, is_paper_only)."""
    out: list[tuple[str, dict[str, Any], bool]] = []
    for name, spec in ref["methods"].items():
        c10 = dict(spec["cifar10c"])
        c100 = dict(spec["cifar100c"])
        tin = dict(spec["tin200c"])
        out.append((name, {"cifar10c": c10, "cifar100c": c100, "tin200c": tin}, bool(spec.get("from_paper"))))
    if ours_c10:
        out.append(
            (
                "HF-WS-TTA (this work)",
                {
                    "cifar10c": ours_c10,
                    "cifar100c": {k: None for k in ["clean", "sev5_acc", "sev5_mce", "all_acc", "all_mce"]},
                    "tin200c": {k: None for k in ["clean", "sev5_acc", "sev5_mce", "all_acc", "all_mce"]},
                },
                False,
            )
        )
    return out


def column_bold_masks(rows: list[tuple[str, dict[str, Any], bool]]) -> dict[tuple[int, str, int], bool]:
    """
    Per dataset, 5 columns: clean↑, sev5_acc↑, sev5_mce↓, all_acc↑, all_mce↓.
    Bolding: among methods that are adaptation (exclude 'Source' only), same as typical tables.
    Returns masks[(row_idx, ds, col_idx)].
    """
    ds_order = ["cifar10c", "cifar100c", "tin200c"]
    col_higher = [True, True, False, True, False]
    masks: dict[tuple[int, str, int], bool] = {}
    adapt_indices = [i for i, (name, _, _) in enumerate(rows) if name != "Source"]
    for ds in ds_order:
        for ci, hi in enumerate(col_higher):
            vals = [method_row_cells(spec, ds)[ci] for _, spec, _ in rows]
            sub = [vals[i] for i in adapt_indices]
            flags_sub = best_flags(sub, hi)
            for j, ri in enumerate(adapt_indices):
                masks[(ri, ds, ci)] = flags_sub[j]
    return masks


def render_markdown(rows: list[tuple[str, dict[str, Any], bool]], masks: dict[tuple[int, str, int], bool]) -> str:
    lines = []
    lines.append("# Table 1 (style). WRN-28-10, BatchNorm")
    lines.append("")
    lines.append(
        "Asterisk (*) in the prose caption denotes values transcribed from the original comparison table; "
        "HF-WS-TTA row uses your eval log for CIFAR-10(C) only when `--ours-log` is set. "
        "**Bold** = best among adaptation methods (excluding Source) per column. "
        "mCE for the HF-WS-TTA log block is **mean(100 − acc%)** over corruptions in the log (proxy; paper uses normalized mCE)."
    )
    lines.append("")
    h1 = "| Method |"
    h2 = "| --- |"
    for ds, lab in [
        ("cifar10c", "CIFAR-10(C)"),
        ("cifar100c", "CIFAR-100(C)"),
        ("tin200c", "Tiny-ImageNet(C)"),
    ]:
        h1 += f" {lab} clean | {lab} sev5 Acc↑ | {lab} sev5 mCE↓ | {lab} sev1–5 Acc↑ | {lab} sev1–5 mCE↓ |"
        h2 += " ---: | ---: | ---: | ---: | ---: |" * 1
    lines.append(h1)
    lines.append(h2)

    ds_order = ["cifar10c", "cifar100c", "tin200c"]
    for ri, (name, spec, paper) in enumerate(rows):
        cells = []
        for ds in ds_order:
            vals = method_row_cells(spec, ds)
            for ci, v in enumerate(vals):
                s = fmt_cell(v)
                if masks.get((ri, ds, ci), False):
                    s = f"**{s}**"
                cells.append(s)
        star = "*" if paper else ""
        lines.append("| " + name + star + " | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def render_csv(rows: list[tuple[str, dict[str, Any], bool]]) -> list[dict[str, Any]]:
    recs = []
    ds_order = ["cifar10c", "cifar100c", "tin200c"]
    for name, spec, paper in rows:
        r = {"method": name, "from_paper": paper}
        for ds in ds_order:
            b = spec[ds]
            for k in ["clean", "sev5_acc", "sev5_mce", "all_acc", "all_mce"]:
                r[f"{ds}_{k}"] = b.get(k)
        recs.append(r)
    return recs


def render_latex(rows: list[tuple[str, dict[str, Any], bool]]) -> str:
    """Minimal booktabs table (may need resizebox in paper)."""
    ncols = 1 + 3 * 5
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        rf"\begin{{tabular}}{{l{'rrrrr' * 3}}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{CIFAR-10(C)} & \multicolumn{5}{c}{CIFAR-100(C)} & \multicolumn{5}{c}{Tiny-ImageNet(C)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-16}",
        r"Method & Cln & S5 & mCE & All & mCE & Cln & S5 & mCE & All & mCE & Cln & S5 & mCE & All & mCE \\",
        r"\midrule",
    ]
    ds_order = ["cifar10c", "cifar100c", "tin200c"]
    for name, spec, paper in rows:
        parts = [name.replace("&", r"\&") + (r"$^*$" if paper else "")]
        for ds in ds_order:
            for v in method_row_cells(spec, ds):
                parts.append(fmt_cell(v))
        lines.append(" & ".join(parts) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\caption{TEA-style comparison (see JSON reference for sources).}", r"\end{table*}"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-log", type=Path, default=None, help="Eval log with acc %% [corruptionN] lines + Test set Accuracy")
    ap.add_argument("--out-md", type=Path, default=ROOT / "tea_style_table1.md")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "tea_style_table1.csv")
    ap.add_argument("--out-tex", type=Path, default=ROOT / "tea_style_table1.tex")
    args = ap.parse_args()

    ref = load_reference()
    ours = parse_eval_log(args.ours_log) if args.ours_log else None
    rows = build_rows(ref, ours)
    masks = column_bold_masks(rows)

    args.out_md.write_text(render_markdown(rows, masks))
    recs = render_csv(rows)
    if recs:
        keys = list(recs[0].keys())
        with args.out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(recs)
    args.out_tex.write_text(render_latex(rows))
    print(f"Wrote {args.out_md}, {args.out_csv}, {args.out_tex}")
    if ours:
        print(f"Ours CIFAR-10(C) from log: n_rows={ours.get('n_rows')} n_sev5={ours.get('n_sev5')}")


if __name__ == "__main__":
    main()
