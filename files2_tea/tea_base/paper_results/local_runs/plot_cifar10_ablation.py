"""
CIFAR-10-C ablation: TEA vs HF-WS-TTA variants
Matches the style of Figure 10 from the paper (line plots per corruption, + Average panel).
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

LOG_DIR = "/u/student/2021/cs21resch15002/ReTTA/files2_tea/tea_base/paper_results/local_runs"

LOGS = {
    "Source":        f"{LOG_DIR}/local_260501-200544/logs/source_local_260501-200544.log",
    "TEA":           f"{LOG_DIR}/local_260501-200544/logs/tea_local_260501-200544.log",
    "EWS (warmstart)": f"{LOG_DIR}/ablation_energy_warmstart_260503-062113.log",
    "HF-WS (no gate, no budget)": f"{LOG_DIR}/ablation_no_budget_clamp_260503-053013.log",
    "HF-WS (DWT-1, LR=0.1)":     f"{LOG_DIR}/fs_lr0.1_dwt1_260503-162845.log",
    "HF-WS S=30":    f"{LOG_DIR}/fs_steps30_noswap_260503-190130.log",
    "HF-WS S=40":    f"{LOG_DIR}/fs_steps40_noswap_260503-203159.log",
}

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
    "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [5, 4, 3, 2, 1]

CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian", "shot_noise": "Shot", "impulse_noise": "Impulse",
    "defocus_blur": "Defocus", "glass_blur": "Glass", "motion_blur": "Motion",
    "zoom_blur": "Zoom", "snow": "Snow", "frost": "Frost", "fog": "Fog",
    "brightness": "Brightness", "contrast": "Contrast",
    "elastic_transform": "Elastic", "pixelate": "Pixelate", "jpeg_compression": "Jpeg",
}

# Parse a log file -> dict[corruption_sev_key] = acc
def parse_log(path):
    data = {}
    pat = re.compile(r"acc % \[(\w+)(\d)\]: ([\d.]+)%")
    with open(path) as f:
        for line in f:
            m = pat.search(line)
            if m:
                corr, sev, acc = m.group(1), int(m.group(2)), float(m.group(3))
                data[(corr, sev)] = acc
    return data

all_data = {name: parse_log(path) for name, path in LOGS.items()}

# Severity-averaged accuracy per corruption per method
def mean_over_sev(data, corr):
    vals = [data.get((corr, s)) for s in SEVERITIES]
    vals = [v for v in vals if v is not None]
    return np.mean(vals) if vals else None

# Corruption-averaged (mean over all 15 corruptions × 5 severities)
def mean_all(data):
    vals = [data.get((c, s)) for c in CORRUPTIONS for s in SEVERITIES]
    vals = [v for v in vals if v is not None]
    return np.mean(vals) if vals else None

# ── Colours ────────────────────────────────────────────────────────────────
COLORS = {
    "Source":                      "#aaaaaa",
    "TEA":                         "#1f77b4",
    "EWS (warmstart)":             "#ff7f0e",
    "HF-WS (no gate, no budget)":  "#d62728",
    "HF-WS (DWT-1, LR=0.1)":      "#9467bd",
    "HF-WS S=30":                  "#2ca02c",
    "HF-WS S=40":                  "#8c564b",
}
LINESTYLES = {
    "Source": "--",
    "TEA": "-",
    "EWS (warmstart)": "-",
    "HF-WS (no gate, no budget)": "-.",
    "HF-WS (DWT-1, LR=0.1)": "-.",
    "HF-WS S=30": "-",
    "HF-WS S=40": "-",
}
MARKERS = {
    "Source": "x",
    "TEA": "o",
    "EWS (warmstart)": "s",
    "HF-WS (no gate, no budget)": "^",
    "HF-WS (DWT-1, LR=0.1)": "D",
    "HF-WS S=30": "v",
    "HF-WS S=40": "P",
}

# ── Layout: 4 cols × 4 rows = 16 panels (15 corruptions + Average) ─────────
NCOLS, NROWS = 4, 4
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(18, 14))
fig.suptitle("CIFAR-10-C Ablation — Accuracy per Corruption (mean over severities 1–5)",
             fontsize=13, y=1.01)

panels = CORRUPTIONS + ["Average"]

for idx, panel in enumerate(panels):
    ax = axes[idx // NCOLS][idx % NCOLS]

    for method, data in all_data.items():
        if panel == "Average":
            # one point per severity level (mean over all corruptions at that sev)
            ys = []
            for s in SEVERITIES:
                vals = [data.get((c, s)) for c in CORRUPTIONS if data.get((c, s)) is not None]
                ys.append(np.mean(vals) if vals else None)
            xs = list(range(1, 6))
            valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if valid:
                xs_, ys_ = zip(*valid)
                ax.plot(xs_, ys_, color=COLORS[method], ls=LINESTYLES[method],
                        marker=MARKERS[method], ms=5, lw=1.5, label=method)
            ax.set_title("Average", fontsize=9, fontweight="bold")
            ax.set_xlabel("Severity", fontsize=8)
        else:
            ys = [data.get((panel, s)) for s in SEVERITIES]
            xs = list(range(1, 6))
            valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if valid:
                xs_, ys_ = zip(*valid)
                ax.plot(xs_, ys_, color=COLORS[method], ls=LINESTYLES[method],
                        marker=MARKERS[method], ms=5, lw=1.5, label=method)
            ax.set_title(CORRUPTION_LABELS[panel], fontsize=9, fontweight="bold")
            ax.set_xlabel("Severity", fontsize=8)

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))

# Hide empty axes (none here — 15 + 1 Average = 16 = 4×4)
for idx in range(len(panels), NROWS * NCOLS):
    axes[idx // NCOLS][idx % NCOLS].set_visible(False)

# Single shared legend below
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.04), frameon=True)

plt.tight_layout()
out_path = f"{LOG_DIR}/cifar10_ablation_per_corruption.pdf"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.savefig(out_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"Saved: {out_path.replace('.pdf', '.png')}")

# ── Also print a summary table ────────────────────────────────────────────
print("\n=== Mean Accuracy (avg over all 15 corruptions × 5 severities) ===")
for method, data in all_data.items():
    m = mean_all(data)
    print(f"  {method:40s}: {m:.2f}%" if m else f"  {method}: N/A")

print("\n=== Per-corruption averages (mean over severities 1–5) ===")
header = f"{'Corruption':22s}" + "".join(f"{n:>9s}" for n in LOGS)
print(header)
for corr in CORRUPTIONS:
    row = f"{CORRUPTION_LABELS[corr]:22s}"
    for method, data in all_data.items():
        v = mean_over_sev(data, corr)
        row += f"  {v:6.2f}" if v is not None else "     N/A"
    print(row)
