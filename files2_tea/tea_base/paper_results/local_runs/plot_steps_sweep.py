"""
CIFAR-10-C: HF-WS-TTA steps sweep — S=20, 30, 40 (no freq-switch, no budget clamp)
Style matches Fig 10 from the paper.
"""

import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

LOG_DIR = "/u/student/2021/cs21resch15002/ReTTA/files2_tea/tea_base/paper_results/local_runs"

LOGS = {
    "S=20": f"{LOG_DIR}/ablation_no_budget_clamp_260503-053013.log",
    "S=30": f"{LOG_DIR}/fs_steps30_noswap_260503-190130.log",
    "S=40": f"{LOG_DIR}/fs_steps40_noswap_260503-203159.log",
}

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
    "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]

LABELS = {
    "gaussian_noise": "Gaussian", "shot_noise": "Shot", "impulse_noise": "Impulse",
    "defocus_blur": "Defocus", "glass_blur": "Glass", "motion_blur": "Motion",
    "zoom_blur": "Zoom", "snow": "Snow", "frost": "Frost", "fog": "Fog",
    "brightness": "Brightness", "contrast": "Contrast",
    "elastic_transform": "Elastic", "pixelate": "Pixelate",
    "jpeg_compression": "Jpeg",
}

COLORS = {"S=20": "#1f77b4", "S=30": "#ff7f0e", "S=40": "#2ca02c"}
MARKERS = {"S=20": "o", "S=30": "s", "S=40": "^"}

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

NCOLS, NROWS = 4, 4
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(16, 12))
fig.suptitle(
    "CIFAR-10-C: HF-WS-TTA — SGLD Steps Sweep (S = 20 / 30 / 40, no freq-switch)",
    fontsize=12, y=1.01
)

panels = CORRUPTIONS + ["Average"]

for idx, panel in enumerate(panels):
    ax = axes[idx // NCOLS][idx % NCOLS]

    for method, data in all_data.items():
        if panel == "Average":
            ys = []
            for s in SEVERITIES:
                vals = [data[(c, s)] for c in CORRUPTIONS if (c, s) in data]
                ys.append(np.mean(vals) if vals else None)
        else:
            ys = [data.get((panel, s)) for s in SEVERITIES]

        valid = [(x, y) for x, y in zip(SEVERITIES, ys) if y is not None]
        if valid:
            xs_, ys_ = zip(*valid)
            ax.plot(xs_, ys_,
                    color=COLORS[method], marker=MARKERS[method],
                    ms=5, lw=1.6, label=method)

    title = "Average" if panel == "Average" else LABELS[panel]
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xticks(SEVERITIES)
    ax.set_xlabel("Severity", fontsize=8)
    ax.set_ylabel("Accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))

for idx in range(len(panels), NROWS * NCOLS):
    axes[idx // NCOLS][idx % NCOLS].set_visible(False)

handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10,
           bbox_to_anchor=(0.5, -0.03), frameon=True)

plt.tight_layout()

out_png = f"{LOG_DIR}/cifar10_steps_sweep.png"
out_pdf = f"{LOG_DIR}/cifar10_steps_sweep.pdf"
plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")

# Summary table
print("\n=== Mean accuracy (avg over all 15 corr × 5 sev) ===")
for method, data in all_data.items():
    vals = [data[(c, s)] for c in CORRUPTIONS for s in SEVERITIES if (c, s) in data]
    print(f"  {method}: {np.mean(vals):.2f}%")
