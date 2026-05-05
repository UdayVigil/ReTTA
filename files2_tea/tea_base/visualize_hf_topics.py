"""
HF-WS-TTA figures in the same visual language as hf_ws_tta_poc.py (poc_results/).

Integrated TEA stack: EnergyModel, WaveletAdapter, hf_asgld.

Writes four 200 dpi PNGs (matplotlib Agg, POC-style colors and typography):

  hf_fig1_wavelet_anatomy.png  — 3×5 grid: clean / corrupted / diff; LL vs LH/HL/HH
  hf_fig2_confabulation.png    — per corruption: [CIFAR-10-C | confab | CIFAR-10 clean]×N
  hf_fig3_hf_subband_edits.png — grouped bars: |ΔYh| per DWT level; RMS(LL) check
  hf_fig4_gate.png             — scatter C vs LCS with thresholds; pass-rate bars

Run from tea_base:

  python visualize_hf_topics.py --cfg cfgs/cifar10/hf_ws_tta.yaml \\
    --data_dir /path/to/data --out_dir paper_results/hf_viz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

# POC-style typography and axes
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
    }
)

CORRUPTION_TOPICS = [
    "gaussian_noise",
    "defocus_blur",
    "snow",
    "contrast",
    "jpeg_compression",
]

CORRUPT_LABELS = {
    "gaussian_noise": "Gaussian\nnoise",
    "defocus_blur": "Defocus\nblur",
    "snow": "Snow",
    "contrast": "Contrast",
    "jpeg_compression": "JPEG",
}

COL_CORRUPT = "#993C1D"
COL_CONFAB = "#185FA5"
COL_CLEAN = "#0F6E56"
COL_ACCENT = "#D85A30"


def _load_cfg(cfg_path: str, extra_opts: list[str]):
    from core.config import cfg, merge_from_file

    merge_from_file(cfg_path)
    if extra_opts:
        cfg.merge_from_list(extra_opts)
    cfg.freeze()


def cifar10c_severity_offset(severity: int) -> int:
    return (severity - 1) * 10000


def load_cifar10c_at_indices(
    data_root: Path,
    corruption: str,
    severity: int,
    indices: list[int],
    device: torch.device,
):
    """indices are global positions in the 50k×15 CIFAR-10-C tensor (same as test order)."""
    data_path = data_root / "CIFAR-10-C" / f"{corruption}.npy"
    if not data_path.is_file():
        return None
    data = np.load(data_path)
    rows = np.stack([data[i] for i in indices], axis=0)
    imgs_t = torch.from_numpy(rows).float().permute(0, 3, 1, 2) / 255.0
    return imgs_t.to(device)


def load_cifar10_clean_tensor(indices: list[int], root: Path, device: torch.device):
    """CIFAR-10 test images at given indices (same order as CIFAR-10-C)."""
    to_tensor = T.ToTensor()
    ds = torchvision.datasets.CIFAR10(
        root=str(root), train=False, download=True, transform=to_tensor
    )
    batch = torch.stack([ds[i][0] for i in indices], dim=0)
    return batch.to(device)


def decompose_to_vis(wavelet, img_bchw: torch.Tensor):
    """LL upsampled + finest LH/HL/HH heatmaps (batch size 1)."""
    wavelet.ensure(img_bchw.device)
    Yl, Yh = wavelet.decompose(img_bchw)
    h, w = img_bchw.shape[-2:]
    ll_up = F.interpolate(Yl, size=(h, w), mode="bilinear", align_corners=False)
    lh = Yh[0][:, :, 0]
    hl = Yh[0][:, :, 1]
    hh = Yh[0][:, :, 2]
    lh_up = F.interpolate(lh, size=(h, w), mode="bilinear", align_corners=False)
    hl_up = F.interpolate(hl, size=(h, w), mode="bilinear", align_corners=False)
    hh_up = F.interpolate(hh, size=(h, w), mode="bilinear", align_corners=False)
    return ll_up, lh_up, hl_up, hh_up


def t2img(t01):
    return t01[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()


def t2heat(t):
    return t[0].mean(0).detach().cpu().abs().numpy()


def pick_correct_indices(model, clean_batch: torch.Tensor, labels: torch.Tensor, k: int, device):
    with torch.no_grad():
        pred = model(clean_batch.to(device)).argmax(1).cpu()
    ok = (pred == labels.cpu()).nonzero(as_tuple=True)[0].tolist()
    return ok[:k] if ok else list(range(min(k, clean_batch.size(0))))


def fig_wavelet_anatomy(
    wavelet,
    clean: torch.Tensor,
    corr: torch.Tensor,
    out_path: Path,
):
    clean_ll, clean_lh, clean_hl, clean_hh = decompose_to_vis(wavelet, clean)
    corr_ll, corr_lh, corr_hl, corr_hh = decompose_to_vis(wavelet, corr)

    fig, axes = plt.subplots(3, 5, figsize=(14, 8.5))
    fig.suptitle(
        "Wavelet anatomy — shift lives in HF subbands; LL is stable\n"
        "(CIFAR-10-C style corruption vs clean test image)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    col_titles = [
        "Image",
        "LL (semantic)",
        "LH (horiz.)",
        "HL (vert.)",
        "HH (diag.)",
    ]
    row_titles = ["Clean", "Corrupted", "Difference (×5)"]

    grid = [
        [
            t2img(clean),
            t2img(clean_ll),
            t2heat(clean_lh),
            t2heat(clean_hl),
            t2heat(clean_hh),
        ],
        [
            t2img(corr),
            t2img(corr_ll),
            t2heat(corr_lh),
            t2heat(corr_hl),
            t2heat(corr_hh),
        ],
        [
            (t2img(corr) - t2img(clean) + 0.5).clip(0, 1),
            (t2img(corr_ll) - t2img(clean_ll) + 0.5).clip(0, 1),
            (t2heat(corr_lh) - t2heat(clean_lh)),
            (t2heat(corr_hl) - t2heat(clean_hl)),
            (t2heat(corr_hh) - t2heat(clean_hh)),
        ],
    ]

    for ri in range(3):
        for ci in range(5):
            ax = axes[ri, ci]
            data = grid[ri][ci]
            if ci == 0 or (ri < 2 and ci == 1):
                ax.imshow(data, interpolation="nearest")
            else:
                vmax = max(float(np.abs(data).max()), 1e-6)
                ax.imshow(data, cmap="inferno", vmin=0, vmax=vmax)
            ax.axis("off")
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=10, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(
                    row_titles[ri], fontsize=10, rotation=0, labelpad=70, va="center"
                )

    axes[2, 1].text(
        0.5,
        -0.14,
        "LL diff ≈ 0\n(semantics)",
        ha="center",
        va="top",
        transform=axes[2, 1].transAxes,
        fontsize=8.5,
        color=COL_CLEAN,
        bbox=dict(boxstyle="round,pad=0.35", fc="#E1F5EE", ec=COL_CLEAN, lw=0.9),
    )
    axes[2, 4].text(
        0.5,
        -0.14,
        "HF diff ≫ 0",
        ha="center",
        va="top",
        transform=axes[2, 4].transAxes,
        fontsize=8.5,
        color=COL_CORRUPT,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAECE7", ec=COL_CORRUPT, lw=0.9),
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_confabulation_row(
    ri: int,
    axes_row,
    corr_name: str,
    clean_list,
    xc_list,
    xtilde_list,
    n_show: int,
):
    """One row: label | [xc | xtilde | clean] × n_show (POC fig4 layout)."""

    def t2img(t):
        return t.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()

    ax0 = axes_row[0]
    ax0.text(
        0.5,
        0.5,
        CORRUPT_LABELS.get(corr_name, corr_name),
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        transform=ax0.transAxes,
    )
    ax0.axis("off")

    titles = ["Corrupted", r"Confab $\tilde{x}_K$", "Clean"]
    colors = [COL_CORRUPT, COL_CONFAB, COL_CLEAN]

    for j in range(n_show):
        imgs_row = [xc_list[j], xtilde_list[j], clean_list[j]]
        for k, (img_t, col, ttl) in enumerate(zip(imgs_row, colors, titles)):
            ax = axes_row[1 + j * 3 + k]
            ax.imshow(t2img(img_t), interpolation="nearest")
            ax.axis("off")
            if ri == 0:
                ax.set_title(ttl, fontsize=8.5, color=col, fontweight="bold")
            if k == 1:
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(COL_CONFAB)
                    spine.set_linewidth(2.0)


def fig_hf_subband_edits(
    wavelet,
    per_corr_levels: dict[str, list[float]],
    ll_rms: dict[str, float],
    out_path: Path,
):
    n = len(per_corr_levels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(
        "HF-only editing — coefficient-space change after ASGLD\n"
        "(left: per-level HF |ΔYh|; right: RMS(LL) reconstruction check)",
        fontsize=11,
        fontweight="bold",
    )

    names = list(per_corr_levels.keys())
    L = len(per_corr_levels[names[0]]) if names else 0
    xpos = np.arange(L)
    width = 0.14

    ax = axes[0]
    for i, name in enumerate(names):
        offs = (i - (n - 1) / 2) * width
        vals = per_corr_levels[name]
        bar_color = plt.cm.tab10(i / max(n - 1, 1))
        ax.bar(
            xpos + offs,
            vals,
            width,
            label=CORRUPT_LABELS.get(name, name).replace("\n", " "),
            color=bar_color,
            edgecolor="white",
            linewidth=0.6,
        )
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"Level {ell + 1}" for ell in range(L)])
    ax.set_ylabel("Mean $|Y_h^{(\\ell)}(\\tilde{x}) - Y_h^{(\\ell)}(x)|$")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.set_title("HF subbands (LL frozen in sampler)", fontsize=10)

    ax2 = axes[1]
    ll_vals = [ll_rms[k] for k in names]
    bars = ax2.bar(
        range(len(names)),
        ll_vals,
        tick_label=[CORRUPT_LABELS.get(n, n).replace("\n", " ") for n in names],
        color="#4C72B0",
        edgecolor="white",
    )
    ax2.set_ylabel("RMS$(Y_{LL}(x) - Y_{LL}(\\tilde{x}))$ after DWT")
    ax2.set_title("Should stay ≈ 0 (numerical noise only)", fontsize=10)
    ax2.tick_params(axis="x", rotation=18)
    ymax = max(ll_vals) if ll_vals else 1e-12
    for bar, v in zip(bars, ll_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + ymax * 0.04 + 1e-12,
            f"{v:.2e}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_gate_panel(
    all_conf: list[torch.Tensor],
    all_cos: list[torch.Tensor],
    corr_names: list[str],
    c0: float,
    s_star: float,
    fire_by_corr: list[float],
    out_path: Path,
):
    fig = plt.figure(figsize=(13.5, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    ax_s = fig.add_subplot(gs[0, 0])
    n_c = len(corr_names)
    for i, (c_t, s_t, name) in enumerate(zip(all_conf, all_cos, corr_names)):
        c = c_t.numpy().ravel()
        s = s_t.numpy().ravel()
        color = plt.cm.tab10(i / max(n_c - 1, 1))
        ax_s.scatter(
            c,
            s,
            s=26,
            alpha=0.62,
            color=color,
            edgecolors="white",
            linewidths=0.45,
            label=CORRUPT_LABELS.get(name, name).replace("\n", " "),
        )
    ax_s.axvline(c0, color="black", ls="--", lw=1.4, label=f"$C_0$ = {c0}")
    ax_s.axhline(s_star, color="black", ls=":", lw=1.4, label=f"$S^*$ = {s_star}")
    ax_s.set_xlabel("Confidence max $p$ on $\\tilde{x}_K$")
    ax_s.set_ylabel("LCS cosine sim.")
    ax_s.set_title(
        "Validity gate — joint distribution\n(pass = above both thresholds)",
        fontsize=11,
        fontweight="bold",
    )
    ax_s.legend(fontsize=7.5, loc="lower right", ncol=2)
    ax_s.set_xlim(0, 1.02)
    ax_s.set_ylim(-0.05, 1.02)

    ax_b = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(fire_by_corr))
    bars = ax_b.bar(
        xb,
        fire_by_corr,
        color=COL_ACCENT,
        edgecolor="white",
        width=0.55,
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(
        [CORRUPT_LABELS.get(n, n).replace("\n", " ") for n in corr_names],
        rotation=20,
        ha="right",
        fontsize=9,
    )
    ax_b.set_ylim(0, 1.08)
    ax_b.set_ylabel("Fraction passing gate")
    ax_b.set_title("Per-corruption pass rate (batch)", fontsize=11, fontweight="bold")
    for bar, v in zip(bars, fire_by_corr):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.0%}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle(
        "HF-WS-TTA — gate statistics on confabulations",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.subplots_adjust(top=0.86, wspace=0.28)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="HF-WS-TTA publication-style figures")
    parser.add_argument("--cfg", type=str, default="cfgs/cifar10/hf_ws_tta.yaml")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="paper_results/hf_viz")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--n_show", type=int, default=4, help="Samples per corruption in confab grid")
    parser.add_argument("--ebm_steps", type=int, default=None)
    args, unknown = parser.parse_known_args()

    extra = list(unknown)
    if args.data_dir:
        extra.extend(["DATA_DIR", args.data_dir])
    if args.ebm_steps is not None:
        extra.extend(["EBM.STEPS", str(args.ebm_steps)])

    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)
    if not Path(args.cfg).is_file():
        print(f"Config not found: {args.cfg}")
        sys.exit(1)

    _load_cfg(args.cfg, extra)
    from core.config import cfg

    data_root = Path(args.data_dir or cfg.DATA_DIR)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from robustbench.model_zoo.enums import ThreatModel
    from robustbench.utils import load_model

    from core.adazoo.hf_ws_tta import (
        EnergyModel,
        WaveletAdapter,
        hf_asgld,
        _classifier_anchor,
    )

    base = load_model("Standard", cfg.CKPT_DIR, "cifar10", ThreatModel.corruptions).to(
        device
    )
    base.eval()
    energy = EnergyModel(base).to(device)
    energy.eval()
    wavelet = WaveletAdapter(levels=cfg.EBM.DWT_LEVELS, wave=cfg.EBM.WAVE)

    K = int(cfg.EBM.STEPS)
    alpha = float(cfg.EBM.SGLD_LR)
    r = float(cfg.EBM.PERTUB_BUDGET)
    beta = float(cfg.EBM.BASE_NOISE)
    gamma = float(cfg.EBM.LCS_WEIGHT)
    c0 = float(cfg.EBM.CONF_THRESH)
    s_star = float(cfg.EBM.COS_THRESH)
    fixed_noise = bool(cfg.EBM.FIXED_NOISE)

    off = cifar10c_severity_offset(args.severity)
    # Clean CIFAR-10 test (same index order as CIFAR-10-C)
    labels = torch.tensor(
        torchvision.datasets.CIFAR10(
            root=str(data_root), train=False, download=True
        ).targets
    )

    pool = list(range(0, 500))
    clean_pool = load_cifar10_clean_tensor(pool, data_root, device)
    lab_pool = labels[pool].to(device)
    ok_idx = pick_correct_indices(base, clean_pool, lab_pool, 80, device)
    show_idx = ok_idx[: args.n_show]

    global_idx = [off + int(i) for i in show_idx]
    clean_b = torch.stack([clean_pool[pool.index(int(si))] for si in show_idx], dim=0)

    # --- Fig 1: wavelet anatomy (first show index, gaussian noise) ---
    gn_path = data_root / "CIFAR-10-C" / "gaussian_noise.npy"
    if gn_path.is_file():
        clean1 = clean_pool[pool.index(int(show_idx[0])) : pool.index(int(show_idx[0])) + 1]
        corr1 = load_cifar10c_at_indices(
            data_root, "gaussian_noise", args.severity, [global_idx[0]], device
        )
        if corr1 is not None:
            fig_wavelet_anatomy(
                wavelet,
                clean1,
                corr1,
                out_dir / "hf_fig1_wavelet_anatomy.png",
            )
            print("Saved hf_fig1_wavelet_anatomy.png")

    # --- Per-corruption tensors + metrics ---
    per_corr_levels: dict[str, list[float]] = {}
    ll_rms: dict[str, float] = {}
    all_conf, all_cos = [], []
    fire_by_corr: list[float] = []
    row_data: list[tuple[str, list, list, list]] = []

    for corruption in CORRUPTION_TOPICS:
        xc = load_cifar10c_at_indices(
            data_root, corruption, args.severity, global_idx, device
        )
        if xc is None:
            print(f"  [skip] {corruption}")
            continue
        with torch.no_grad():
            _, logits, _ = energy(xc)
            y_hat = logits.argmax(dim=1)

        x_tilde = hf_asgld(
            energy_model=energy,
            x_test=xc,
            y_hat=y_hat,
            wavelet=wavelet,
            K=K,
            alpha=alpha,
            r=r,
            beta=beta,
            gamma=gamma,
            conf_threshold=c0,
            fixed_noise=fixed_noise,
        )

        with torch.no_grad():
            _, lf, pf = energy(x_tilde)
            f_bar = _classifier_anchor(energy, y_hat)
            conf = pf.max(dim=-1).values
            cos = F.cosine_similarity(lf, f_bar, dim=-1)
            all_conf.append(conf.cpu())
            all_cos.append(cos.cpu())
            passed = ((conf >= c0) & (cos >= s_star)).float().mean().item()
            fire_by_corr.append(passed)

            wavelet.ensure(device)
            yl_x, yh_x = wavelet.decompose(xc)
            yl_t, yh_t = wavelet.decompose(x_tilde)
            ll_rms[corruption] = (yl_x - yl_t).pow(2).mean().sqrt().item()
            per_corr_levels[corruption] = [
                (yh_t[ell] - yh_x[ell]).abs().mean().item()
                for ell in range(len(yh_x))
            ]

        mean_delta = (xc - x_tilde).abs().mean().item()
        row_data.append(
            (
                corruption,
                [clean_b[j] for j in range(clean_b.size(0))],
                [xc[j] for j in range(xc.size(0))],
                [x_tilde[j] for j in range(xc.size(0))],
            )
        )
        print(
            f"  {corruption:18s}  mean|x-x̃|={mean_delta:.4f}  "
            f"gate_pass={passed:.1%}"
        )

    if per_corr_levels:
        fig_hf_subband_edits(
            wavelet,
            per_corr_levels,
            ll_rms,
            out_dir / "hf_fig3_hf_subband_edits.png",
        )
        print("Saved hf_fig3_hf_subband_edits.png")

    if all_conf and len(all_conf) == len(fire_by_corr):
        fig_gate_panel(
            all_conf,
            all_cos,
            [r[0] for r in row_data],
            c0,
            s_star,
            fire_by_corr,
            out_dir / "hf_fig4_gate.png",
        )
        print("Saved hf_fig4_gate.png")

    # --- Fig 2: confabulation grid ---
    if row_data:
        n_show = len(row_data[0][1])
        n_cols = 1 + n_show * 3
        n_rows = len(row_data)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(2.05 * n_cols, 2.35 * n_rows + 0.65),
            squeeze=False,
        )
        fig.suptitle(
            "Confabulation quality — CIFAR-10-C corrupted | HF-ASGLD $\\tilde{x}_K$ | CIFAR-10 test clean",
            fontsize=11,
            fontweight="bold",
            y=0.995,
        )
        for ri, row in enumerate(row_data):
            fig_confabulation_row(
                ri,
                axes[ri],
                row[0],
                row[1],
                row[2],
                row[3],
                n_show,
            )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        p2 = out_dir / "hf_fig2_confabulation.png"
        fig.savefig(p2, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved hf_fig2_confabulation.png")

    print(f"\nAll figures in → {out_dir.resolve()}")


if __name__ == "__main__":
    main()
