"""
Visualization: One image at 5 severity levels of Gaussian noise.
For each severity, show:
  Col 0 : corrupted input x
  Col 1 : LL subband (low-frequency reconstruction, frozen throughout SGLD)
  Col 2–5: HF-perturbed x̃ at SGLD steps 1, 5, 15, 30

Layout  →  5 rows (severity 1–5)  ×  6 columns
Output  →  visualize_wavelet_sgld.pdf  +  visualize_wavelet_sgld_diff.pdf  (difference maps)

Run from files2_tea/:
    python visualize_wavelet_sgld.py
"""

import sys, os, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from pytorch_wavelets import DWTForward, DWTInverse

# ── paths ─────────────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "tea_base"))

CKPT  = os.path.join(BASE, "tea_base/ckpt/cifar10/corruptions/Standard.pt")
DATA  = os.path.join(BASE, "data/CIFAR-10-C/gaussian_noise.npy")
LABEL = os.path.join(BASE, "data/CIFAR-10-C/labels.npy")
OUT1  = os.path.join(BASE, "visualize_wavelet_sgld.pdf")
OUT2  = os.path.join(BASE, "visualize_wavelet_sgld_diff.pdf")

# ── config ────────────────────────────────────────────────────────────────────
SNAPSHOT_STEPS = [0, 5, 15, 30]   # SGLD steps to snapshot (0 = original x)
MAX_STEPS      = 30
ALPHA          = 0.05
GAMMA          = 1.0
BETA           = 0.3
CONF_THR       = 0.7
PERTURB_R      = 0.5
DWT_LEVELS     = 3
WAVE           = "haar"
IMG_IDX        = 7      # which image within each severity block to use (0–9999)
SEED           = 0

CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer",
                   "dog","frog","horse","ship","truck"]

CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3,1,1)
CIFAR10_STD  = torch.tensor([0.2023, 0.1994, 0.2010]).view(3,1,1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# ── model ─────────────────────────────────────────────────────────────────────
from core.model.wideresnet import WideResNet

def load_model():
    m = WideResNet(depth=28, num_classes=10, widen_factor=10, dropRate=0.0)
    ck = torch.load(CKPT, map_location="cpu")
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device)

# ── wavelet ───────────────────────────────────────────────────────────────────
dwt  = DWTForward(J=DWT_LEVELS, wave=WAVE, mode="reflect").to(device)
idwt = DWTInverse(wave=WAVE, mode="reflect").to(device)

def decompose(x):        return dwt(x)
def reconstruct(yl, yh): return idwt((yl, yh))

def ll_only_image(x):
    """Reconstruct image using only the LL subband (zero out all HF)."""
    yl, yh = decompose(x)
    yh_zero = [torch.zeros_like(b) for b in yh]
    return reconstruct(yl, yh_zero)

# ── energy / helpers ──────────────────────────────────────────────────────────
def energy(logits):
    return -torch.logsumexp(logits, dim=1)

def classifier_anchor(model, y_hat):
    W = model.fc.weight.detach()
    return torch.einsum("kd,bd->bk", W, W[y_hat])

def per_sample_gamma(probs):
    conf = probs.max(dim=-1).values
    return BETA * (conf - CONF_THR).clamp(-5, 5).exp()

def clip_budget(band):
    d = band.dim()
    st = band.std(dim=tuple(range(1, d)), unbiased=False).mean()
    return max(float(PERTURB_R * st.item()), 1e-6)

# ── HF-ASGLD with snapshots ───────────────────────────────────────────────────
@torch.enable_grad()
def hf_asgld_snapshots(model, x, snapshot_steps):
    """
    Run HF-ASGLD.  Returns:
        yl          : frozen LL tensor
        snapshots   : dict {step: x_tilde_tensor}  (step=0 is x itself)
        y_hat       : predicted class index (int)
        conf_hist   : confidence at each step
        energy_hist : energy at each step
    """
    torch.manual_seed(SEED)
    with torch.no_grad():
        logits0 = model(x)
        y_hat   = int(logits0.argmax(dim=1).item())
        yl, yh_base = decompose(x)
        yl       = yl.detach()
        yh_base  = [b.detach() for b in yh_base]
        budgets  = [clip_budget(b) for b in yh_base]
        f_bar    = classifier_anchor(model, torch.tensor([y_hat], device=device))

    deltas      = [torch.zeros_like(b) for b in yh_base]
    snapshots   = {}
    conf_hist   = []
    energy_hist = []

    if 0 in snapshot_steps:
        snapshots[0] = x.clone().detach()

    for step in range(1, MAX_STEPS + 1):
        yh_p   = [base + d for base, d in zip(yh_base, deltas)]
        x_tild = reconstruct(yl, yh_p).detach().requires_grad_(True)

        logits  = model(x_tild)
        e       = energy(logits)
        probs   = torch.softmax(logits, dim=1)
        lcs     = F.cosine_similarity(logits, f_bar, dim=-1)
        loss    = e.mean() + GAMMA * (1.0 - lcs.mean())
        g_x     = torch.autograd.grad(loss, x_tild)[0]

        with torch.no_grad():
            _, grad_yh = decompose(g_x)
            gk = per_sample_gamma(probs)

            for li in range(len(deltas)):
                band  = deltas[li]
                eps   = torch.randn_like(band)
                scale = gk.view((gk.size(0),) + (1,) * (band.dim()-1))
                deltas[li] = (
                    band - ALPHA * grad_yh[li] + scale * math.sqrt(ALPHA) * eps
                ).clamp(-budgets[li], budgets[li])

            conf_hist.append(float(probs.max(dim=-1).values.item()))
            energy_hist.append(float(e.item()))

            if step in snapshot_steps:
                x_snap = reconstruct(yl, [b + d for b, d in zip(yh_base, deltas)])
                snapshots[step] = x_snap.clone().detach()

    return yl, snapshots, y_hat, conf_hist, energy_hist

# ── tensor → displayable numpy (H,W,3) in [0,1] ──────────────────────────────
def to_display(t):
    """Denormalize a (1,C,H,W) tensor → (H,W,3) float32 in [0,1]."""
    img = t.squeeze(0).cpu() * CIFAR10_STD + CIFAR10_MEAN
    return img.clamp(0, 1).permute(1, 2, 0).numpy()

def diff_map(a, b, amplify=5.0):
    """Absolute difference between two display images, amplified."""
    return np.clip(np.abs(a.astype(float) - b.astype(float)) * amplify, 0, 1)

# ── load one image at a given severity ───────────────────────────────────────
def load_image(severity):
    imgs   = np.load(DATA)    # (50000,32,32,3)
    labels = np.load(LABEL)
    start  = (severity - 1) * 10_000
    raw    = imgs[start + IMG_IDX]          # (32,32,3) uint8
    label  = int(labels[start + IMG_IDX])
    x = torch.from_numpy(raw).permute(2,0,1).float() / 255.0
    x = (x - CIFAR10_MEAN) / CIFAR10_STD
    return x.unsqueeze(0).to(device), label

# ── main figure ───────────────────────────────────────────────────────────────
def build_figure(model):
    severities  = [1, 2, 3, 4, 5]
    snap_steps  = SNAPSHOT_STEPS          # [0, 5, 15, 30]
    col_labels  = (["Input $x$\n(corrupted)", "LL subband\n(frozen $c_{LL}$)"]
                   + [f"$\\tilde{{x}}_{{{s}}}$\n(step {s})" for s in snap_steps[1:]])
    n_rows = len(severities)
    n_cols = 2 + len(snap_steps) - 1      # input + LL + snapshots (skip step 0)

    fig = plt.figure(figsize=(2.8 * n_cols, 3.0 * n_rows))
    gs  = gridspec.GridSpec(n_rows, n_cols,
                            hspace=0.08, wspace=0.04,
                            left=0.08, right=0.99, top=0.93, bottom=0.02)

    # column headers
    for ci, lbl in enumerate(col_labels):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_title(lbl, fontsize=11, fontweight="bold", pad=6,
                     color="#d7191c" if ci >= 2 else
                     ("#1a6faf" if ci == 1 else "black"))

    all_data = {}   # severity → (yl, snapshots, y_hat, conf_hist, energy_hist)

    for ri, sev in enumerate(severities):
        print(f"  severity {sev} …", end=" ", flush=True)
        x, true_label = load_image(sev)

        yl, snaps, y_hat, conf_hist, energy_hist = hf_asgld_snapshots(
            model, x, set(snap_steps))
        all_data[sev] = (yl, snaps, y_hat, conf_hist, energy_hist, true_label)
        print(f"ŷ={CIFAR10_CLASSES[y_hat]}  E0={energy_hist[0]:.2f}  "
              f"E_final={energy_hist[-1]:.2f}  "
              f"conf={conf_hist[-1]:.3f}")

        x_ll = ll_only_image(x)

        # ── Col 0: corrupted input ────────────────────────────────────────────
        ax = fig.add_subplot(gs[ri, 0])
        ax.imshow(to_display(x), interpolation="nearest")
        ax.set_ylabel(f"Severity {sev}", fontsize=11, fontweight="bold",
                      rotation=90, labelpad=6)
        _clean_ax(ax)
        if ri == 0:
            ax.set_title(col_labels[0], fontsize=11, fontweight="bold", pad=6)

        # ── Col 1: LL subband ─────────────────────────────────────────────────
        ax = fig.add_subplot(gs[ri, 1])
        ax.imshow(to_display(x_ll), interpolation="nearest")
        # blue border to highlight it is frozen
        for spine in ax.spines.values():
            spine.set_edgecolor("#1a6faf")
            spine.set_linewidth(2.5)
        _clean_ax(ax)
        if ri == 0:
            ax.set_title(col_labels[1], fontsize=11, fontweight="bold",
                         pad=6, color="#1a6faf")

        # ── Cols 2+: SGLD snapshots (steps 5, 15, 30) ────────────────────────
        for ci, step in enumerate(snap_steps[1:], start=2):
            ax  = fig.add_subplot(gs[ri, ci])
            img = to_display(snaps[step])
            ax.imshow(img, interpolation="nearest")

            # show energy at this step
            e_val = energy_hist[step - 1]
            c_val = conf_hist[step - 1]
            ax.text(0.5, -0.04,
                    f"E={e_val:.1f}  c={c_val:.2f}",
                    transform=ax.transAxes, fontsize=7.5,
                    ha="center", va="top", color="#555555")

            # red border for perturbed images
            for spine in ax.spines.values():
                spine.set_edgecolor("#d7191c")
                spine.set_linewidth(1.5)
            _clean_ax(ax)
            if ri == 0:
                ax.set_title(col_labels[ci], fontsize=11,
                             fontweight="bold", pad=6, color="#d7191c")

    fig.suptitle(
        "HF-WS-TTA: Gaussian noise at 5 severity levels\n"
        "Blue = frozen $c_{LL}$ (low-freq, never perturbed)   "
        "Red = $\\tilde{x}_t$ after $t$ steps of HF-ASGLD",
        fontsize=12, fontweight="bold", y=0.975
    )
    fig.savefig(OUT1, bbox_inches="tight", dpi=220)
    print(f"\nSaved → {OUT1}")
    plt.close(fig)

    return all_data

# ── difference-map figure ─────────────────────────────────────────────────────
def build_diff_figure(all_data):
    """
    For each severity: show |x̃_t - x| × 5 amplified, across SGLD steps.
    This makes the HF-only perturbation structure visually obvious.
    """
    severities = sorted(all_data.keys())
    steps      = SNAPSHOT_STEPS[1:]        # 5, 15, 30
    n_rows     = len(severities)
    n_cols     = len(steps)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.0 * n_cols, 3.0 * n_rows),
                             gridspec_kw={"hspace": 0.05, "wspace": 0.04})

    col_titles = [f"$|\\tilde{{x}}_{{{s}}} - x|\\times 5$\n(step {s})"
                  for s in steps]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=11, fontweight="bold",
                              pad=6, color="#d7191c")

    for ri, sev in enumerate(severities):
        yl, snaps, y_hat, conf_hist, energy_hist, true_label = all_data[sev]
        x_orig = snaps[0]
        orig_d = to_display(x_orig)

        axes[ri, 0].set_ylabel(f"Severity {sev}", fontsize=11,
                               fontweight="bold", rotation=90, labelpad=6)

        for ci, step in enumerate(steps):
            ax   = axes[ri, ci]
            diff = diff_map(to_display(snaps[step]), orig_d, amplify=5.0)
            im   = ax.imshow(diff, cmap="hot", vmin=0, vmax=1,
                             interpolation="nearest")
            ax.text(0.5, 0.02,
                    f"max Δ={diff.max():.3f}",
                    transform=ax.transAxes, fontsize=8,
                    ha="center", va="bottom", color="white",
                    fontweight="bold")
            _clean_ax(ax)

    # shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap="hot",
                               norm=plt.Normalize(vmin=0, vmax=1/5))
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="Pixel change magnitude")

    fig.suptitle(
        "Difference maps: $|\\tilde{x}_t - x|$ (amplified ×5)\n"
        "Structure shows HF-ASGLD perturbs only texture, not global shape",
        fontsize=12, fontweight="bold"
    )
    fig.savefig(OUT2, bbox_inches="tight", dpi=220)
    print(f"Saved → {OUT2}")
    plt.close(fig)

# ── energy/confidence trace figure ───────────────────────────────────────────
def build_trace_figure(all_data):
    """Energy and confidence over SGLD steps for each severity."""
    out3 = OUT1.replace(".pdf", "_traces.pdf")
    severities = sorted(all_data.keys())
    colors     = plt.cm.RdYlBu_r(np.linspace(0.15, 0.85, len(severities)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for sev, col in zip(severities, colors):
        _, _, _, conf_hist, energy_hist, _ = all_data[sev]
        steps = np.arange(1, len(energy_hist) + 1)
        axes[0].plot(steps, energy_hist, color=col, lw=2,
                     label=f"Severity {sev}")
        axes[1].plot(steps, conf_hist,   color=col, lw=2,
                     label=f"Severity {sev}")

    # mark snapshot steps
    for s in SNAPSHOT_STEPS[1:]:
        for ax in axes:
            ax.axvline(s, color="gray", lw=0.8, linestyle="--", alpha=0.5)

    axes[0].set_xlabel("SGLD Step $t$", fontsize=12)
    axes[0].set_ylabel("Energy $E_{\\theta}(\\tilde{x}_t)$", fontsize=12)
    axes[0].set_title("(a) Energy decreases as chain converges",
                       fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9, framealpha=0.85)
    axes[0].grid(True, alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_xlabel("SGLD Step $t$", fontsize=12)
    axes[1].set_ylabel("Confidence $C(\\tilde{x}_t)$", fontsize=12)
    axes[1].set_title("(b) Confidence rises — justifying adaptive $\\Gamma_t$",
                       fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=9, framealpha=0.85)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # annotate snapshot steps on the top
    for s in SNAPSHOT_STEPS[1:]:
        axes[0].text(s, axes[0].get_ylim()[1], f" t={s}",
                     fontsize=7, color="gray", va="top")

    fig.suptitle(
        "SGLD chain dynamics across corruption severities (Gaussian noise)\n"
        "Dashed lines mark snapshot steps shown in main figure",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(out3, bbox_inches="tight", dpi=200)
    print(f"Saved → {out3}")
    plt.close(fig)

def _clean_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])

# ── entry point ───────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("Loading model …")
    model = load_model()

    print("Running HF-ASGLD across 5 severity levels …")
    all_data = build_figure(model)

    print("Building difference-map figure …")
    build_diff_figure(all_data)

    print("Building energy/confidence trace figure …")
    build_trace_figure(all_data)

    print("\nAll done. Files:")
    print(f"  {OUT1}")
    print(f"  {OUT2}")
    print(f"  {OUT1.replace('.pdf','_traces.pdf')}")

if __name__ == "__main__":
    main()
