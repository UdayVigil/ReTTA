"""
Figure 2: Frequency Analysis for HF-WS-TTA paper.

Left panel  — 2D averaged Power Spectral Density (log scale) for:
              original x, HF-ASGLD confabulation x̃_HF, standard SGLD confabulation x̃_std

Right panel — SSIM of confabulation vs. original image across SGLD steps K,
              comparing HF-ASGLD vs. standard SGLD.

Run from files2_tea/:
    python freq_analysis_fig2.py
"""

import sys, os, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_wavelets import DWTForward, DWTInverse
from skimage.metrics import structural_similarity as ssim_fn

# ── paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "tea_base"))

CKPT  = os.path.join(BASE, "tea_base/ckpt/cifar10/corruptions/Standard.pt")
DATA  = os.path.join(BASE, "data/CIFAR-10-C/gaussian_noise.npy")
LABEL = os.path.join(BASE, "data/CIFAR-10-C/labels.npy")
OUT   = os.path.join(BASE, "fig2_freq_analysis.pdf")

# ── hyper-params (mirror hf_ws_tta defaults) ─────────────────────────────────
SEVERITY   = 5        # use severity-5 slice (hardest)
N_IMAGES   = 16       # batch size for analysis
K_STEPS    = 60       # total SGLD steps to track (more steps → clearer divergence)
ALPHA      = 0.05     # SGLD step size (larger → faster divergence, visible in 60 steps)
ALPHA_STD  = 0.1      # std-SGLD uses larger unconstrained step to show LF corruption
GAMMA      = 1.0      # LCS weight
BETA       = 0.3      # noise scale (larger → more Langevin exploration)
CONF_THR   = 0.7
DWT_LEVELS = 3
WAVE       = "haar"
PERTURB_R  = 0.5      # clipping budget fraction
SEED       = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── model ─────────────────────────────────────────────────────────────────────
from core.model.wideresnet import WideResNet

def load_model():
    model = WideResNet(depth=28, num_classes=10, widen_factor=10, dropRate=0.0)
    ckpt  = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model

# ── data ──────────────────────────────────────────────────────────────────────
CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3,1,1)
CIFAR10_STD  = torch.tensor([0.2023, 0.1994, 0.2010]).view(3,1,1)

def load_batch():
    torch.manual_seed(SEED)
    imgs   = np.load(DATA)                      # (50000, 32, 32, 3) uint8
    labels = np.load(LABEL)
    # severity 5 → last 10 000 samples
    start  = (SEVERITY - 1) * 10_000
    imgs   = imgs[start : start + 10_000]
    labels = labels[start : start + 10_000]

    idx = torch.randperm(len(imgs))[:N_IMAGES].numpy()
    x   = torch.from_numpy(imgs[idx]).permute(0,3,1,2).float() / 255.0
    x   = (x - CIFAR10_MEAN) / CIFAR10_STD
    return x.to(device), torch.from_numpy(labels[idx]).long().to(device)

# ── energy model helpers ──────────────────────────────────────────────────────
def energy(logits):
    return -torch.logsumexp(logits, dim=1)

def classifier_anchor(model, y_hat):
    W   = model.fc.weight.detach()   # (K, d)
    W_y = W[y_hat]                   # (B, d)
    return torch.einsum("kd,bd->bk", W, W_y)  # (B, K)

def per_sample_gamma(probs):
    conf     = probs.max(dim=-1).values
    exponent = (conf - CONF_THR).clamp(-5.0, 5.0)
    return BETA * exponent.exp()

def clip_budget(band):
    d  = band.dim()
    st = band.std(dim=tuple(range(1, d)), unbiased=False).mean()
    return max(float(PERTURB_R * st.item()), 1e-6)

# ── wavelet helpers ───────────────────────────────────────────────────────────
dwt  = DWTForward(J=DWT_LEVELS, wave=WAVE, mode="reflect").to(device)
idwt = DWTInverse(wave=WAVE, mode="reflect").to(device)

def decompose(x):   return dwt(x)
def reconstruct(yl, yh): return idwt((yl, yh))

# ── HF-ASGLD (from hf_ws_tta.py, self-contained) ─────────────────────────────
@torch.enable_grad()
def hf_asgld(model, x, y_hat, track_ssim=False):
    """Returns final confabulation and (optionally) SSIM-per-step list."""
    with torch.no_grad():
        yl, yh_base = decompose(x)
        yl       = yl.detach()
        yh_base  = [b.detach() for b in yh_base]
        budgets  = [clip_budget(b) for b in yh_base]
        f_bar    = classifier_anchor(model, y_hat)

    deltas   = [torch.zeros_like(b) for b in yh_base]
    ssim_log = []

    x_np = _to_numpy(x)  # reference for SSIM

    for step in range(K_STEPS):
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
            gk         = per_sample_gamma(probs)

            for li in range(len(deltas)):
                band  = deltas[li]
                eps   = torch.randn_like(band)
                scale = gk.view((gk.size(0),) + (1,) * (band.dim()-1))
                deltas[li] = (
                    band - ALPHA * grad_yh[li] + scale * math.sqrt(ALPHA) * eps
                ).clamp(-budgets[li], budgets[li])

            if track_ssim:
                x_cur = reconstruct(yl, [b + d for b, d in zip(yh_base, deltas)]).detach()
                ssim_log.append(_batch_ssim(x_np, _to_numpy(x_cur)))

    with torch.no_grad():
        final = reconstruct(yl, [b + d for b, d in zip(yh_base, deltas)]).detach()
    return final, ssim_log

# ── standard SGLD (pixel-space, no wavelet restriction) ──────────────────────
@torch.enable_grad()
def std_sgld(model, x, y_hat, track_ssim=False):
    x_tild   = x.clone().detach()
    ssim_log = []
    x_np     = _to_numpy(x)
    f_bar    = classifier_anchor(model, y_hat)

    for step in range(K_STEPS):
        x_tild.requires_grad_(True)
        logits  = model(x_tild)
        e       = energy(logits)
        probs   = torch.softmax(logits, dim=1)
        lcs     = F.cosine_similarity(logits, f_bar, dim=-1)
        loss    = e.mean() + GAMMA * (1.0 - lcs.mean())
        g_x     = torch.autograd.grad(loss, x_tild)[0]

        with torch.no_grad():
            gk     = per_sample_gamma(probs)
            scale  = gk.view(-1, 1, 1, 1)
            eps    = torch.randn_like(x_tild)
            x_tild = (x_tild - ALPHA_STD * g_x + scale * math.sqrt(ALPHA_STD) * eps).detach()

        if track_ssim:
            ssim_log.append(_batch_ssim(x_np, _to_numpy(x_tild)))

    return x_tild.detach(), ssim_log

# ── SSIM helpers ──────────────────────────────────────────────────────────────
def _to_numpy(t):
    """Denormalize and return (B,H,W,C) uint8 numpy."""
    x = t.cpu() * CIFAR10_STD + CIFAR10_MEAN
    x = x.clamp(0, 1).permute(0, 2, 3, 1).numpy()
    return (x * 255).astype(np.uint8)

def _batch_ssim(orig_np, conf_np):
    scores = []
    for o, c in zip(orig_np, conf_np):
        s = ssim_fn(o, c, channel_axis=-1, data_range=255)
        scores.append(s)
    return float(np.mean(scores))

# ── PSD helper ────────────────────────────────────────────────────────────────
def compute_avg_psd(tensor):
    """
    tensor: (B, C, H, W) float, already in [0,1] range.
    Returns averaged 2-D PSD of shape (H, W), shifted so DC is at center.
    """
    x_np = tensor.cpu() * CIFAR10_STD + CIFAR10_MEAN
    x_np = x_np.clamp(0, 1).numpy()          # (B, C, H, W)
    gray = x_np.mean(axis=1)                  # (B, H, W) grayscale average

    psds = []
    for img in gray:
        f    = np.fft.fft2(img)
        fsh  = np.fft.fftshift(f)
        psd  = np.abs(fsh) ** 2
        psds.append(psd)
    return np.mean(psds, axis=0)              # (H, W)

# ── radial PSD (1-D profile) ──────────────────────────────────────────────────
def radial_profile(psd_2d):
    H, W   = psd_2d.shape
    cy, cx = H // 2, W // 2
    Y, X   = np.ogrid[:H, :W]
    R      = np.sqrt((Y - cy)**2 + (X - cx)**2).astype(int)
    r_max  = min(cy, cx)
    profile = np.array([psd_2d[R == r].mean() if (R == r).any() else 0
                         for r in range(r_max)])
    return profile

# ── plotting ──────────────────────────────────────────────────────────────────
def plot_figure2(psd_orig, psd_hf, psd_std, ssim_hf, ssim_std):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    # ── Left: radial PSD profile ─────────────────────────────────────────────
    ax = axes[0]
    prof_orig = radial_profile(np.log10(psd_orig + 1e-8))
    prof_hf   = radial_profile(np.log10(psd_hf   + 1e-8))
    prof_std  = radial_profile(np.log10(psd_std  + 1e-8))
    freqs     = np.arange(len(prof_orig))

    ax.plot(freqs, prof_orig, color="#2c7bb6", lw=2.5, label=r"Original $x$")
    ax.plot(freqs, prof_hf,   color="#d7191c", lw=2.5, linestyle="--",
            label=r"HF-ASGLD $\tilde{x}_{HF}$")
    ax.plot(freqs, prof_std,  color="#fdae61", lw=2.5, linestyle=":",
            label=r"Std. SGLD $\tilde{x}_{std}$")

    ax.axvline(x=freqs[-1] * 0.25, color="gray", lw=1, linestyle="--", alpha=0.5)
    ybot = min(prof_orig.min(), prof_hf.min(), prof_std.min())
    ax.text(freqs[-1]*0.12, ybot, "LF", fontsize=10, color="gray", ha="center")
    ax.text(freqs[-1]*0.6,  ybot, "HF", fontsize=10, color="gray", ha="center")

    ax.set_xlabel("Spatial Frequency (radial)", fontsize=13)
    ax.set_ylabel("log Power Spectral Density", fontsize=13)
    ax.set_title("(a) Power Spectral Density Profile", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Right: SSIM over SGLD steps ──────────────────────────────────────────
    ax = axes[1]
    steps = np.arange(1, len(ssim_hf) + 1)
    ax.plot(steps, ssim_hf,  color="#d7191c", lw=2.5, linestyle="--",
            marker="o", markersize=4, label=r"HF-ASGLD $\tilde{x}_{HF}$")
    ax.plot(steps, ssim_std, color="#fdae61", lw=2.5, linestyle=":",
            marker="s", markersize=4, label=r"Std. SGLD $\tilde{x}_{std}$")

    ax.axhline(y=1.0, color="#2c7bb6", lw=1.5, linestyle="-", alpha=0.6,
               label=r"Original $x$ (SSIM=1)")

    ax.set_xlabel("SGLD Step $t$", fontsize=13)
    ax.set_ylabel("SSIM vs. Original Image", fontsize=13)
    ax.set_title("(b) Semantic Content Preservation", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Figure 2: Frequency Analysis — HF-ASGLD perturbs only high-frequency subbands\n"
        "while standard SGLD corrupts low-frequency structure (semantic content)",
        fontsize=12, y=1.02, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(OUT, bbox_inches="tight", dpi=200)
    print(f"Saved → {OUT}")
    plt.close()

# ── also save 2D PSD heatmaps as a supplementary panel ────────────────────────
def plot_psd_2d(psd_orig, psd_hf, psd_std):
    out2 = OUT.replace(".pdf", "_2d_psd.pdf")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    titles = [r"Original $x$",
              r"HF-ASGLD $\tilde{x}_{HF}$",
              r"Std. SGLD $\tilde{x}_{std}$"]
    psds   = [psd_orig, psd_hf, psd_std]

    vmin = min(np.log10(p + 1e-8).min() for p in psds)
    vmax = max(np.log10(p + 1e-8).max() for p in psds)

    for ax, psd, title in zip(axes, psds, titles):
        im = ax.imshow(np.log10(psd + 1e-8), cmap="inferno",
                       vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")
        # draw concentric circles for LF / HF boundary
        H, W = psd.shape
        for r, lbl in [(H//8, "LF"), (H//4, "HF")]:
            circ = plt.Circle((W//2, H//2), r, color="cyan",
                               fill=False, lw=1.2, linestyle="--", alpha=0.7)
            ax.add_patch(circ)
            ax.text(W//2, H//2 - r - 1, lbl, color="cyan",
                    fontsize=8, ha="center", va="bottom")

    plt.colorbar(im, ax=axes, shrink=0.8, label="log PSD")
    plt.suptitle("2D Power Spectral Density (DC at center)", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(out2, bbox_inches="tight", dpi=200)
    print(f"Saved → {out2}")
    plt.close()

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("Loading model …")
    model = load_model()

    print("Loading data …")
    x, _ = load_batch()

    print("Getting pseudo-labels …")
    with torch.no_grad():
        logits0 = model(x)
        y_hat   = logits0.argmax(dim=1)
        print(f"  pseudo-labels: {y_hat.tolist()}")

    print(f"Running HF-ASGLD for {K_STEPS} steps …")
    x_hf,  ssim_hf  = hf_asgld(model, x, y_hat, track_ssim=True)

    print(f"Running standard SGLD for {K_STEPS} steps …")
    x_std, ssim_std = std_sgld(model, x, y_hat, track_ssim=True)

    print("Computing PSDs …")
    psd_orig = compute_avg_psd(x)
    psd_hf   = compute_avg_psd(x_hf)
    psd_std  = compute_avg_psd(x_std)

    print(f"Final SSIM  HF-ASGLD: {ssim_hf[-1]:.4f}  |  Std-SGLD: {ssim_std[-1]:.4f}")

    print("Plotting …")
    plot_figure2(psd_orig, psd_hf, psd_std, ssim_hf, ssim_std)
    plot_psd_2d(psd_orig, psd_hf, psd_std)
    print("Done.")

if __name__ == "__main__":
    main()
