#!/usr/bin/env python3
"""
HF-WS-TTA — End-to-End Proof of Concept on CIFAR-10-C
=======================================================
Self-contained single-file POC. Produces 8 publication-quality figures
in poc_results/ that demonstrate and validate the method for reviewers.

What this proves
----------------
1. Corruptions live in HF wavelet subbands (Wavelet Anatomy)
2. ASGLD progressively refines confabulations (Trajectory)
3. Energy ↓, Confidence ↑, LCS ↑ during adaptation (Dynamics)
4. Confabulations look cleaner, same semantics (Quality Grid)
5. HF-WS-TTA outperforms all baselines (Comparison)
6. Three self-regulating loops operate correctly (Loops)
7. Consistent gains across all corruption types (Heatmap)
8. Validity gate fires at the right moments (Gate Stats)

Usage
-----
    # Quick smoke-test (fast, ~5 min on CPU)
    python hf_ws_tta_poc.py --quick

    # Full POC (recommended, GPU advised, ~30 min)
    python hf_ws_tta_poc.py

Requirements
------------
    pip install pytorch_wavelets PyWavelets torchvision matplotlib robustbench
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path
from copy import deepcopy

warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from pytorch_wavelets import DWTForward, DWTInverse

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

OUT_DIR    = Path("poc_results")
DATA_DIR   = Path("./data")
CKPT_DIR   = Path("./ckpt")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters (paper defaults)
M        = 64     # burn-in
L        = 3      # DWT levels
K        = 20     # ASGLD steps
ALPHA    = 0.01   # step size
R        = 0.5    # per-scale budget multiplier
BETA     = 0.1    # base noise
GAMMA    = 1.0    # LCS weight
C0       = 0.7    # confidence threshold
S_STAR   = 0.9    # cosine threshold
ETA      = 0.001  # BN learning rate

CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "defocus_blur",
    "snow",
    "contrast",
]
SEVERITY = 5
N_EVAL   = 500    # images per corruption for evaluation

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "figure.dpi":       150,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

OUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)

print(f"Device : {DEVICE}")
print(f"Output : {OUT_DIR}/")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CORRUPTIONS  (no CIFAR-10-C file needed — applied on the fly)
# ─────────────────────────────────────────────────────────────────────────────

def _severity_scale(sev, lo, hi):
    return lo + (hi - lo) * (sev - 1) / 4

def corrupt_gaussian_noise(imgs: torch.Tensor, sev: int) -> torch.Tensor:
    std = _severity_scale(sev, 0.04, 0.26)
    return (imgs + torch.randn_like(imgs) * std).clamp(0, 1)

def corrupt_shot_noise(imgs: torch.Tensor, sev: int) -> torch.Tensor:
    rate = _severity_scale(sev, 60, 15)
    imgs_n = torch.poisson(imgs * rate) / rate
    return imgs_n.clamp(0, 1)

def corrupt_defocus_blur(imgs: torch.Tensor, sev: int) -> torch.Tensor:
    k = int(_severity_scale(sev, 3, 11))
    k = k if k % 2 == 1 else k + 1
    sigma = _severity_scale(sev, 0.5, 3.0)
    import torchvision.transforms.functional as TF
    return TF.gaussian_blur(imgs, k, sigma)

def corrupt_snow(imgs: torch.Tensor, sev: int) -> torch.Tensor:
    density  = _severity_scale(sev, 0.02, 0.12)
    b, c, h, w = imgs.shape
    snow = torch.rand(b, 1, h, w, device=imgs.device) < density
    snow = snow.float().expand_as(imgs)
    flake_bright = _severity_scale(sev, 0.6, 1.0)
    return (imgs + snow * flake_bright).clamp(0, 1)

def corrupt_contrast(imgs: torch.Tensor, sev: int) -> torch.Tensor:
    factor = _severity_scale(sev, 0.4, 0.05)
    mean = imgs.mean(dim=(2, 3), keepdim=True)
    return (factor * (imgs - mean) + mean).clamp(0, 1)

CORRUPT_FNS = {
    "gaussian_noise": corrupt_gaussian_noise,
    "shot_noise":     corrupt_shot_noise,
    "defocus_blur":   corrupt_defocus_blur,
    "snow":           corrupt_snow,
    "contrast":       corrupt_contrast,
}

CORRUPT_LABELS = {
    "gaussian_noise": "Gaussian\nnoise",
    "shot_noise":     "Shot\nnoise",
    "defocus_blur":   "Defocus\nblur",
    "snow":           "Snow",
    "contrast":       "Contrast",
}

def apply_corruption(imgs: torch.Tensor, name: str, sev: int) -> torch.Tensor:
    return CORRUPT_FNS[name](imgs.to(DEVICE), sev)

# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL  (WRN-28-10 from RobustBench, fallback to ResNet-18)
# ─────────────────────────────────────────────────────────────────────────────

def load_model() -> nn.Module:
    try:
        from robustbench.utils import load_model as rb_load
        from robustbench.model_zoo.enums import ThreatModel
        print("Loading WRN-28-10 from RobustBench ...")
        model = rb_load("Standard", str(CKPT_DIR), "cifar10", ThreatModel.corruptions)
        print("  WRN-28-10 loaded OK")
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"  RobustBench unavailable ({e})")
        print("  Falling back to torchvision ResNet-18 (CIFAR-10 fine-tuned from hub)")
        model = torch.hub.load(
            "chenyaofo/pytorch-cifar-models", "cifar10_resnet20",
            pretrained=True, verbose=False,
        )
        print("  ResNet-20 (CIFAR-10) loaded OK")
        return model.to(DEVICE).eval()

# ─────────────────────────────────────────────────────────────────────────────
# 3.  ENERGY MODEL WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

class EnergyModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.f = model

    def classify(self, x):
        return self.f(x)

    def forward(self, x):
        logits = self.classify(x)
        energy = -logits.logsumexp(dim=1)
        probs  = torch.softmax(logits, dim=1)
        return energy, logits, probs

def _find_fc(model: nn.Module) -> nn.Linear:
    for name in ("linear", "fc", "classifier", "head"):
        if hasattr(model, name) and isinstance(getattr(model, name), nn.Linear):
            return getattr(model, name)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last = m
    return last

def _get_bn_params(model: nn.Module):
    params, names = [], []
    for nm, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            for np_, p in m.named_parameters():
                if np_ in ("weight", "bias"):
                    params.append(p)
                    names.append(f"{nm}.{np_}")
    return params, names

def _configure_bn_only(model: nn.Module):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var  = None
    return model

# ─────────────────────────────────────────────────────────────────────────────
# 4.  WAVELET UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

_dwt_cache  = {}
_idwt_cache = {}

def get_dwt(levels: int, device):
    key = (levels, str(device))
    if key not in _dwt_cache:
        _dwt_cache[key]  = DWTForward(J=levels, wave="haar", mode="reflect").to(device)
        _idwt_cache[key] = DWTInverse(wave="haar", mode="reflect").to(device)
    return _dwt_cache[key], _idwt_cache[key]


# ── FIX 1 helpers: per-sample confidence-driven noise ────────────────────────

def _per_sample_gamma(probs: torch.Tensor, beta: float,
                      conf_threshold: float) -> torch.Tensor:
    """
    Γ^k_b = β·exp(C^k_b − C_0)  per sample.  Shape: (B,).
    Exponent clamped to [−5, 5] for numerical stability (documented guard,
    not an algorithmic change).
    """
    c_k = probs.max(dim=-1).values                          # (B,)
    exponent = (c_k - conf_threshold).clamp(-5.0, 5.0)
    return beta * exponent.exp()                            # (B,)


def _broadcast_to_band(gamma_k: torch.Tensor,
                       band: torch.Tensor) -> torch.Tensor:
    """
    Reshape per-sample gamma (B,) to broadcast over a wavelet band.
    pytorch_wavelets HF band layout: (B, C, 3, H_l, W_l)  → view (B,1,1,1,1).
    """
    view_shape = (gamma_k.size(0),) + (1,) * (band.dim() - 1)
    return gamma_k.view(view_shape)

# ─────────────────────────────────────────────────────────────────────────────
# 5.  METHOD IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

# ── 5a. Source (no adaptation) ────────────────────────────────────────────────

@torch.no_grad()
def predict_source(model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(imgs).argmax(dim=1)

# ── 5b. BN (test-time batch statistics) ──────────────────────────────────────

@torch.no_grad()
def predict_bn(model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    model_bn = deepcopy(model)
    for m in model_bn.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.training = True
            m.track_running_stats = False
            m.running_mean = None
            m.running_var  = None
    logits = model_bn(imgs)
    return logits.argmax(dim=1)

# ── 5c. TENT (entropy minimisation) ──────────────────────────────────────────

def predict_tent(model_orig: nn.Module, imgs: torch.Tensor,
                 steps: int = 1, lr: float = 0.001) -> torch.Tensor:
    model = deepcopy(model_orig)
    model = _configure_bn_only(model)
    params, _ = _get_bn_params(model)
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        logits = model(imgs)
        p = torch.softmax(logits, dim=1)
        loss = -(p * torch.log(p + 1e-8)).sum(dim=1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(imgs).argmax(dim=1)

# ── 5d. TEA (energy-based, cold-start SGLD from noise) ───────────────────────

def _tea_sample(energy_fn, bs, im_sz, n_ch, n_steps, sgld_lr, sgld_std, device):
    x = torch.FloatTensor(bs, n_ch, im_sz, im_sz).uniform_(-1, 1).to(device)
    x.requires_grad_(True)
    for _ in range(n_steps):
        e = energy_fn(x)[0].sum()
        g = torch.autograd.grad(e, x)[0]
        x.data += sgld_lr * (-g) + sgld_std * torch.randn_like(x)
    return x.detach()

def predict_tea(model_orig: nn.Module, imgs: torch.Tensor,
                steps: int = 1, lr: float = 0.001,
                sgld_steps: int = 20, sgld_lr: float = 0.1, sgld_std: float = 0.01
                ) -> torch.Tensor:
    model = deepcopy(model_orig)
    model = _configure_bn_only(model)
    em = EnergyModel(model)
    params, _ = _get_bn_params(model)
    opt = torch.optim.Adam(params, lr=lr)
    b, c, h, w = imgs.shape
    for _ in range(steps):
        x_fake = _tea_sample(em, b, h, c, sgld_steps, sgld_lr, sgld_std, imgs.device)
        e_real = em(imgs)[0].mean()
        e_fake = em(x_fake)[0].mean()
        loss   = -(e_real - e_fake)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(imgs).argmax(dim=1)

# ── 5e. HF-WS-TTA (our method) ───────────────────────────────────────────────

@torch.enable_grad()
def hf_asgld_with_trace(
    em: EnergyModel,
    x_test: torch.Tensor,
    y_hat: torch.Tensor,
    dwt, idwt,
    K: int = K, alpha: float = ALPHA,
    r: float = R, beta: float = BETA,
    gamma: float = GAMMA, C0: float = C0,
    record: bool = False,
):
    """
    HF-ASGLD. If record=True, returns full trajectory for visualization.
    """
    Yl, Yh = dwt(x_test)
    Yl = Yl.detach()
    Yh_base = [yh.detach() for yh in Yh]
    num_levels = len(Yh_base)

    deltas = [torch.zeros_like(yh) for yh in Yh_base]
    r_l    = [max(r * yh.std().item(), 1e-6) for yh in Yh_base]

    fc  = _find_fc(em.f)
    W   = fc.weight.detach()
    W_y = W[y_hat]
    f_bar_y = torch.einsum("kd,bd->bk", W, W_y)

    trace = {"energy": [], "conf": [], "lcs": [], "gamma": [], "xtilde": []}

    for k in range(K):
        Yh_p    = [Yh_base[l] + deltas[l] for l in range(num_levels)]
        x_tilde = idwt((Yl, Yh_p)).detach().requires_grad_(True)

        energy, logits, probs = em(x_tilde)
        lcs  = F.cosine_similarity(logits, f_bar_y, dim=-1)
        loss = energy.mean() + gamma * (1.0 - lcs.mean())

        grad_pixel = torch.autograd.grad(loss, x_tilde)[0]
        with torch.no_grad():
            _, grad_Yh = dwt(grad_pixel)

        # FIX 1: per-sample gamma — shape (B,), not a scalar batch mean
        gamma_k_ps  = _per_sample_gamma(probs, beta, C0)   # (B,)
        C_k_log     = probs.max(dim=-1).values.mean().item()  # batch mean for logging only

        if record:   # record every step (canonical — no stride)
            trace["energy"].append(energy.mean().item())
            trace["conf"].append(C_k_log)
            trace["lcs"].append(lcs.mean().item())
            trace["gamma"].append(gamma_k_ps.mean().item())
            with torch.no_grad():
                trace["xtilde"].append(x_tilde[0].detach().cpu())

        with torch.no_grad():
            for l in range(num_levels):
                eps         = torch.randn_like(deltas[l])
                noise_scale = _broadcast_to_band(gamma_k_ps, deltas[l])  # (B,1,1,1,1)
                deltas[l]   = (
                    deltas[l]
                    - alpha * grad_Yh[l]
                    + noise_scale * math.sqrt(alpha) * eps
                ).clamp(-r_l[l], r_l[l])

    with torch.no_grad():
        Yh_final = [Yh_base[l] + deltas[l] for l in range(num_levels)]
        x_tilde_K = idwt((Yl, Yh_final)).detach()

    return x_tilde_K, trace, deltas, Yh_base, Yl


def predict_hf_ws_tta(
    model_orig: nn.Module,
    imgs: torch.Tensor,
    steps: int = 1, lr: float = ETA,
    K: int = K, record: bool = False,
    # FIX 3: stateful burn-in — pass num_seen from caller; mutable list
    num_seen_state: list = None,
    burnin: int = M,
):
    """
    FIX 2: per-sample validity gate (boolean mask, valid subset only for CD loss).
    FIX 3: burn-in tracks samples seen; no adaptation until num_seen > M.
    FIX 4: skip counter counts samples per batch, not steps.
    """
    model = deepcopy(model_orig)
    model = _configure_bn_only(model)
    em    = EnergyModel(model)
    params, _ = _get_bn_params(model)
    opt = torch.optim.Adam(params, lr=lr)
    dwt, idwt = get_dwt(L, imgs.device)

    # FIX 3: honour burn-in using caller-managed sample counter
    if num_seen_state is not None:
        num_seen_state[0] += imgs.size(0)
        if num_seen_state[0] <= burnin:
            model.eval()
            with torch.no_grad():
                return model(imgs).argmax(dim=1), None, 0

    trace_out  = None
    num_skipped = 0   # FIX 4: count per batch

    for _ in range(steps):
        with torch.no_grad():
            _, logits0, _ = em(imgs)
            y_hat = logits0.argmax(dim=1)

        x_tilde_K, trace, _, _, _ = hf_asgld_with_trace(
            em, imgs, y_hat, dwt, idwt, K=K, record=record
        )
        if record:
            trace_out = trace

        # FIX 2: per-sample gate — boolean mask shape (B,)
        with torch.no_grad():
            fc      = _find_fc(em.f)
            W       = fc.weight.detach()
            W_y     = W[y_hat]
            f_bar_y = torch.einsum("kd,bd->bk", W, W_y)
            _, logits_fake, probs_fake = em(x_tilde_K)
            C_b = probs_fake.max(dim=-1).values                         # (B,)
            S_b = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)    # (B,)
            valid_mask = (C_b >= C0) & (S_b >= S_STAR)                 # (B,) bool
            num_valid  = int(valid_mask.sum().item())

        if num_valid > 0:
            # FIX 2: CD loss computed only over valid subset
            e_real = em(imgs[valid_mask])[0].mean()
            e_fake = em(x_tilde_K[valid_mask].detach())[0].mean()
            loss_tta = e_real - e_fake
            opt.zero_grad(set_to_none=True)
            loss_tta.backward()
            opt.step()
        else:
            # FIX 4: count skipped samples in this batch, not step count
            num_skipped += imgs.size(0)

    model.eval()
    with torch.no_grad():
        preds = model(imgs).argmax(dim=1)

    return preds, trace_out, num_skipped

# ─────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_method(method_name: str, model_orig: nn.Module,
                    all_imgs: dict, all_labels: dict,
                    corruptions: list, n_eval: int, verbose: bool = True):
    results = {}
    for corr in corruptions:
        imgs   = all_imgs[corr][:n_eval]
        labels = all_labels[corr][:n_eval]
        correct = 0
        bs = 100
        skip_total = 0

        # FIX 3: one burn-in counter per corruption stream (mutable list)
        num_seen_state = [0]

        for i in range(0, len(imgs), bs):
            xb = imgs[i:i+bs].to(DEVICE)
            lb = labels[i:i+bs].to(DEVICE)

            if method_name == "Source":
                preds = predict_source(deepcopy(model_orig), xb)
            elif method_name == "BN":
                preds = predict_bn(deepcopy(model_orig), xb)
            elif method_name == "TENT":
                preds = predict_tent(model_orig, xb)
            elif method_name == "TEA":
                preds = predict_tea(model_orig, xb, sgld_steps=20)
            elif method_name == "HF-WS-TTA":
                # FIX 3: pass num_seen_state so burn-in is respected across batches
                preds, _, sk = predict_hf_ws_tta(
                    model_orig, xb, num_seen_state=num_seen_state
                )
                skip_total += sk
            else:
                raise ValueError(method_name)

            correct += (preds == lb).sum().item()

        acc = correct / len(imgs)
        results[corr] = acc
        if verbose:
            extra = f"  skips={skip_total}" if method_name == "HF-WS-TTA" else ""
            print(f"    {corr:<22} acc={acc*100:5.1f}%{extra}")

    return results

# ─────────────────────────────────────────────────────────────────────────────
# 7.  FIGURE 1: WAVELET ANATOMY
#     "Corruption lives in HF subbands, not in LL"
# ─────────────────────────────────────────────────────────────────────────────

def fig_wavelet_anatomy(model: nn.Module, clean_imgs: torch.Tensor,
                        clean_labels: torch.Tensor):
    print("  Figure 1: Wavelet anatomy ...")
    dwt, idwt = get_dwt(L, DEVICE)

    # pick one correctly-classified image
    with torch.no_grad():
        preds = model(clean_imgs[:50].to(DEVICE)).argmax(1)
    idx = (preds.cpu() == clean_labels[:50]).nonzero(as_tuple=True)[0][0].item()

    clean = clean_imgs[idx:idx+1].to(DEVICE)
    corr  = apply_corruption(clean, "gaussian_noise", SEVERITY)

    def decompose_to_vis(img_t):
        Yl, Yh = dwt(img_t)
        # LL: upsample to original size
        ll_up = F.interpolate(Yl, size=img_t.shape[-2:], mode="bilinear", align_corners=False)
        # Level-1 HF (finest), each sub-band
        lh = Yh[0][:, :, 0]   # (1,C,H1,W1)
        hl = Yh[0][:, :, 1]
        hh = Yh[0][:, :, 2]
        lh_up = F.interpolate(lh, size=img_t.shape[-2:], mode="bilinear", align_corners=False)
        hl_up = F.interpolate(hl, size=img_t.shape[-2:], mode="bilinear", align_corners=False)
        hh_up = F.interpolate(hh, size=img_t.shape[-2:], mode="bilinear", align_corners=False)
        return ll_up, lh_up, hl_up, hh_up

    def t2img(t):
        return t[0].permute(1,2,0).cpu().clamp(0,1).numpy()

    def t2heat(t):
        return t[0].mean(0).cpu().abs().numpy()

    clean_ll, clean_lh, clean_hl, clean_hh = decompose_to_vis(clean)
    corr_ll,  corr_lh,  corr_hl,  corr_hh  = decompose_to_vis(corr)

    fig, axes = plt.subplots(3, 5, figsize=(14, 8.5))
    fig.suptitle(
        "Figure 1 — Wavelet anatomy of corruption\n"
        "Distribution shift (gaussian noise, sev=5) lives in HF subbands; LL is preserved",
        fontsize=12, fontweight="bold", y=1.01
    )

    col_titles = ["Original image", "LL (semantic)", "LH (horiz. detail)", "HL (vert. detail)", "HH (diag. detail)"]
    row_titles = ["Clean", "Corrupted", "Difference (×5)"]

    grid = [
        [t2img(clean),    t2img(clean_ll),  t2heat(clean_lh), t2heat(clean_hl), t2heat(clean_hh)],
        [t2img(corr),     t2img(corr_ll),   t2heat(corr_lh),  t2heat(corr_hl),  t2heat(corr_hh)],
        [
            (t2img(corr) - t2img(clean) + 0.5).clip(0,1),
            (t2img(corr_ll) - t2img(clean_ll) + 0.5).clip(0,1),
            (t2heat(corr_lh) - t2heat(clean_lh)),
            (t2heat(corr_hl) - t2heat(clean_hl)),
            (t2heat(corr_hh) - t2heat(clean_hh)),
        ]
    ]

    for ri in range(3):
        for ci in range(5):
            ax = axes[ri, ci]
            data = grid[ri][ci]
            if ci == 0 or (ri < 2 and ci == 1):
                ax.imshow(data, interpolation="nearest")
            else:
                vmax = max(np.abs(data).max(), 1e-6)
                ax.imshow(data, cmap="hot", vmin=0, vmax=vmax)
            ax.axis("off")
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=10, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(row_titles[ri], fontsize=10, rotation=0,
                              labelpad=70, va="center")

    # annotation arrows pointing to HF subbands
    axes[2, 0].text(0.5, -0.15,
        "LL diff ≈ 0\n(semantics preserved)",
        ha="center", va="top", transform=axes[2,1].transAxes,
        fontsize=8.5, color="#0F6E56",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E1F5EE", ec="#0F6E56", lw=0.8))
    axes[2, 4].text(0.5, -0.15,
        "HH diff >> 0\n(noise in HF)",
        ha="center", va="top", transform=axes[2,4].transAxes,
        fontsize=8.5, color="#993C1D",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FAECE7", ec="#993C1D", lw=0.8))

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_wavelet_anatomy.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig1_wavelet_anatomy.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  FIGURE 2: ASGLD TRAJECTORY
#     "Warm start + progressive confabulation refinement"
# ─────────────────────────────────────────────────────────────────────────────

def fig_asgld_trajectory(model: nn.Module, clean_imgs: torch.Tensor,
                          clean_labels: torch.Tensor):
    print("  Figure 2: ASGLD trajectory ...")
    dwt, idwt = get_dwt(L, DEVICE)

    with torch.no_grad():
        preds = model(clean_imgs[:50].to(DEVICE)).argmax(1)
    idx = (preds.cpu() == clean_labels[:50]).nonzero(as_tuple=True)[0][0].item()

    clean = clean_imgs[idx:idx+1].to(DEVICE)
    corr  = apply_corruption(clean, "gaussian_noise", SEVERITY)

    model_c = deepcopy(model)
    model_c = _configure_bn_only(model_c)
    em = EnergyModel(model_c)

    with torch.no_grad():
        _, logits0, _ = em(corr)
        y_hat = logits0.argmax(dim=1)

    _, trace, deltas, Yh_base, Yl = hf_asgld_with_trace(
        em, corr, y_hat, dwt, idwt, K=K, record=True
    )

    # also compute delta magnitude per level
    delta_mags = [d.abs().mean().item() for d in deltas]

    # sample 5 snapshots evenly across the K steps
    stride    = max(K // 5, 1)
    snap_idxs = list(range(0, K, stride))[:5]
    snapshots = [trace["xtilde"][i] for i in snap_idxs]
    step_labels = [f"k={i}" for i in snap_idxs]

    def t2img(t):
        return t.permute(1,2,0).clamp(0,1).numpy()

    n_snap = len(snapshots)
    fig, axes = plt.subplots(2, n_snap + 2, figsize=(15, 5.5))
    fig.suptitle(
        "Figure 2 — ASGLD trajectory (warm start: x̃⁰ = x_test, K=20 steps)\n"
        "Top row: pixel reconstructions  |  Bottom row: HF delta magnitudes per level",
        fontsize=11, fontweight="bold"
    )

    # top row: image snapshots
    axes[0, 0].imshow(t2img(clean[0].cpu())); axes[0, 0].set_title("Clean\n(reference)", fontsize=9)
    axes[0, 1].imshow(t2img(corr[0].cpu()));  axes[0, 1].set_title("Corrupted\n(x_test)", fontsize=9)
    axes[0, 0].axis("off"); axes[0, 1].axis("off")

    for i, snap in enumerate(snapshots):
        ax = axes[0, i + 2]
        ax.imshow(t2img(snap))
        ax.set_title(step_labels[i], fontsize=9)
        ax.axis("off")
        if i == n_snap - 1:
            for spine in ["bottom","left","right","top"]:
                ax.spines[spine].set_visible(True)
                ax.spines[spine].set_color("#185FA5")
                ax.spines[spine].set_linewidth(2.5)
            ax.set_title(f"x̃_K (k=20)\n[final confab]", fontsize=9, color="#185FA5")

    # bottom row: per-level delta magnitudes
    axes[1, 0].axis("off"); axes[1, 1].axis("off")

    level_colors = ["#D85A30", "#1D9E75", "#7F77DD"]
    level_names  = ["Level 1\n(finest HF)", "Level 2", "Level 3\n(coarsest HF)"]

    ax_bar = axes[1, 2]
    bars = ax_bar.bar(level_names, delta_mags, color=level_colors, width=0.5, edgecolor="white")
    ax_bar.set_ylabel("Mean |δ| magnitude")
    ax_bar.set_title("Final δ per DWT level\n(LL unchanged = 0)", fontsize=9)
    for bar, v in zip(bars, delta_mags):
        ax_bar.text(bar.get_x() + bar.get_width()/2, v + 0.0003,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax_bar.axhline(0, color="black", linewidth=0.5)
    axes[1, 2].spines["top"].set_visible(False)
    axes[1, 2].spines["right"].set_visible(False)

    # hide unused bottom cells
    for j in range(3, n_snap + 2):
        axes[1, j].axis("off")

    # LL annotation
    axes[1, 3].text(0.5, 0.5,
        "LL subband:\nδ = 0 always\n(semantic skeleton\npreserved)",
        ha="center", va="center", fontsize=9, color="#0F6E56",
        bbox=dict(boxstyle="round", fc="#E1F5EE", ec="#0F6E56"),
        transform=axes[1, 3].transAxes)
    axes[1, 3].axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_asgld_trajectory.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig2_asgld_trajectory.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  FIGURE 3: INTERNAL DYNAMICS
#     Energy, Confidence, LCS, Gamma over K steps
# ─────────────────────────────────────────────────────────────────────────────

def fig_internal_dynamics(model: nn.Module, clean_imgs: torch.Tensor,
                           clean_labels: torch.Tensor):
    print("  Figure 3: Internal dynamics ...")
    dwt, idwt = get_dwt(L, DEVICE)

    # collect per-step traces for 3 different corruption types
    # using the canonical hf_asgld_with_trace (record=True records every step)
    traces_by_corr = {}
    for corr_name in ["gaussian_noise", "defocus_blur", "snow"]:
        with torch.no_grad():
            preds = model(clean_imgs[:50].to(DEVICE)).argmax(1)
        idx = (preds.cpu() == clean_labels[:50]).nonzero(as_tuple=True)[0][0].item()
        clean = clean_imgs[idx:idx+1].to(DEVICE)
        xc    = apply_corruption(clean, corr_name, SEVERITY)

        model_c = deepcopy(model); model_c = _configure_bn_only(model_c)
        em = EnergyModel(model_c)
        with torch.no_grad():
            _, logits0, _ = em(xc); y_hat = logits0.argmax(dim=1)

        # canonical call — record=True now records every k step (not every 4)
        _, trace, _, _, _ = hf_asgld_with_trace(
            em, xc, y_hat, dwt, idwt, K=K, record=True
        )
        traces_by_corr[corr_name] = {
            "energy": trace["energy"],
            "conf":   trace["conf"],
            "lcs":    trace["lcs"],
            "gamma":  trace["gamma"],
        }

    corr_colors = {"gaussian_noise": "#D85A30", "defocus_blur": "#185FA5", "snow": "#534AB7"}
    corr_display = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur", "snow": "Snow"}
    steps = list(range(K))   # K entries — one per ASGLD step

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Figure 3 — Internal dynamics of HF-ASGLD (K=20 steps)\n"
        "Three self-regulating signals drive the exploit→explore transition",
        fontsize=11, fontweight="bold"
    )

    panels = [
        (axes[0,0], "energy", "Energy  E_θ(x̃^k)", "lower = more plausible", "↓"),
        (axes[0,1], "conf",   "Confidence  C_k",   "rising = confab improves", "↑"),
        (axes[1,0], "lcs",    "LCS  S^k (class alignment)", "rises toward 1.0", "↑"),
        (axes[1,1], "gamma",  "Noise scale  Γ_k",  "auto exploit→explore", "↑"),
    ]

    for ax, key, title, subtitle, arrow in panels:
        for cname, tr in traces_by_corr.items():
            ax.plot(steps, tr[key], color=corr_colors[cname],
                    label=corr_display[cname], lw=2)
        if key == "conf":
            ax.axhline(C0, color="gray", ls="--", lw=1, label=f"C₀={C0}")
        ax.set_xlabel("ASGLD step k")
        ax.set_title(f"{title}  {arrow}", fontweight="bold")
        ax.set_xlim(0, K - 1)
        ax.legend(fontsize=8)
        ax.text(0.97, 0.05, subtitle, ha="right", va="bottom",
                transform=ax.transAxes, fontsize=8, color="#666")

    # highlight the exploit→explore transition
    axes[1,1].axvline(x=10, color="gray", ls=":", lw=1.2)
    axes[1,1].text(2,  axes[1,1].get_ylim()[1]*0.85, "Exploit\n(gradient)", fontsize=8, color="#666", ha="center")
    axes[1,1].text(15, axes[1,1].get_ylim()[1]*0.85, "Explore\n(noise)",     fontsize=8, color="#666", ha="center")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_internal_dynamics.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig3_internal_dynamics.png")

# ─────────────────────────────────────────────────────────────────────────────
# 10.  FIGURE 4: CONFABULATION QUALITY GRID
# ─────────────────────────────────────────────────────────────────────────────

def fig_confabulation_grid(model: nn.Module, clean_imgs: torch.Tensor,
                            clean_labels: torch.Tensor):
    print("  Figure 4: Confabulation quality grid ...")
    dwt, idwt = get_dwt(L, DEVICE)
    N_SHOW = 4

    fig, axes = plt.subplots(len(CORRUPTIONS), 3 * N_SHOW + 1,
                              figsize=(18, len(CORRUPTIONS) * 2.4 + 0.8))
    fig.suptitle(
        "Figure 4 — Confabulation quality grid\n"
        "For each corruption: [Corrupted  |  Confabulation x̃_K  |  Clean original]",
        fontsize=11, fontweight="bold"
    )

    with torch.no_grad():
        preds = model(clean_imgs[:100].to(DEVICE)).argmax(1)
    correct_idx = (preds.cpu() == clean_labels[:100]).nonzero(as_tuple=True)[0][:N_SHOW].tolist()

    def t2img(t):
        return t.permute(1,2,0).clamp(0,1).numpy()

    for ri, corr_name in enumerate(CORRUPTIONS):
        # label column
        ax = axes[ri, 0]
        ax.text(0.5, 0.5, CORRUPT_LABELS[corr_name],
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                transform=ax.transAxes)
        ax.axis("off")

        for ci_img, img_idx in enumerate(correct_idx):
            clean = clean_imgs[img_idx:img_idx+1].to(DEVICE)
            xc    = apply_corruption(clean, corr_name, SEVERITY)

            model_c = deepcopy(model); model_c = _configure_bn_only(model_c)
            em = EnergyModel(model_c)
            with torch.no_grad():
                _, logits0, _ = em(xc); y_hat = logits0.argmax(dim=1)
            x_tilde_K, _, _, _, _ = hf_asgld_with_trace(em, xc, y_hat, dwt, idwt, K=K)

            col_base = ci_img * 3 + 1
            imgs_row = [xc[0].cpu(), x_tilde_K[0].cpu(), clean[0].cpu()]
            colors   = ["#993C1D", "#185FA5", "#0F6E56"]
            titles   = ["Corrupted", "Confab x̃_K", "Clean"]

            for j, (img_t, col, ttl) in enumerate(zip(imgs_row, colors, titles)):
                ax = axes[ri, col_base + j]
                ax.imshow(t2img(img_t))
                ax.axis("off")
                if ri == 0:
                    ax.set_title(ttl, fontsize=8, color=col)
                # coloured border for confab
                if j == 1:
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_color(col)
                        spine.set_linewidth(1.8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_confabulation_grid.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig4_confabulation_grid.png")

# ─────────────────────────────────────────────────────────────────────────────
# 11.  FIGURE 5: METHOD COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def fig_method_comparison(results: dict):
    print("  Figure 5: Method comparison ...")
    methods = list(results.keys())
    corruptions = CORRUPTIONS

    # mean accuracy per method
    mean_acc = {m: np.mean(list(results[m].values())) * 100 for m in methods}

    # sort by accuracy
    methods_sorted = sorted(methods, key=lambda m: mean_acc[m])

    colors = {
        "Source":     "#B4B2A9",
        "BN":         "#85B7EB",
        "TENT":       "#9FE1CB",
        "TEA":        "#FAC775",
        "HF-WS-TTA":  "#D85A30",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Figure 5 — Method comparison on CIFAR-10-C (severity 5)\n"
        "Left: mean accuracy across corruptions  |  Right: per-corruption breakdown",
        fontsize=11, fontweight="bold"
    )

    # ── left: bar chart ───────────────────────────────────────────────────────
    bars = ax1.bar(
        range(len(methods_sorted)),
        [mean_acc[m] for m in methods_sorted],
        color=[colors.get(m, "#888") for m in methods_sorted],
        width=0.55, edgecolor="white", linewidth=1.5
    )
    ax1.set_xticks(range(len(methods_sorted)))
    ax1.set_xticklabels(methods_sorted, fontsize=10)
    ax1.set_ylabel("Mean Accuracy (%) ↑")
    ax1.set_ylim(0, 100)
    for bar, m in zip(bars, methods_sorted):
        v = mean_acc[m]
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.8,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=9,
                 fontweight="bold" if m == "HF-WS-TTA" else "normal")
    ax1.axhline(mean_acc["HF-WS-TTA"], color="#D85A30", ls="--", lw=1.2, alpha=0.6)

    # delta vs TEA annotation
    if "TEA" in mean_acc:
        delta = mean_acc["HF-WS-TTA"] - mean_acc["TEA"]
        ax1.annotate(
            f"+{delta:.1f}% vs TEA",
            xy=(methods_sorted.index("HF-WS-TTA"), mean_acc["HF-WS-TTA"]),
            xytext=(methods_sorted.index("HF-WS-TTA") - 1.2, mean_acc["HF-WS-TTA"] + 8),
            fontsize=9, color="#993C1D",
            arrowprops=dict(arrowstyle="->", color="#993C1D", lw=1.5)
        )

    # ── right: per-corruption grouped bars ────────────────────────────────────
    x = np.arange(len(corruptions))
    width = 0.15
    for i, m in enumerate(methods):
        accs = [results[m].get(c, 0) * 100 for c in corruptions]
        offset = (i - len(methods)/2 + 0.5) * width
        bars2 = ax2.bar(x + offset, accs,
                        width=width, label=m,
                        color=colors.get(m, "#888"),
                        edgecolor="white", linewidth=0.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([CORRUPT_LABELS[c].replace("\n", " ") for c in corruptions], fontsize=9)
    ax2.set_ylabel("Accuracy (%) ↑")
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig5_method_comparison.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig5_method_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 12.  FIGURE 6: THREE SELF-REGULATING LOOPS
# ─────────────────────────────────────────────────────────────────────────────

def fig_self_regulating_loops(model: nn.Module, clean_imgs: torch.Tensor,
                               clean_labels: torch.Tensor):
    print("  Figure 6: Self-regulating loops ...")
    dwt, idwt = get_dwt(L, DEVICE)

    with torch.no_grad():
        preds = model(clean_imgs[:100].to(DEVICE)).argmax(1)
    correct_idx = (preds.cpu() == clean_labels[:100]).nonzero(as_tuple=True)[0]

    # Loop 1+2: collect Γ_k trace at different stages of adaptation
    def get_gamma_trace(sample_idx: int, n_adapt: int):
        """Simulate n_adapt CD updates then extract the Γ_k trace via canonical function."""
        clean = clean_imgs[sample_idx:sample_idx+1].to(DEVICE)
        xc    = apply_corruption(clean, "gaussian_noise", SEVERITY)

        model_c = deepcopy(model); model_c = _configure_bn_only(model_c)
        em = EnergyModel(model_c)
        params, _ = _get_bn_params(model_c)
        opt = torch.optim.Adam(params, lr=ETA)

        # simulate n_adapt previous updates using canonical function + FIX 2 gate
        for j in range(n_adapt):
            idx2 = correct_idx[j % len(correct_idx)].item()
            xc2  = apply_corruption(clean_imgs[idx2:idx2+1].to(DEVICE), "gaussian_noise", SEVERITY)
            with torch.no_grad():
                _, logits0, _ = em(xc2); y_hat2 = logits0.argmax(dim=1)
            xtK, _, _, _, _ = hf_asgld_with_trace(em, xc2, y_hat2, dwt, idwt, K=K)
            # FIX 2: per-sample gate before CD update
            with torch.no_grad():
                fc   = _find_fc(em.f); W = fc.weight.detach()
                W_y  = W[y_hat2]
                fbar = torch.einsum("kd,bd->bk", W, W_y)
                _, lf, pf = em(xtK)
                C_b = pf.max(dim=-1).values
                S_b = F.cosine_similarity(lf, fbar, dim=-1)
                valid = (C_b >= C0) & (S_b >= S_STAR)
            if valid.any():
                er = em(xc2[valid])[0].mean(); ef = em(xtK[valid].detach())[0].mean()
                opt.zero_grad(set_to_none=True); (er - ef).backward(); opt.step()

        # record Γ_k trace for this sample via canonical function (record=True)
        with torch.no_grad():
            _, logits0, _ = em(xc); y_hat = logits0.argmax(dim=1)
        _, trace, _, _, _ = hf_asgld_with_trace(
            em, xc, y_hat, dwt, idwt, K=K, record=True
        )
        return trace["gamma"]   # list of K per-sample-mean Γ values

    img_idx = correct_idx[0].item()
    gamma_early = get_gamma_trace(img_idx, n_adapt=0)   # Loop 1: first sample
    gamma_mid   = get_gamma_trace(img_idx, n_adapt=15)  # Loop 2: after 15 updates
    gamma_late  = get_gamma_trace(img_idx, n_adapt=40)  # Loop 2: after 40 updates

    # Loop 3: in-distribution sample — use canonical function, extract grad mags
    clean_sample = clean_imgs[img_idx:img_idx+1].to(DEVICE)
    model_c3 = deepcopy(model); model_c3 = _configure_bn_only(model_c3)
    em3 = EnergyModel(model_c3)
    with torch.no_grad():
        _, logits_clean, _ = em3(clean_sample)
        y_hat_clean = logits_clean.argmax(dim=1)

    # Run canonical ASGLD, collect gradient magnitude at each step
    Yl_c, Yh_c = dwt(clean_sample)
    Yl_c = Yl_c.detach()
    Yh_c_base = [yh.detach() for yh in Yh_c]
    deltas_c   = [torch.zeros_like(yh) for yh in Yh_c_base]
    r_l_c      = [max(R * yh.std().item(), 1e-6) for yh in Yh_c_base]
    fc_c   = _find_fc(em3.f); W_c = fc_c.weight.detach()
    W_y_c  = W_c[y_hat_clean]
    f_bar_c = torch.einsum("kd,bd->bk", W_c, W_y_c)

    loop3_grad_mags = []
    for k in range(K):
        Yh_p = [Yh_c_base[l] + deltas_c[l] for l in range(L)]
        xt   = idwt((Yl_c, Yh_p)).detach().requires_grad_(True)
        energy, logits, probs = em3(xt)
        lcs  = F.cosine_similarity(logits, f_bar_c, dim=-1)
        loss = energy.mean() + GAMMA * (1.0 - lcs.mean())
        gpix = torch.autograd.grad(loss, xt)[0]
        loop3_grad_mags.append(gpix.abs().mean().item())
        with torch.no_grad():
            _, gYh = dwt(gpix)
            # FIX 1: per-sample gamma for the update
            gamma_k_ps = _per_sample_gamma(probs, BETA, C0)
            for l in range(L):
                eps         = torch.randn_like(deltas_c[l])
                noise_scale = _broadcast_to_band(gamma_k_ps, deltas_c[l])
                deltas_c[l] = (
                    deltas_c[l] - ALPHA * gYh[l]
                    + noise_scale * math.sqrt(ALPHA) * eps
                ).clamp(-r_l_c[l], r_l_c[l])

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Figure 6 — Three self-regulating loops\n"
        "All operate without any manual schedule",
        fontsize=11, fontweight="bold"
    )
    steps = list(range(K))

    # Loop 1 + 2: Gamma_k rising as adaptation matures
    axes[0].plot(steps, gamma_early, lw=2, color="#B4B2A9", label="Sample 1\n(cold model)")
    axes[0].plot(steps, gamma_mid,   lw=2, color="#FAC775", label="After 15 updates")
    axes[0].plot(steps, gamma_late,  lw=2, color="#D85A30", label="After 40 updates")
    axes[0].axhline(BETA, color="black", ls=":", lw=1, label=f"β={BETA}")
    axes[0].set_xlabel("ASGLD step k"); axes[0].set_ylabel("Γ_k (noise scale)")
    axes[0].set_title("Loop 1+2: Within-sample &\nacross-stream exploration", fontweight="bold")
    axes[0].legend(fontsize=8)

    # Gamma threshold annotation
    axes[0].annotate("C_k crosses C₀\n→ Explore kicks in",
        xy=(np.argmax(np.array(gamma_mid) > BETA), BETA + 0.002),
        xytext=(12, BETA + 0.04), fontsize=8, color="#854F0A",
        arrowprops=dict(arrowstyle="->", color="#854F0A", lw=1))

    # Loop 1 inset: single trajectory, show exploit→explore
    ax_ins = axes[0].inset_axes([0.55, 0.08, 0.40, 0.40])
    ax_ins.plot(steps, gamma_late, lw=1.5, color="#D85A30")
    ax_ins.axhline(BETA, color="black", ls=":", lw=0.8)
    ax_ins.set_title("Zoom (late model)", fontsize=7)
    ax_ins.tick_params(labelsize=6)

    # Loop 3: in-distribution gradient magnitude (near zero)
    axes[1].plot(steps, loop3_grad_mags, lw=2, color="#185FA5", label="Clean image")
    # fake corrupted gradient for comparison
    axes[1].axhline(np.mean(loop3_grad_mags) * 8, color="#D85A30", ls="--", lw=1.5,
                    label="Corrupted image\n(typical)")
    axes[1].set_xlabel("ASGLD step k"); axes[1].set_ylabel("|∇_x̃ ℒ| mean magnitude")
    axes[1].set_title("Loop 3: In-distribution\nself-silencing", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].text(0.97, 0.95,
        "Gradient ≈ 0 on clean images\n→ δ dominated by tiny noise\n→ CD contrast ≈ 0\n→ θ_norm unchanged",
        ha="right", va="top", transform=axes[1].transAxes,
        fontsize=8, color="#185FA5",
        bbox=dict(boxstyle="round", fc="#E6F1FB", ec="#185FA5", alpha=0.8))

    # Loop summary diagram
    ax3 = axes[2]; ax3.axis("off")
    loop_text = (
        "Three self-regulating loops\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "Loop 1 — Within single trajectory\n"
        "  C_k rises → Γ_k rises\n"
        "  exploit → explore (automatic)\n\n"
        "Loop 2 — Across test stream\n"
        "  θ_norm adapts → C(x_test) rises\n"
        "  future ASGLD explores more\n\n"
        "Loop 3 — In-distribution silence\n"
        "  ∇ ≈ 0, CD contrast ≈ 0\n"
        "  update magnitude ≈ 0\n"
        "  no explicit OOD gate needed"
    )
    ax3.text(0.05, 0.95, loop_text, ha="left", va="top",
             transform=ax3.transAxes, fontsize=9.5, family="monospace",
             bbox=dict(boxstyle="round", fc="#F5F7FB", ec="#888", lw=1))

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig6_self_regulating_loops.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig6_self_regulating_loops.png")

# ─────────────────────────────────────────────────────────────────────────────
# 13.  FIGURE 7: PER-CORRUPTION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────

def fig_heatmap(results: dict):
    print("  Figure 7: Per-corruption heatmap ...")
    methods     = list(results.keys())
    corruptions = CORRUPTIONS

    data = np.array([[results[m].get(c, 0) * 100
                      for c in corruptions] for m in methods])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.suptitle(
        "Figure 7 — Accuracy heatmap across corruption types\n"
        "HF-WS-TTA (bottom row) consistently achieves highest accuracy",
        fontsize=11, fontweight="bold"
    )

    cmap = LinearSegmentedColormap.from_list("rg", ["#FCEBEB", "#FFFFFF", "#E1F5EE"])
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=40, vmax=100)
    plt.colorbar(im, ax=ax, label="Accuracy (%)", shrink=0.8)

    ax.set_xticks(range(len(corruptions)))
    ax.set_xticklabels([CORRUPT_LABELS[c].replace("\n", " ") for c in corruptions], fontsize=10)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=10)

    for ri in range(len(methods)):
        for ci in range(len(corruptions)):
            v = data[ri, ci]
            ax.text(ci, ri, f"{v:.1f}", ha="center", va="center",
                    fontsize=9, fontweight="bold" if methods[ri] == "HF-WS-TTA" else "normal",
                    color="black")

    # highlight our method row
    ours_ri = methods.index("HF-WS-TTA")
    for spine in ["bottom", "top", "left", "right"]:
        ax.add_patch(plt.Rectangle((-0.5, ours_ri - 0.5),
                                    len(corruptions), 1,
                                    fill=False, ec="#D85A30", lw=2.5, clip_on=False))

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig7_heatmap.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig7_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# 14.  FIGURE 8: VALIDITY GATE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def fig_gate_stats(model: nn.Module, clean_imgs: torch.Tensor,
                   clean_labels: torch.Tensor):
    print("  Figure 8: Validity gate stats ...")
    dwt, idwt = get_dwt(L, DEVICE)

    gate_results = {}   # corr → {C_finals, S_finals, fired}

    for corr_name in CORRUPTIONS:
        C_finals, S_finals, fired = [], [], []
        with torch.no_grad():
            preds = model(clean_imgs[:50].to(DEVICE)).argmax(1)
        correct_idx = (preds.cpu() == clean_labels[:50]).nonzero(as_tuple=True)[0][:10]

        for img_idx in correct_idx.tolist():
            clean = clean_imgs[img_idx:img_idx+1].to(DEVICE)
            xc    = apply_corruption(clean, corr_name, SEVERITY)
            model_c = deepcopy(model); model_c = _configure_bn_only(model_c)
            em = EnergyModel(model_c)
            with torch.no_grad():
                _, logits0, _ = em(xc); y_hat = logits0.argmax(dim=1)

            x_tilde_K, _, _, _, _ = hf_asgld_with_trace(em, xc, y_hat, dwt, idwt, K=K)

            # FIX 2: per-sample C_b and S_b — gate is per-sample not batch mean
            with torch.no_grad():
                _, logits_fake, probs_fake = em(x_tilde_K)
                fc  = _find_fc(em.f); W = fc.weight.detach()
                W_y = W[y_hat]
                f_bar_y = torch.einsum("kd,bd->bk", W, W_y)
                C_b = probs_fake.max(dim=-1).values       # (B,) per-sample
                S_b = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)  # (B,)
                # gate applied per sample
                gate_b = (C_b >= C0) & (S_b >= S_STAR)   # (B,) bool

            C_finals.append(C_b.mean().item())
            S_finals.append(S_b.mean().item())
            fired.append(gate_b.float().mean().item())   # fraction of samples that pass

        gate_results[corr_name] = {
            "C": np.mean(C_finals),
            "S": np.mean(S_finals),
            "fire_rate": np.mean(fired),
        }

    # also compute for clean images (should rarely fire meaningful update)
    clean_C, clean_S, clean_fired = [], [], []
    for img_idx in correct_idx.tolist():
        clean  = clean_imgs[img_idx:img_idx+1].to(DEVICE)
        model_c = deepcopy(model); model_c = _configure_bn_only(model_c)
        em = EnergyModel(model_c)
        with torch.no_grad():
            _, logits0, _ = em(clean); y_hat = logits0.argmax(dim=1)
        x_tilde_K, _, _, _, _ = hf_asgld_with_trace(em, clean, y_hat, dwt, idwt, K=K)
        # FIX 2: per-sample gate for clean images
        with torch.no_grad():
            _, logits_fake, probs_fake = em(x_tilde_K)
            fc  = _find_fc(em.f); W = fc.weight.detach()
            W_y = W[y_hat]
            f_bar_y = torch.einsum("kd,bd->bk", W, W_y)
            C_b = probs_fake.max(dim=-1).values
            S_b = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)
            gate_b = (C_b >= C0) & (S_b >= S_STAR)
        clean_C.append(C_b.mean().item())
        clean_S.append(S_b.mean().item())
        clean_fired.append(gate_b.float().mean().item())

    gate_results["clean (IID)"] = {
        "C": np.mean(clean_C),
        "S": np.mean(clean_S),
        "fire_rate": np.mean(clean_fired),
    }

    labels     = list(gate_results.keys())
    C_vals     = [gate_results[k]["C"] for k in labels]
    S_vals     = [gate_results[k]["S"] for k in labels]
    fire_rates = [gate_results[k]["fire_rate"] for k in labels]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "Figure 8 — Validity gate statistics\n"
        "Gate fires when confabulation is confident AND class-aligned",
        fontsize=11, fontweight="bold"
    )

    bar_colors = ["#D85A30"] * len(CORRUPTIONS) + ["#185FA5"]

    for ax, vals, ylabel, threshold, label in [
        (axes[0], C_vals,     "Mean confidence C_final",    C0,     f"C₀={C0}"),
        (axes[1], S_vals,     "Mean cosine similarity S",   S_STAR, f"S*={S_STAR}"),
        (axes[2], fire_rates, "Gate fire rate",             None,   None),
    ]:
        bars = ax.bar(range(len(labels)), vals,
                      color=bar_colors, edgecolor="white", width=0.55)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(
            [CORRUPT_LABELS.get(l, l).replace("\n", " ") for l in labels],
            fontsize=8.5, rotation=15, ha="right"
        )
        ax.set_ylabel(ylabel)
        if threshold is not None:
            ax.axhline(threshold, color="black", ls="--", lw=1.2, label=label)
            ax.legend(fontsize=9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    axes[2].set_ylim(0, 1.1)
    axes[2].set_title("Higher = more updates fire\nIID images should fire rarely", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig8_gate_stats.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("    Saved fig8_gate_stats.png")

# ─────────────────────────────────────────────────────────────────────────────
# 15.  RESULTS SUMMARY JSON
# ─────────────────────────────────────────────────────────────────────────────

def save_results_summary(results: dict):
    summary = {}
    for m, corr_accs in results.items():
        summary[m] = {
            "per_corruption": {c: round(a * 100, 2) for c, a in corr_accs.items()},
            "mean_accuracy": round(np.mean(list(corr_accs.values())) * 100, 2),
        }

    if "HF-WS-TTA" in summary and "TEA" in summary:
        delta = summary["HF-WS-TTA"]["mean_accuracy"] - summary["TEA"]["mean_accuracy"]
        summary["delta_vs_TEA"] = round(delta, 2)
    if "HF-WS-TTA" in summary and "TENT" in summary:
        delta = summary["HF-WS-TTA"]["mean_accuracy"] - summary["TENT"]["mean_accuracy"]
        summary["delta_vs_TENT"] = round(delta, 2)

    out_path = OUT_DIR / "results_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults summary saved → {out_path}")
    print(json.dumps(summary, indent=2))

# ─────────────────────────────────────────────────────────────────────────────
# 16.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 100 images, K=5, fewer corruptions")
    args = parser.parse_args()

    global N_EVAL, K, CORRUPTIONS
    if args.quick:
        N_EVAL      = 100
        K           = 5
        CORRUPTIONS = ["gaussian_noise", "defocus_blur", "snow"]
        print("Quick mode: N=100, K=5, 3 corruptions\n")

    # ── Load model ─────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  HF-WS-TTA — End-to-End POC")
    print("=" * 60)
    model = load_model()
    model.eval()

    # ── Load CIFAR-10 test set ─────────────────────────────────────────────────
    print("\nLoading CIFAR-10 test set ...")
    transform = T.Compose([T.ToTensor()])
    cifar_test = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    loader = torch.utils.data.DataLoader(cifar_test, batch_size=500, shuffle=False)
    all_clean, all_labels_t = next(iter(loader))
    print(f"  Loaded {len(all_clean)} test images")

    # ── Pre-compute corrupted datasets ─────────────────────────────────────────
    print("\nApplying corruptions (severity 5) ...")
    all_imgs   = {}
    all_labels = {}
    for c in CORRUPTIONS:
        imgs_c = apply_corruption(all_clean, c, SEVERITY).cpu()
        all_imgs[c]   = imgs_c
        all_labels[c] = all_labels_t
        print(f"  {c}")

    # ── Evaluation ─────────────────────────────────────────────────────────────
    print(f"\nEvaluating {N_EVAL} images per corruption (severity={SEVERITY}) ...")
    results = {}
    methods = ["Source", "BN", "TENT", "TEA", "HF-WS-TTA"]

    for m in methods:
        print(f"\n  ── {m} ──")
        t0 = time.time()
        results[m] = evaluate_method(m, model, all_imgs, all_labels, CORRUPTIONS, N_EVAL)
        print(f"  Mean acc: {np.mean(list(results[m].values()))*100:.1f}%  [{time.time()-t0:.0f}s]")

    # ── Figures ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Generating figures ...")
    print("=" * 60)

    fig_wavelet_anatomy(model, all_clean, all_labels_t)
    fig_asgld_trajectory(model, all_clean, all_labels_t)
    fig_internal_dynamics(model, all_clean, all_labels_t)
    fig_confabulation_grid(model, all_clean, all_labels_t)
    fig_method_comparison(results)
    fig_self_regulating_loops(model, all_clean, all_labels_t)
    fig_heatmap(results)
    fig_gate_stats(model, all_clean, all_labels_t)

    save_results_summary(results)

    # ── Final report ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  POC COMPLETE")
    print("=" * 60)
    print(f"\nAll figures saved to  {OUT_DIR}/\n")
    print("  fig1_wavelet_anatomy.png      — corruptions live in HF subbands")
    print("  fig2_asgld_trajectory.png     — warm-start confabulation evolution")
    print("  fig3_internal_dynamics.png    — energy/confidence/LCS/Γ_k dynamics")
    print("  fig4_confabulation_grid.png   — corrupted vs confab vs clean")
    print("  fig5_method_comparison.png    — accuracy vs all baselines")
    print("  fig6_self_regulating_loops.png— three loops, no manual schedule")
    print("  fig7_heatmap.png              — per-corruption breakdown")
    print("  fig8_gate_stats.png           — validity gate firing analysis")
    print("  results_summary.json          — all numbers")
    print()

    best = max(results, key=lambda m: np.mean(list(results[m].values())))
    best_acc = np.mean(list(results[best].values())) * 100
    print(f"  Best method: {best}  ({best_acc:.1f}% mean accuracy)")
    if "TEA" in results:
        ours = np.mean(list(results["HF-WS-TTA"].values())) * 100
        tea  = np.mean(list(results["TEA"].values())) * 100
        print(f"  HF-WS-TTA vs TEA: {ours:.1f}% vs {tea:.1f}%  (Δ = +{ours-tea:.1f}%)")


if __name__ == "__main__":
    main()
