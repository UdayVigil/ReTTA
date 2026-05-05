"""
HF-WS-TTA: High-Frequency Wavelet-Structured Test-Time Adaptation
==================================================================
Extends TEA (CVPR 2024) with:
  1. Wavelet-domain SGLD (perturb HF subbands only, freeze LL)
  2. Linear Classifier Similarity (LCS) term for class anchoring
  3. Confidence-gated noise schedule (auto exploit→explore)
  4. Per-scale perturbation budget clipping
  5. Validity gate before CD update
  6. Burn-in phase (M silent forward passes)

Drop-in replacement for core/adazoo/energy.py.
"""

import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_wavelets import DWTForward, DWTInverse
    WAVELET_AVAILABLE = True
except ImportError:
    WAVELET_AVAILABLE = False
    print("[HF-WS-TTA] pytorch_wavelets not found. Install: pip install pytorch_wavelets")

from core.param import load_model_and_optimizer, copy_model_and_optimizer


# ── Energy model wrapper (identical to TEA) ──────────────────────────────────

class EnergyModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.f = model

    def classify(self, x):
        return self.f(x)

    def forward(self, x):
        logits = self.classify(x)
        energy = -logits.logsumexp(dim=1)          # (B,)
        probs  = torch.softmax(logits, dim=1)       # (B, K)
        return energy, logits, probs


# ── Wavelet helpers ───────────────────────────────────────────────────────────

def _make_dwt(levels: int, wave: str, device):
    """Instantiate DWT / IDWT on the target device."""
    assert WAVELET_AVAILABLE, "pytorch_wavelets required"
    dwt  = DWTForward(J=levels, wave=wave, mode='reflect').to(device)
    idwt = DWTInverse(wave=wave, mode='reflect').to(device)
    return dwt, idwt


def _decompose(dwt, x: torch.Tensor):
    """
    Returns:
        Yl  : (B, C, H', W')  — low-freq residual (semantic skeleton)
        Yh  : list[L] of (B, C, 3, H_l, W_l)  — HF subbands per level
    Note: Yh[0] = finest, Yh[L-1] = coarsest HF scale.
    """
    return dwt(x)


def _reconstruct(idwt, Yl: torch.Tensor, Yh: list) -> torch.Tensor:
    """Inverse DWT → pixel-space image."""
    return idwt((Yl, Yh))


def _find_classifier_head(model: nn.Module) -> nn.Linear:
    """
    Locate the final linear layer regardless of model architecture.
    Tries common names: fc, linear, classifier, head.
    Falls back to last nn.Linear found.
    """
    for name in ('fc', 'linear', 'classifier', 'head'):
        if hasattr(model, name):
            m = getattr(model, name)
            if isinstance(m, nn.Linear):
                return m
    # last-resort: walk all modules
    last_linear = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is None:
        raise RuntimeError("Could not find a linear classifier head in the model.")
    return last_linear


# ── Stage 2: HF-ASGLD ────────────────────────────────────────────────────────

@torch.enable_grad()
def hf_asgld(
    energy_model: EnergyModel,
    x_test: torch.Tensor,       # (B, C, H, W)
    y_hat: torch.Tensor,        # (B,) predicted class indices
    dwt,
    idwt,
    K: int,
    alpha: float,
    r: float,
    beta: float,
    gamma: float,
    C0: float,
) -> torch.Tensor:
    """
    HF Annealed Stochastic Gradient Langevin Dynamics.
    Returns the final confabulation x̃_K.
    """
    B = x_test.size(0)
    device = x_test.device

    # ── Stage 1: decompose ────────────────────────────────────────────────────
    with torch.no_grad():
        Yl, Yh = _decompose(dwt, x_test)
        Yl = Yl.detach()                            # freeze LL forever
        Yh_base = [yh.detach() for yh in Yh]

    L = len(Yh_base)

    # initialise deltas at zero (warm start: x̃⁰ = x_test)
    deltas = [torch.zeros_like(Yh_base[l], requires_grad=False)
              for l in range(L)]

    # per-scale perturbation budget  r_l = r · std(c_H^(l))
    with torch.no_grad():
        r_l = [r * Yh_base[l].std().item() for l in range(L)]
        r_l = [max(r_budget, 1e-6) for r_budget in r_l]   # guard zero-std edge case

    # ideal logit direction for class ŷ:  f̄_ŷ = W^T W_ŷ   (B, K)
    fc = _find_classifier_head(energy_model.f)
    W  = fc.weight.detach()                         # (K, d)
    W_y = W[y_hat]                                  # (B, d)
    f_bar_y = torch.einsum('kd,bd->bk', W, W_y)     # (B, K)

    # ── Stage 2: K-step ASGLD ────────────────────────────────────────────────
    for k in range(K):

        # 2a: reconstruct confabulation
        Yh_perturbed = [Yh_base[l] + deltas[l] for l in range(L)]
        x_tilde = _reconstruct(idwt, Yl, Yh_perturbed)
        x_tilde = x_tilde.detach().requires_grad_(True)

        # 2b: joint loss  =  E_θ(x̃) + γ·(1 - LCS)
        energy, logits, probs = energy_model(x_tilde)
        lcs = F.cosine_similarity(logits, f_bar_y, dim=-1)   # (B,)
        loss = energy.mean() + gamma * (1.0 - lcs.mean())

        # 2c: pixel-space gradient → wavelet space
        grad_pixel = torch.autograd.grad(loss, x_tilde)[0]   # (B, C, H, W)

        with torch.no_grad():
            # project gradient to wavelet coefficients
            _, grad_Yh = _decompose(dwt, grad_pixel)

        # 2d: confidence-driven noise scale
        with torch.no_grad():
            C_k = probs.max(dim=-1).values.mean().item()
            Gamma_k = beta * math.exp(max(min(C_k - C0, 5.0), -5.0))  # clamp exponent

        # 2e: SGLD update with per-scale clipping
        with torch.no_grad():
            for l in range(L):
                eps  = torch.randn_like(deltas[l])
                step = alpha * grad_Yh[l]
                noise = Gamma_k * math.sqrt(alpha) * eps
                deltas[l] = (deltas[l] - step + noise).clamp(-r_l[l], r_l[l])

    # final confabulation
    with torch.no_grad():
        Yh_final = [Yh_base[l] + deltas[l] for l in range(L)]
        x_tilde_K = _reconstruct(idwt, Yl, Yh_final)

    return x_tilde_K.detach()


# ── forward_and_adapt (Stages 3 + 4) ─────────────────────────────────────────

@torch.enable_grad()
def forward_and_adapt(
    x_test: torch.Tensor,
    energy_model: EnergyModel,
    optimizer: torch.optim.Optimizer,
    dwt,
    idwt,
    K: int,
    alpha: float,
    r: float,
    beta: float,
    gamma: float,
    C0: float,
    S_star: float,
    skip_counter: list,         # mutable list[int] for tracking skipped updates
):
    """
    Stages 1-4 combined.
    Returns logits for x_test using the updated model.
    """
    # initial prediction (no grad for ŷ)
    with torch.no_grad():
        _, logits0, _ = energy_model(x_test)
        y_hat = logits0.argmax(dim=1)   # (B,)

    # Stages 1+2: generate confabulation
    x_tilde_K = hf_asgld(
        energy_model, x_test, y_hat,
        dwt, idwt, K, alpha, r, beta, gamma, C0,
    )

    # Stage 3: validity gate
    energy_model.eval()
    with torch.no_grad():
        _, logits_fake, probs_fake = energy_model(x_tilde_K)
        C_final = probs_fake.max(dim=-1).values.mean().item()

        fc = _find_classifier_head(energy_model.f)
        W  = fc.weight.detach()
        W_y = W[y_hat]
        f_bar_y = torch.einsum('kd,bd->bk', W, W_y)
        S_final = F.cosine_similarity(logits_fake, f_bar_y, dim=-1).mean().item()

    energy_model.train()

    if C_final >= C0 and S_final >= S_star:
        # Stage 3: CD update — only θ_norm receives gradients
        energy_real, _, _ = energy_model(x_test)
        energy_fake, _, _ = energy_model(x_tilde_K.detach())
        loss_tta = (energy_real - energy_fake).mean()

        optimizer.zero_grad()
        loss_tta.backward()
        optimizer.step()
    else:
        skip_counter[0] += 1

    # Stage 4: predict on original x_test with updated θ_norm
    energy_model.eval()
    with torch.no_grad():
        out = energy_model.classify(x_test)
    energy_model.train()
    return out


# ── Main module ───────────────────────────────────────────────────────────────

class HF_WS_TTA(nn.Module):
    """
    HF-WS-TTA: full test-time adaptation module.

    Usage (mirrors Energy class from energy.py):
        model = HF_WS_TTA(base_model, optimizer, ...)
        logits = model(x_batch)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        # shared with TEA
        steps: int = 1,
        episodic: bool = False,
        # HF-WS-TTA specific
        burnin: int = 64,
        dwt_levels: int = 3,
        sgld_steps: int = 20,
        sgld_lr: float = 0.01,
        pertub_budget: float = 0.5,
        base_noise: float = 0.1,
        lcs_weight: float = 1.0,
        conf_threshold: float = 0.7,
        cosine_threshold: float = 0.9,
        wave: str = 'haar',
        use_wavelet: bool = True,
        use_gate: bool = True,
        fixed_noise: bool = False,
        logger=None,
    ):
        super().__init__()

        self.energy_model = EnergyModel(model)
        self.optimizer    = optimizer
        self.steps        = steps
        self.episodic     = episodic
        self.logger       = logger

        # HF-WS-TTA hyperparameters
        self.M       = burnin
        self.L       = dwt_levels
        self.K       = sgld_steps
        self.alpha   = sgld_lr
        self.r       = pertub_budget
        self.beta    = base_noise
        self.gamma   = lcs_weight
        self.C0      = conf_threshold
        self.S_star  = cosine_threshold
        self.wave    = wave

        # ablation flags
        self.use_wavelet = use_wavelet
        self.use_gate    = use_gate
        self.fixed_noise = fixed_noise  # if True: Gamma_k = beta (constant)

        # runtime state
        self.counter      = 0           # samples seen
        self.skip_counter = [0]         # validity gate skips
        self._dwt         = None
        self._idwt        = None

        # save initial state for episodic reset
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.energy_model, self.optimizer)

        if logger:
            logger.info(
                f"[HF-WS-TTA] M={burnin}, L={dwt_levels}, K={sgld_steps}, "
                f"α={sgld_lr}, r={pertub_budget}, β={base_noise}, "
                f"γ={lcs_weight}, C₀={conf_threshold}, S*={cosine_threshold}"
            )

    # ── DWT lazy init (needs device) ─────────────────────────────────────────

    def _ensure_dwt(self, device):
        if self._dwt is None:
            self._dwt, self._idwt = _make_dwt(self.L, self.wave, device)

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, if_adapt: bool = True):
        if self.episodic:
            self.reset()

        # Phase 0: burn-in — predict only, no update
        if self.counter < self.M:
            self.counter += 1
            self.energy_model.eval()
            with torch.no_grad():
                out = self.energy_model.classify(x)
            self.energy_model.train()
            return out

        # Phase 1: online adaptation
        self.counter += 1
        self._ensure_dwt(x.device)

        if if_adapt:
            for _ in range(self.steps):
                out = forward_and_adapt(
                    x,
                    self.energy_model,
                    self.optimizer,
                    self._dwt,
                    self._idwt,
                    K      = self.K,
                    alpha  = self.alpha,
                    r      = self.r,
                    beta   = self.beta,
                    gamma  = self.gamma,
                    C0     = self.C0,
                    S_star = self.S_star,
                    skip_counter = self.skip_counter,
                )
        else:
            self.energy_model.eval()
            with torch.no_grad():
                out = self.energy_model.classify(x)
            self.energy_model.train()

        return out

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("Cannot reset without saved model/optimizer state.")
        load_model_and_optimizer(
            self.energy_model, self.optimizer,
            self.model_state, self.optimizer_state,
        )
        self.counter = 0
        self.skip_counter = [0]
        self._dwt  = None
        self._idwt = None

    def get_stats(self):
        return {
            'samples_seen': self.counter,
            'gate_skips':   self.skip_counter[0],
            'skip_rate':    self.skip_counter[0] / max(self.counter - self.M, 1),
        }
