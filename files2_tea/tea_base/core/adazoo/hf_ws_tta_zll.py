"""HF-WS-TTA-ZLL — Zero-LL seeded antipodal SGLD variant.

Relationship to HF-WS-TTA (base version):
    HF-WS-TTA  : perturbs HF (or LL) subbands directly in wavelet space,
                  LCS drives toward source class (original, kept as reference).
    HF-WS-TTA-ZLL (this file): seeds from zero-LL + gaussian noise, runs
                  unconstrained pixel-space SGLD with antipodal LCS steering
                  and S-based self-annealing noise.  Multi-chain for diversity.

Key design differences from base:
    1. Seed  : x_seed = IDWT(LL=0, HF=yh) + N(0, seed_noise)  — LL zeroed.
    2. SGLD  : pixel-space (unconstrained), antipodal loss = E + gamma * lcs
               (minimising lcs drives S → -1, i.e. antipodal to source class).
    3. Noise : T_k = beta * (1 + lcs).clamp(0) — self-annealing:
               high noise near source class, zero at antipodal hole.
    4. Chains: M independent chains with different step counts cover
               near / mid / far regions of the energy landscape.
    5. Gate  : cosine <= cosine_threshold (default 0.0 → orthogonal boundary).
               Accepts confabulations that have moved away from the source class.

Contrastive loss (same as base):
    L_TTA = E(x_real) - mean_m E(x_fake_m)      over valid samples only.
"""

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.param import copy_model_and_optimizer, load_model_and_optimizer

try:
    from pytorch_wavelets import DWTForward, DWTInverse
except ImportError:
    DWTForward = None
    DWTInverse = None


# ── Corruption routing (mirrors hf_ws_tta.py for consistency) ────────────────
HF_CORRUPTIONS = {
    "gaussian_noise", "shot_noise", "impulse_noise",
    "jpeg_compression", "pixelate", "glass_blur",
}
LF_CORRUPTIONS = {
    "defocus_blur", "motion_blur", "zoom_blur",
    "fog", "brightness", "contrast",
    "snow", "frost", "elastic_transform",
}


# ── Shared model wrapper (identical to hf_ws_tta.py) ─────────────────────────

class EnergyModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.f = model

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

    def forward(self, x: torch.Tensor):
        logits = self.classify(x)
        energy = -torch.logsumexp(logits, dim=1)
        probs  = torch.softmax(logits, dim=1)
        return energy, logits, probs


# ── Shared wavelet wrapper (identical to hf_ws_tta.py) ───────────────────────

class WaveletAdapter:
    def __init__(self, levels: int = 3, wave: str = "haar"):
        if DWTForward is None or DWTInverse is None:
            raise ImportError("pytorch_wavelets is required for HF-WS-TTA-ZLL")
        self.levels = levels
        self.wave   = wave
        self._dwt   = None
        self._idwt  = None
        self._device = None

    def ensure(self, device: torch.device):
        if self._dwt is None or self._device != device:
            self._dwt  = DWTForward(J=self.levels, wave=self.wave, mode="reflect").to(device)
            self._idwt = DWTInverse(wave=self.wave, mode="reflect").to(device)
            self._device = device

    def decompose(self, x: torch.Tensor):
        return self._dwt(x)

    def reconstruct(self, yl: torch.Tensor, yh: List[torch.Tensor]) -> torch.Tensor:
        return self._idwt((yl, yh))


# ── Shared helpers (identical signatures to hf_ws_tta.py) ────────────────────

def _find_classifier_head(model: nn.Module) -> nn.Linear:
    for name in ("fc", "linear", "classifier", "head"):
        if hasattr(model, name):
            mod = getattr(model, name)
            if isinstance(mod, nn.Linear):
                return mod
    last_linear = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            last_linear = mod
    if last_linear is None:
        raise RuntimeError("No classifier head (nn.Linear) found.")
    return last_linear


@torch.no_grad()
def _classifier_anchor(energy_model: EnergyModel, y_hat: torch.Tensor) -> torch.Tensor:
    """f_bar_y = W^T W_{y_hat}  — source class prototype in logit space."""
    head = _find_classifier_head(energy_model.f)
    W    = head.weight.detach()           # (K, d)
    W_y  = W[y_hat]                       # (B, d)
    return torch.einsum("kd,bd->bk", W, W_y)  # (B, K)


def _s_based_noise(lcs: torch.Tensor, beta: float) -> torch.Tensor:
    """Self-annealing temperature: T_k = beta * (1 + S_k).clamp(0).

    S = +1  (source class)  → T = 2*beta  (max exploration)
    S =  0  (orthogonal)    → T =   beta  (medium)
    S = -1  (antipodal)     → T =      0  (settle — no noise)
    """
    return beta * (1.0 + lcs).clamp(min=0.0)


# ── Zero-LL antipodal multi-chain SGLD ───────────────────────────────────────

@torch.enable_grad()
def zll_antipodal_sgld(
    energy_model: EnergyModel,
    x_test:       torch.Tensor,
    y_hat:        torch.Tensor,
    wavelet:      WaveletAdapter,
    chain_steps:  List[int],
    alpha:        float,
    base_noise:   float,
    seed_noise:   float,
    gamma:        float,
) -> torch.Tensor:
    """M independent antipodal SGLD chains seeded from zero-LL + gaussian noise.

    SGLD loss (antipodal):
        L = E_theta(x_k) + gamma * lcs(x_k)
        Minimising lcs drives S → -1 (antipodal to source class prototype).

    Noise (self-annealing):
        T_k = base_noise * (1 + S_k).clamp(0)
        High near source class, collapses to zero at antipodal hole.

    Returns:
        x_fakes : (M, B, C, H, W)
    """
    device = x_test.device
    wavelet.ensure(device)

    # Seed: zero LL, keep HF from x_test
    with torch.no_grad():
        yl, yh = wavelet.decompose(x_test)
        yl_zero   = torch.zeros_like(yl)
        x_hf_base = wavelet.reconstruct(yl_zero, yh).detach()  # (B, C, H, W)

    # Source class prototype — shared across all chains
    f_bar_y = _classifier_anchor(energy_model, y_hat)  # (B, K)

    chain_results = []
    for K in chain_steps:
        with torch.no_grad():
            x_seed = x_hf_base + seed_noise * torch.randn_like(x_hf_base)

        x_k = x_seed.requires_grad_(True)

        for _ in range(K):
            energy, logits, _ = energy_model(x_k)
            lcs = F.cosine_similarity(logits, f_bar_y, dim=-1)  # (B,)

            # Antipodal loss: minimising lcs drives chain away from source class
            loss = energy.sum() + gamma * lcs.sum()

            grad = torch.autograd.grad(
                loss, x_k,
                retain_graph=False,
                create_graph=False,
            )[0]

            with torch.no_grad():
                # Self-annealing: noise collapses as chain reaches antipodal hole
                T_k = _s_based_noise(lcs.detach(), base_noise)  # (B,)
                T_k = T_k.view(T_k.size(0), 1, 1, 1)

                eps = torch.randn_like(x_k)
                x_k = (
                    x_k
                    - alpha * grad
                    + T_k * math.sqrt(alpha) * eps
                ).detach().requires_grad_(True)

        chain_results.append(x_k.detach())

    return torch.stack(chain_results, dim=0)  # (M, B, C, H, W)


# ── Per-batch adaptation step ─────────────────────────────────────────────────

@torch.enable_grad()
def forward_and_adapt(
    x_test:           torch.Tensor,
    energy_model:     EnergyModel,
    optimizer:        torch.optim.Optimizer,
    wavelet:          WaveletAdapter,
    chain_steps:      List[int],
    alpha:            float,
    base_noise:       float,
    seed_noise:       float,
    gamma:            float,
    conf_threshold:   float,
    cosine_threshold: float,
    use_gate:         bool,
    corr_type:        str = "",
):
    B      = x_test.size(0)
    device = x_test.device

    with torch.no_grad():
        _, logits0, _ = energy_model(x_test)
        y_hat = logits0.argmax(dim=1)

    energy_model.eval()
    x_fakes = zll_antipodal_sgld(
        energy_model=energy_model,
        x_test=x_test,
        y_hat=y_hat,
        wavelet=wavelet,
        chain_steps=chain_steps,
        alpha=alpha,
        base_noise=base_noise,
        seed_noise=seed_noise,
        gamma=gamma,
    )  # (M, B, C, H, W)
    energy_model.train()

    M = len(chain_steps)

    # Antipodal gate: accept fakes that have moved away from source class
    if use_gate:
        with torch.no_grad():
            f_bar_y = _classifier_anchor(energy_model, y_hat)
            all_conf, all_cos = [], []
            for m in range(M):
                _, lf, pf = energy_model(x_fakes[m])
                all_conf.append(pf.max(dim=-1).values)
                all_cos.append(F.cosine_similarity(lf, f_bar_y, dim=-1))
            # cosine <= threshold: fake has crossed orthogonality into energy hole
            valid_mask = (
                (torch.stack(all_conf).mean(0) >= conf_threshold) &
                (torch.stack(all_cos).mean(0)  <= cosine_threshold)
            )
    else:
        valid_mask = torch.ones(B, dtype=torch.bool, device=device)

    did_update = False
    if int(valid_mask.sum().item()) > 0:
        energy_real, _, _ = energy_model(x_test[valid_mask])

        x_fakes_v    = x_fakes[:, valid_mask]
        Mv, Bv, C, H, W = x_fakes_v.shape[0], x_fakes_v.shape[1], *x_fakes_v.shape[2:]
        x_fakes_flat = x_fakes_v.reshape(Mv * Bv, C, H, W).detach()
        energy_fakes_flat, _, _ = energy_model(x_fakes_flat)
        energy_fake_mean = energy_fakes_flat.view(Mv, Bv).mean(dim=0)

        loss_tta = (energy_real - energy_fake_mean).mean()
        optimizer.zero_grad(set_to_none=True)
        loss_tta.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    return logits_out, did_update


# ── Module ────────────────────────────────────────────────────────────────────

class HF_WS_TTA_ZLL(nn.Module):
    """HF-WS-TTA-ZLL — Zero-LL seeded antipodal SGLD for off-manifold negatives."""

    def __init__(
        self,
        model:            nn.Module,
        optimizer:        torch.optim.Optimizer,
        steps:            int   = 1,
        episodic:         bool  = False,
        burnin:           int   = 64,
        chain_steps:      list  = None,
        dwt_levels:       int   = 3,
        sgld_lr:          float = 0.5,
        base_noise:       float = 0.1,
        seed_noise:       float = 0.1,
        lcs_weight:       float = 1.0,
        conf_threshold:   float = 0.7,
        cosine_threshold: float = 0.0,   # orthogonal boundary
        wave:             str   = "haar",
        use_gate:         bool  = False,
        logger=None,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer    = optimizer
        self.steps        = steps
        self.episodic     = episodic
        self.use_gate     = use_gate

        self.burn_in          = burnin
        self.chain_steps      = chain_steps if chain_steps is not None else [20, 40, 60]
        self.sgld_lr          = sgld_lr
        self.base_noise       = base_noise
        self.seed_noise       = seed_noise
        self.lcs_weight       = lcs_weight
        self.conf_threshold   = conf_threshold
        self.cosine_threshold = cosine_threshold

        self.wavelet = WaveletAdapter(levels=dwt_levels, wave=wave)

        self.num_seen    = 0
        self.num_skipped = 0

        self.model_state, self.optimizer_state = copy_model_and_optimizer(
            self.energy_model, self.optimizer
        )
        self.logger = logger

    def reset(self):
        load_model_and_optimizer(
            self.energy_model, self.optimizer,
            self.model_state, self.optimizer_state,
        )
        self.num_skipped = 0
        self.num_seen    = 0

    def _adapt(self, x: torch.Tensor, corr_type: str = "") -> torch.Tensor:
        out        = None
        any_update = False
        for _ in range(self.steps):
            out, did_update = forward_and_adapt(
                x_test=x,
                energy_model=self.energy_model,
                optimizer=self.optimizer,
                wavelet=self.wavelet,
                chain_steps=self.chain_steps,
                alpha=self.sgld_lr,
                base_noise=self.base_noise,
                seed_noise=self.seed_noise,
                gamma=self.lcs_weight,
                conf_threshold=self.conf_threshold,
                cosine_threshold=self.cosine_threshold,
                use_gate=self.use_gate,
                corr_type=corr_type,
            )
            any_update = any_update or did_update
        if not any_update and self.use_gate:
            self.num_skipped += x.size(0)
        return out

    def forward(
        self,
        x:         torch.Tensor,
        if_adapt:  bool = True,
        counter=None,
        if_vis:    bool = False,
        corr_type: str  = "",
    ) -> torch.Tensor:
        if self.episodic:
            self.reset()

        b = x.size(0)

        if not if_adapt:
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        seen_before = self.num_seen

        if (not self.episodic) and (seen_before + b <= self.burn_in):
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        if (not self.episodic) and (seen_before < self.burn_in) and (seen_before + b > self.burn_in):
            n_burn = self.burn_in - seen_before
            x_b, x_a = x[:n_burn], x[n_burn:]
            with torch.no_grad():
                logits_b = self.energy_model.classify(x_b)
            out_a = self._adapt(x_a, corr_type=corr_type)
            self.num_seen += b
            return torch.cat([logits_b, out_a], dim=0)

        self.num_seen += b
        return self._adapt(x, corr_type=corr_type)

    def get_stats(self) -> dict:
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "samples_seen": self.num_seen,
            "gate_skips":   self.num_skipped,
            "skip_rate":    self.num_skipped / max(post_burn_in, 1),
        }
