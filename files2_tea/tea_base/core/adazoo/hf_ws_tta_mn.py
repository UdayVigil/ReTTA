"""HF-WS-TTA with multiple negatives per real sample (MN variant).

Instead of a replay buffer, we draw M independent SGLD chains per test image.
Each chain starts from the same x_test but receives different noise injections,
producing M diverse HF-perturbed negatives. The contrastive loss averages their
energies:

    L = E(x_real) - (1/M) * sum_m E(x_fake_m)

Implementation: x_test is repeated M times along the batch dim before SGLD,
giving a single forward/backward pass of shape (M*B, C, H, W). After SGLD the
fakes are reshaped to (M, B, ...) and their energies are averaged over M before
computing the CD loss. This lets PyTorch run all M chains in one kernel call.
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


# ── shared components (mirror hf_ws_tta.py) ──────────────────────────────────

class EnergyModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.f = model

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

    def forward(self, x: torch.Tensor):
        logits = self.classify(x)
        energy = -torch.logsumexp(logits, dim=1)
        probs = torch.softmax(logits, dim=1)
        return energy, logits, probs


class WaveletAdapter:
    def __init__(self, levels: int = 3, wave: str = "haar"):
        if DWTForward is None or DWTInverse is None:
            raise ImportError("pytorch_wavelets is required for HF-WS-TTA-MN")
        self.levels = levels
        self.wave = wave
        self._dwt = None
        self._idwt = None
        self._device = None

    def ensure(self, device: torch.device):
        if self._dwt is None or self._device != device:
            self._dwt = DWTForward(J=self.levels, wave=self.wave, mode="reflect").to(device)
            self._idwt = DWTInverse(wave=self.wave, mode="reflect").to(device)
            self._device = device

    def decompose(self, x: torch.Tensor):
        return self._dwt(x)

    def reconstruct(self, yl: torch.Tensor, yh: List[torch.Tensor]) -> torch.Tensor:
        return self._idwt((yl, yh))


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


def _per_level_clip_budget(band: torch.Tensor, r: float) -> float:
    d = band.dim()
    if d < 2:
        return max(float(r * band.std(unbiased=False).item()), 1e-6)
    st = band.std(dim=tuple(range(1, d)), unbiased=False).mean()
    return max(float(r * st.item()), 1e-6)


# ── batched multi-negative SGLD ───────────────────────────────────────────────

HF_CORRUPTIONS = {
    "gaussian_noise", "shot_noise", "impulse_noise",
    "jpeg_compression", "pixelate", "glass_blur",
}


@torch.enable_grad()
def hf_sgld_multi_negative(
    energy_model: EnergyModel,
    x_test: torch.Tensor,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    noise_std: float,
    num_negatives: int,
    corr_type: str = "",
) -> torch.Tensor:
    """Run num_negatives independent HF-wavelet SGLD chains in one batched call.

    x_test : (B, C, H, W)
    returns : (num_negatives, B, C, H, W)  — M diverse fakes per real sample
    """
    B = x_test.size(0)
    perturb_ll = corr_type in HF_CORRUPTIONS

    # Tile x_test → (M*B, C, H, W) so all chains run in a single SGLD loop
    x_tiled = x_test.repeat(num_negatives, 1, 1, 1)  # (M*B, C, H, W)

    wavelet.ensure(x_tiled.device)

    with torch.no_grad():
        yl_base, yh_base = wavelet.decompose(x_tiled)
        if perturb_ll:
            yh_base = [b.detach() for b in yh_base]
        else:
            yl_base = yl_base.detach()
            yh_base = [b.detach() for b in yh_base]
        budgets = [_per_level_clip_budget(band, r) for band in yh_base]
        ll_budget = _per_level_clip_budget(yl_base, r)

    if perturb_ll:
        delta_ll = torch.zeros_like(yl_base)
    else:
        deltas = [torch.zeros_like(band) for band in yh_base]

    for _ in range(K):
        if perturb_ll:
            yl_perturbed = (yl_base + delta_ll).requires_grad_(True)
            x_tilde = wavelet.reconstruct(yl_perturbed, yh_base).detach().requires_grad_(True)
        else:
            yh_perturbed = [base + delta for base, delta in zip(yh_base, deltas)]
            x_tilde = wavelet.reconstruct(yl_base, yh_perturbed).detach().requires_grad_(True)

        energy, _, _ = energy_model(x_tilde)
        grad_x = torch.autograd.grad(energy.sum(), x_tilde, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            grad_yl, grad_yh = wavelet.decompose(grad_x)
            if perturb_ll:
                eps = torch.randn_like(delta_ll)
                delta_ll = (
                    delta_ll
                    - alpha * grad_yl
                    + noise_std * math.sqrt(alpha) * eps
                ).clamp(-ll_budget, ll_budget)
            else:
                for level_idx in range(len(deltas)):
                    band = deltas[level_idx]
                    eps = torch.randn_like(band)
                    deltas[level_idx] = (
                        band
                        - alpha * grad_yh[level_idx]
                        + noise_std * math.sqrt(alpha) * eps
                    ).clamp(-budgets[level_idx], budgets[level_idx])

    with torch.no_grad():
        if perturb_ll:
            x_fake_flat = wavelet.reconstruct(yl_base + delta_ll, yh_base).detach()
        else:
            final_yh = [base + delta for base, delta in zip(yh_base, deltas)]
            x_fake_flat = wavelet.reconstruct(yl_base, final_yh).detach()

    # (M*B, C, H, W) → (M, B, C, H, W)
    C, H, W = x_test.shape[1], x_test.shape[2], x_test.shape[3]
    return x_fake_flat.view(num_negatives, B, C, H, W)


# ── per-batch adaptation step ─────────────────────────────────────────────────

@torch.enable_grad()
def forward_and_adapt(
    x_test: torch.Tensor,
    energy_model: EnergyModel,
    optimizer: torch.optim.Optimizer,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    noise_std: float,
    num_negatives: int,
    conf_threshold: float,
    cosine_threshold: float,
    use_gate: bool,
    corr_type: str = "",
):
    B = x_test.size(0)
    device = x_test.device

    # Initial pseudo-labels for gating (no grad needed)
    with torch.no_grad():
        _, logits0, _ = energy_model(x_test)
        y_hat = logits0.argmax(dim=1)

    # M independent HF-wavelet SGLD chains per real image
    energy_model.eval()
    x_fakes = hf_sgld_multi_negative(
        energy_model=energy_model,
        x_test=x_test,
        wavelet=wavelet,
        K=K,
        alpha=alpha,
        r=r,
        noise_std=noise_std,
        num_negatives=num_negatives,
        corr_type=corr_type,
    )  # (M, B, C, H, W)
    energy_model.train()

    # Optional gate on the average fake quality
    if use_gate:
        with torch.no_grad():
            head = _find_classifier_head(energy_model.f)
            W = head.weight.detach()
            f_bar_y = torch.einsum("kd,bd->bk", W, W[y_hat])  # (B, n_cls)
            # Average confidence and cosine over M chains
            all_conf = []
            all_cos = []
            for m in range(num_negatives):
                _, lf, pf = energy_model(x_fakes[m])
                all_conf.append(pf.max(dim=-1).values)
                all_cos.append(F.cosine_similarity(lf, f_bar_y, dim=-1))
            mean_conf = torch.stack(all_conf).mean(0)   # (B,)
            mean_cos = torch.stack(all_cos).mean(0)     # (B,)
            valid_mask = (mean_conf >= conf_threshold) & (mean_cos >= cosine_threshold)
    else:
        valid_mask = torch.ones(B, dtype=torch.bool, device=device)

    did_update = False
    if int(valid_mask.sum().item()) > 0:
        x_real_v = x_test[valid_mask]
        energy_real, _, _ = energy_model(x_real_v)

        # Average energy over M fakes for each valid real sample
        # x_fakes[:, valid_mask] → (M, B_valid, C, H, W) → flatten to (M*B_valid,)
        x_fakes_v = x_fakes[:, valid_mask]           # (M, B_valid, C, H, W)
        M, Bv, C, H, W = x_fakes_v.shape
        x_fakes_flat = x_fakes_v.reshape(M * Bv, C, H, W).detach()
        energy_fakes_flat, _, _ = energy_model(x_fakes_flat)
        energy_fake_mean = energy_fakes_flat.view(M, Bv).mean(dim=0)  # (B_valid,)

        loss = (energy_real - energy_fake_mean).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    return logits_out, did_update


# ── module ────────────────────────────────────────────────────────────────────

class HF_WS_TTA_MN(nn.Module):
    """HF-WS-TTA with M independent negative chains per real sample."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        burnin: int = 64,
        num_negatives: int = 4,
        dwt_levels: int = 3,
        sgld_steps: int = 20,
        sgld_lr: float = 0.01,
        pertub_budget: float = 0.5,
        base_noise: float = 0.01,
        conf_threshold: float = 0.7,
        cosine_threshold: float = 0.9,
        wave: str = "haar",
        use_gate: bool = False,
        logger=None,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.use_gate = use_gate

        self.burn_in = burnin
        self.num_negatives = num_negatives
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.perturb_budget = pertub_budget
        self.base_noise = base_noise
        self.conf_threshold = conf_threshold
        self.cosine_threshold = cosine_threshold

        self.wavelet = WaveletAdapter(levels=dwt_levels, wave=wave)

        self.num_seen = 0
        self.num_skipped = 0

        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.energy_model, self.optimizer)
        self.logger = logger

    def reset(self):
        load_model_and_optimizer(self.energy_model, self.optimizer, self.model_state, self.optimizer_state)
        self.num_skipped = 0
        self.num_seen = 0

    def _adapt(self, x: torch.Tensor, corr_type: str = "") -> torch.Tensor:
        out = None
        any_update = False
        for _ in range(self.steps):
            out, did_update = forward_and_adapt(
                x_test=x,
                energy_model=self.energy_model,
                optimizer=self.optimizer,
                wavelet=self.wavelet,
                K=self.sgld_steps,
                alpha=self.sgld_lr,
                r=self.perturb_budget,
                noise_std=self.base_noise,
                num_negatives=self.num_negatives,
                conf_threshold=self.conf_threshold,
                cosine_threshold=self.cosine_threshold,
                use_gate=self.use_gate,
                corr_type=corr_type,
            )
            any_update = any_update or did_update
        if not any_update and self.use_gate:
            self.num_skipped += x.size(0)
        return out

    def forward(self, x: torch.Tensor, if_adapt: bool = True, counter=None, if_vis: bool = False, corr_type: str = ""):
        if self.episodic:
            self.reset()

        b = x.size(0)

        if not if_adapt:
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        seen_before = self.num_seen

        # Entire batch within burn-in
        if (not self.episodic) and (seen_before + b <= self.burn_in):
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        # Batch straddles burn-in boundary
        if (not self.episodic) and (seen_before < self.burn_in) and (seen_before + b > self.burn_in):
            n_burn = self.burn_in - seen_before
            x_b, x_a = x[:n_burn], x[n_burn:]
            with torch.no_grad():
                logits_b = self.energy_model.classify(x_b)
            out_a = self._adapt(x_a, corr_type=corr_type)
            self.num_seen += b
            return torch.cat([logits_b, out_a], dim=0)

        # Normal post-burn-in
        self.num_seen += b
        return self._adapt(x, corr_type=corr_type)

    def get_stats(self):
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "samples_seen": self.num_seen,
            "gate_skips": self.num_skipped,
            "skip_rate": self.num_skipped / max(post_burn_in, 1),
        }
