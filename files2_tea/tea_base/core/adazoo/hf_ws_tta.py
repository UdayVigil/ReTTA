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


# Corruptions where noise lives in HF bands → perturb LL instead
HF_CORRUPTIONS = {
    "gaussian_noise", "shot_noise", "impulse_noise",
    "jpeg_compression", "pixelate", "glass_blur",
}
# Corruptions where degradation is in LF bands → perturb HF (default behaviour)
LF_CORRUPTIONS = {
    "defocus_blur", "motion_blur", "zoom_blur",
    "fog", "brightness", "contrast",
    "snow", "frost", "elastic_transform",
}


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
            raise ImportError("pytorch_wavelets is required for HF-WS-TTA")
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


@torch.no_grad()
def _classifier_anchor(energy_model: EnergyModel, y_hat: torch.Tensor) -> torch.Tensor:
    head = _find_classifier_head(energy_model.f)
    W = head.weight.detach()
    W_y = W[y_hat]
    return torch.einsum("kd,bd->bk", W, W_y)


def _per_sample_gamma(probs: torch.Tensor, beta: float, conf_threshold: float, fixed_noise: bool) -> torch.Tensor:
    if fixed_noise:
        return probs.new_full((probs.size(0),), beta)
    conf = probs.max(dim=-1).values
    exponent = (conf - conf_threshold).clamp(-5.0, 5.0)
    return beta * exponent.exp()


def _broadcast_to_band(gamma_k: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
    return gamma_k.view((gamma_k.size(0),) + (1,) * (band.dim() - 1))


def _per_level_clip_budget(band: torch.Tensor, r: float) -> float:
    """Spec: r_l = max(r * mean_b std(Yh[l]) over non-batch dims, 1e-6)."""
    d = band.dim()
    if d < 2:
        return max(float(r * band.std(unbiased=False).item()), 1e-6)
    st = band.std(dim=tuple(range(1, d)), unbiased=False).mean()
    return max(float(r * st.item()), 1e-6)


@torch.enable_grad()
def hf_asgld(
    energy_model: EnergyModel,
    x_test: torch.Tensor,
    y_hat: torch.Tensor,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    beta: float,
    gamma: float,
    conf_threshold: float,
    fixed_noise: bool,
    corr_type: str = "",
) -> torch.Tensor:
    wavelet.ensure(x_test.device)
    perturb_ll = corr_type in HF_CORRUPTIONS  # HF corruption → perturb LL subband

    with torch.no_grad():
        yl_base, yh_base = wavelet.decompose(x_test)
        if perturb_ll:
            yh_base = [band.detach() for band in yh_base]  # freeze HF bands
        else:
            yl_base = yl_base.detach()                      # freeze LL band (default)
            yh_base = [band.detach() for band in yh_base]
        budgets = [_per_level_clip_budget(band, r) for band in yh_base]
        ll_budget = _per_level_clip_budget(yl_base, r)
        f_bar_y = _classifier_anchor(energy_model, y_hat)

    delta_ll = torch.zeros_like(yl_base)
    deltas = [torch.zeros_like(band) for band in yh_base]

    for _ in range(K):
        if perturb_ll:
            yl_perturbed = (yl_base + delta_ll).requires_grad_(True)
            x_tilde = wavelet.reconstruct(yl_perturbed, yh_base).detach().requires_grad_(True)
        else:
            yh_perturbed = [base + delta for base, delta in zip(yh_base, deltas)]
            x_tilde = wavelet.reconstruct(yl_base, yh_perturbed).detach().requires_grad_(True)

        energy, logits, probs = energy_model(x_tilde)
        lcs = F.cosine_similarity(logits, f_bar_y, dim=-1)
        joint_loss = energy.mean() + gamma * (1.0 - lcs.mean())
        grad_x = torch.autograd.grad(joint_loss, x_tilde, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            grad_yl, grad_yh = wavelet.decompose(grad_x)
            gamma_k = _per_sample_gamma(probs, beta, conf_threshold, fixed_noise)

            if perturb_ll:
                eps = torch.randn_like(delta_ll)
                noise_scale = _broadcast_to_band(gamma_k, delta_ll)
                delta_ll = (
                    delta_ll
                    - alpha * grad_yl
                    + noise_scale * math.sqrt(alpha) * eps
                ).clamp(-ll_budget, ll_budget)
            else:
                for level_idx in range(len(deltas)):
                    band = deltas[level_idx]
                    eps = torch.randn_like(band)
                    noise_scale = _broadcast_to_band(gamma_k, band)
                    deltas[level_idx] = (
                        band
                        - alpha * grad_yh[level_idx]
                        + noise_scale * math.sqrt(alpha) * eps
                    ).clamp(-budgets[level_idx], budgets[level_idx])

    with torch.no_grad():
        if perturb_ll:
            return wavelet.reconstruct(yl_base + delta_ll, yh_base).detach()
        else:
            final_yh = [base + delta for base, delta in zip(yh_base, deltas)]
            return wavelet.reconstruct(yl_base, final_yh).detach()


@torch.enable_grad()
def forward_and_adapt(
    x_test: torch.Tensor,
    energy_model: EnergyModel,
    optimizer: torch.optim.Optimizer,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    beta: float,
    gamma: float,
    conf_threshold: float,
    cosine_threshold: float,
    use_gate: bool,
    fixed_noise: bool,
    corr_type: str = "",
):
    with torch.no_grad():
        _, logits0, _ = energy_model(x_test)
        y_hat = logits0.argmax(dim=1)

    x_tilde = hf_asgld(
        energy_model=energy_model,
        x_test=x_test,
        y_hat=y_hat,
        wavelet=wavelet,
        K=K,
        alpha=alpha,
        r=r,
        beta=beta,
        gamma=gamma,
        conf_threshold=conf_threshold,
        fixed_noise=fixed_noise,
        corr_type=corr_type,
    )

    with torch.no_grad():
        _, logits_fake, probs_fake = energy_model(x_tilde)
        f_bar_y = _classifier_anchor(energy_model, y_hat)
        conf = probs_fake.max(dim=-1).values
        cosine = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)
        if use_gate:
            valid_mask = (conf >= conf_threshold) & (cosine >= cosine_threshold)
        else:
            valid_mask = torch.ones_like(conf, dtype=torch.bool)

    did_update = False
    if int(valid_mask.sum().item()) > 0:
        energy_real, _, _ = energy_model(x_test[valid_mask])
        energy_fake, _, _ = energy_model(x_tilde[valid_mask].detach())
        loss_tta = (energy_real - energy_fake).mean()
        optimizer.zero_grad(set_to_none=True)
        loss_tta.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    return logits_out, did_update


class HF_WS_TTA(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        burnin: int = 64,
        dwt_levels: int = 3,
        sgld_steps: int = 20,
        sgld_lr: float = 0.01,
        pertub_budget: float = 0.5,
        base_noise: float = 0.1,
        lcs_weight: float = 1.0,
        conf_threshold: float = 0.7,
        cosine_threshold: float = 0.9,
        wave: str = "haar",
        use_wavelet: bool = True,
        use_gate: bool = True,
        fixed_noise: bool = False,
        logger=None,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.use_wavelet = use_wavelet
        self.use_gate = use_gate
        self.fixed_noise = fixed_noise

        self.burn_in = burnin
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.perturb_budget = pertub_budget
        self.base_noise = base_noise
        self.lcs_weight = lcs_weight
        self.conf_threshold = conf_threshold
        self.cosine_threshold = cosine_threshold

        self.num_seen = 0
        self.num_skipped = 0
        self.wavelet = WaveletAdapter(levels=dwt_levels, wave=wave) if use_wavelet else None

        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.energy_model, self.optimizer)
        self.logger = logger

    def reset(self):
        load_model_and_optimizer(self.energy_model, self.optimizer, self.model_state, self.optimizer_state)
        self.num_skipped = 0
        # Stream counter must restart with weights so burn-in / clean eval match a fresh run.
        self.num_seen = 0

    def forward(self, x: torch.Tensor, if_adapt: bool = True, counter=None, if_vis: bool = False, corr_type: str = ""):
        if self.episodic:
            self.reset()

        b = x.size(0)
        if not if_adapt:
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        seen_before = self.num_seen
        if (not self.episodic) and (seen_before + b <= self.burn_in):
            # Phase 0: entire batch still in burn-in (M samples, forward-only, no ASGLD/CD)
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        if (not self.episodic) and (seen_before < self.burn_in) and (seen_before + b > self.burn_in):
            # Batch straddles end of burn-in: first n_burn samples silent, rest adapted
            n_burn = self.burn_in - seen_before
            x_b, x_a = x[:n_burn], x[n_burn:]
            with torch.no_grad():
                logits_b = self.energy_model.classify(x_b)
            out = None
            any_update = False
            for _ in range(self.steps):
                if self.use_wavelet:
                    out, did_update = forward_and_adapt(
                        x_test=x_a,
                        energy_model=self.energy_model,
                        optimizer=self.optimizer,
                        wavelet=self.wavelet,
                        K=self.sgld_steps,
                        alpha=self.sgld_lr,
                        r=self.perturb_budget,
                        beta=self.base_noise,
                        gamma=self.lcs_weight,
                        conf_threshold=self.conf_threshold,
                        cosine_threshold=self.cosine_threshold,
                        use_gate=self.use_gate,
                        fixed_noise=self.fixed_noise,
                        corr_type=corr_type,
                    )
                    any_update = any_update or did_update
                else:
                    with torch.no_grad():
                        out = self.energy_model.classify(x_a)
            self.num_seen += b
            if not any_update and self.use_gate and x_a.size(0) > 0:
                self.num_skipped += x_a.size(0)
            return torch.cat([logits_b, out], dim=0)

        # Post burn-in (or episodic: no burn-in phase)
        self.num_seen += b
        out = None
        any_update = False
        for _ in range(self.steps):
            if self.use_wavelet:
                out, did_update = forward_and_adapt(
                    x_test=x,
                    energy_model=self.energy_model,
                    optimizer=self.optimizer,
                    wavelet=self.wavelet,
                    K=self.sgld_steps,
                    alpha=self.sgld_lr,
                    r=self.perturb_budget,
                    beta=self.base_noise,
                    gamma=self.lcs_weight,
                    conf_threshold=self.conf_threshold,
                    cosine_threshold=self.cosine_threshold,
                    use_gate=self.use_gate,
                    fixed_noise=self.fixed_noise,
                    corr_type=corr_type,
                )
                any_update = any_update or did_update
            else:
                with torch.no_grad():
                    out = self.energy_model.classify(x)

        if not any_update and self.use_gate:
            self.num_skipped += x.size(0)
        return out

    def get_stats(self):
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "samples_seen": self.num_seen,
            "gate_skips": self.num_skipped,
            "skip_rate": self.num_skipped / max(post_burn_in, 1),
        }
