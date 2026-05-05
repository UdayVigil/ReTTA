import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_wavelets import DWTForward, DWTInverse
    WAVELET_AVAILABLE = True
except ImportError:
    WAVELET_AVAILABLE = False
    DWTForward = None
    DWTInverse = None


class EnergyModel(nn.Module):
    """Classifier wrapper exposing energy, logits, and probabilities."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.f = model

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.classify(x)
        energy = -torch.logsumexp(logits, dim=1)
        probs = torch.softmax(logits, dim=1)
        return energy, logits, probs


def collect_norm_affine_params(model: nn.Module) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    norm_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.GroupNorm,
        nn.LayerNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    for module in model.modules():
        if isinstance(module, norm_types) and getattr(module, "affine", True):
            if getattr(module, "weight", None) is not None:
                params.append(module.weight)
            if getattr(module, "bias", None) is not None:
                params.append(module.bias)
    return params


def build_norm_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    params = collect_norm_affine_params(model)
    if not params:
        raise RuntimeError("No affine normalization parameters found.")
    return torch.optim.Adam(params, lr=lr)


class WaveletAdapter:
    def __init__(self, levels: int = 3, wave: str = "haar"):
        if not WAVELET_AVAILABLE:
            raise ImportError(
                "pytorch_wavelets is required. Install with: pip install pytorch_wavelets"
            )
        self.levels = levels
        self.wave = wave
        self._dwt: Optional[DWTForward] = None
        self._idwt: Optional[DWTInverse] = None
        self._device: Optional[torch.device] = None

    def ensure(self, device: torch.device) -> None:
        if self._dwt is None or self._device != device:
            self._dwt = DWTForward(J=self.levels, wave=self.wave, mode="reflect").to(device)
            self._idwt = DWTInverse(wave=self.wave, mode="reflect").to(device)
            self._device = device

    def decompose(self, x: torch.Tensor):
        return self._dwt(x)

    def reconstruct(self, yl: torch.Tensor, yh: List[torch.Tensor]) -> torch.Tensor:
        return self._idwt((yl, yh))


def find_classifier_head(model: nn.Module) -> nn.Linear:
    for name in ("fc", "linear", "classifier", "head"):
        if hasattr(model, name):
            module = getattr(model, name)
            if isinstance(module, nn.Linear):
                return module
    last_linear = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    if last_linear is None:
        raise RuntimeError("No nn.Linear classifier head found.")
    return last_linear


@torch.no_grad()
def classifier_anchor(energy_model: EnergyModel, y_hat: torch.Tensor) -> torch.Tensor:
    """
    Compute f_bar_{y_hat} = W^T W_{y_hat} in logit space.
    Returns shape (B, K).
    """
    head = find_classifier_head(energy_model.f)
    W = head.weight.detach()   # (K, d)
    W_y = W[y_hat]             # (B, d)
    return torch.einsum("kd,bd->bk", W, W_y)


# ---------------------------------------------------------------------------
# FIX 1: Per-sample confidence-adaptive noise
#
# Old code collapsed probs to a scalar batch mean before computing gamma_k,
# so every sample in the batch shared the same noise magnitude.  The spec
# says Gamma_k = beta * exp(C(x_tilde; theta) - C0) where C is the
# per-sample max confidence.  We now compute a (B,) gamma_k tensor and
# broadcast it to the shape of each wavelet band when adding noise.
# ---------------------------------------------------------------------------
def _per_sample_gamma(
    probs: torch.Tensor,          # (B, K)
    beta: float,
    conf_threshold: float,
    fixed_noise: bool,
) -> torch.Tensor:
    """Return per-sample noise scale, shape (B,)."""
    if fixed_noise:
        B = probs.size(0)
        return probs.new_full((B,), beta)
    c_k = probs.max(dim=-1).values                          # (B,)
    exponent = (c_k - conf_threshold).clamp(-5.0, 5.0)
    return beta * exponent.exp()                            # (B,)


def _broadcast_to_band(gamma_k: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
    """
    gamma_k : (B,)
    band     : (B, C, H, W, 3)  — pytorch_wavelets HF layout
    Returns gamma_k reshaped to (B, 1, 1, 1, 1) for broadcasting.
    """
    view_shape = (gamma_k.size(0),) + (1,) * (band.dim() - 1)
    return gamma_k.view(view_shape)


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
    fixed_noise: bool = False,
) -> torch.Tensor:
    """
    Stage 1 + Stage 2.

    Stage 1:
      - wavelet decomposition
      - freeze LL coefficients
      - initialize delta = 0
      - compute class anchor

    Stage 2:
      - K-step HF-ASGLD in high-frequency subspace only
      - noise scale is computed *per sample* (FIX 1)
    """
    wavelet.ensure(x_test.device)

    with torch.no_grad():
        yl, yh_base = wavelet.decompose(x_test)
        yl = yl.detach()
        yh_base = [band.detach() for band in yh_base]
        r_levels = [max(r * band.std().item(), 1e-6) for band in yh_base]
        f_bar_y = classifier_anchor(energy_model, y_hat)

    deltas = [torch.zeros_like(band) for band in yh_base]

    for _ in range(K):
        yh_perturbed = [base + delta for base, delta in zip(yh_base, deltas)]
        x_tilde = wavelet.reconstruct(yl, yh_perturbed).detach().requires_grad_(True)

        energy, logits, probs = energy_model(x_tilde)
        s_k = F.cosine_similarity(logits, f_bar_y, dim=-1)           # (B,)
        joint_loss = energy.mean() + gamma * (1.0 - s_k.mean())

        grad_x = torch.autograd.grad(
            joint_loss, x_tilde, retain_graph=False, create_graph=False
        )[0]

        with torch.no_grad():
            _, grad_yh = wavelet.decompose(grad_x)

            # FIX 1: per-sample noise magnitude, shape (B,)
            gamma_k = _per_sample_gamma(probs, beta, conf_threshold, fixed_noise)

            for level_idx in range(len(deltas)):
                band = deltas[level_idx]
                eps = torch.randn_like(band)
                noise_scale = _broadcast_to_band(gamma_k, band)     # (B,1,1,1,1)

                deltas[level_idx] = (
                    band
                    - alpha * grad_yh[level_idx]
                    + noise_scale * math.sqrt(alpha) * eps
                ).clamp(-r_levels[level_idx], r_levels[level_idx])

    with torch.no_grad():
        final_yh = [base + delta for base, delta in zip(yh_base, deltas)]
        return wavelet.reconstruct(yl, final_yh).detach()


# ---------------------------------------------------------------------------
# FIX 2: Per-sample validity gate
#
# Old code computed c_final and s_final as scalar batch means, so a batch
# where half the samples fail both thresholds could still pass the gate if
# the *average* is above threshold.  The spec says accept confabulation only
# if EACH sample satisfies C >= C0 AND S >= S*.  We now build a boolean mask
# and include only valid samples in the CD loss.  If no samples are valid the
# optimizer step is skipped entirely, matching the spec.
# ---------------------------------------------------------------------------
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
    use_gate: bool = True,
    fixed_noise: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    Stage 3 + Stage 4.

    Gate and CD loss now operate per-sample (FIX 2).
    """
    with torch.no_grad():
        _, logits0, _ = energy_model(x_test)
        y_hat = logits0.argmax(dim=1)

    x_tilde_K = hf_asgld(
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
    )

    with torch.no_grad():
        _, logits_fake, probs_fake = energy_model(x_tilde_K)
        f_bar_y = classifier_anchor(energy_model, y_hat)

        # FIX 2: per-sample confidence and cosine similarity — shape (B,)
        c_per_sample = probs_fake.max(dim=-1).values
        s_per_sample = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)

        if use_gate:
            valid_mask = (c_per_sample >= conf_threshold) & (s_per_sample >= cosine_threshold)
        else:
            valid_mask = torch.ones(x_test.size(0), dtype=torch.bool, device=x_test.device)

        num_valid = int(valid_mask.sum().item())

    did_update = False
    if num_valid > 0:
        # Only the valid subset contributes to the CD loss.
        energy_real, _, _ = energy_model(x_test[valid_mask])
        energy_fake, _, _ = energy_model(x_tilde_K[valid_mask].detach())
        loss_tta = (energy_real - energy_fake).mean()

        optimizer.zero_grad(set_to_none=True)
        loss_tta.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    info = {
        "did_update": did_update,
        "num_valid": num_valid,
        "num_total": x_test.size(0),
        # Means over the full batch for logging; gate uses per-sample values.
        "conf_mean": c_per_sample.mean().item(),
        "cosine_mean": s_per_sample.mean().item(),
    }
    return logits_out, info


class HFWSTTA(nn.Module):
    """
    Final-algorithm-aligned HF-WS-TTA.

    Fixes applied vs. the original implementation:
      FIX 1 — adaptive noise is now per-sample, not a batch-mean scalar.
      FIX 2 — validity gate is now per-sample; only valid samples enter the
               CD loss.  If none are valid the optimizer step is skipped.
      FIX 3 — episodic mode no longer re-enters burn-in on every call.
               Burn-in is a stream-level concept (calibrate BN stats); it is
               meaningless when each forward() call is an independent episode.
               When episodic=True the burn-in counter is bypassed entirely.
      FIX 4 — skip counter accumulates *samples* skipped in one adaptation
               step per batch, not samples × steps_per_batch.  skip_rate is
               therefore bounded in [0, 1].
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        burn_in: int = 64,
        dwt_levels: int = 3,
        sgld_steps: int = 20,
        sgld_lr: float = 0.01,
        perturb_budget: float = 0.5,
        base_noise: float = 0.1,
        lcs_weight: float = 1.0,
        conf_threshold: float = 0.7,
        cosine_threshold: float = 0.9,
        wave: str = "haar",
        steps_per_batch: int = 1,
        episodic: bool = False,
        use_gate: bool = True,
        fixed_noise: bool = False,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer = optimizer
        self.wavelet = WaveletAdapter(levels=dwt_levels, wave=wave)

        self.burn_in = burn_in
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.perturb_budget = perturb_budget
        self.base_noise = base_noise
        self.lcs_weight = lcs_weight
        self.conf_threshold = conf_threshold
        self.cosine_threshold = cosine_threshold
        self.steps_per_batch = steps_per_batch
        self.episodic = episodic
        self.use_gate = use_gate
        self.fixed_noise = fixed_noise

        # Counters — num_skipped counts *samples* whose gate failed, not
        # (samples × steps_per_batch), so skip_rate stays in [0, 1].
        self.num_seen = 0
        self.num_skipped = 0

        self._model_state = {
            k: v.detach().clone() for k, v in self.energy_model.state_dict().items()
        }
        self._optim_state = optimizer.state_dict()

    def reset(self) -> None:
        self.energy_model.load_state_dict(self._model_state)
        self.optimizer.load_state_dict(self._optim_state)
        # FIX 3: do NOT reset num_seen here; see forward() for the episodic
        # burn-in bypass.  We reset num_skipped to keep per-episode stats.
        self.num_skipped = 0

    def forward(self, x: torch.Tensor, if_adapt: bool = True) -> torch.Tensor:
        # FIX 3: in episodic mode reset model/optimizer but bypass burn-in.
        # Burn-in calibrates BN stats over a warm-up stream; it has no
        # meaning when each call is an independent test episode.
        if self.episodic:
            self.reset()

        self.num_seen += x.size(0)

        # FIX 3: burn-in only applies in non-episodic (streaming) mode.
        in_burn_in = (not self.episodic) and (self.num_seen <= self.burn_in)
        if in_burn_in or not if_adapt:
            with torch.no_grad():
                return self.energy_model.classify(x)

        out = None
        # FIX 4: track whether *any* step updated; count skipped samples once
        # per batch rather than once per step.
        any_update = False
        for _ in range(self.steps_per_batch):
            out, info = forward_and_adapt(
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
            )
            if info["did_update"]:
                any_update = True

        # FIX 4: count skipped samples once per batch, not once per step.
        if not any_update:
            self.num_skipped += x.size(0)

        return out

    def stats(self) -> dict:
        # FIX 4: denominator is post-burn-in samples seen, so skip_rate in [0,1].
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "num_seen": self.num_seen,
            "num_skipped": self.num_skipped,
            "skip_rate": self.num_skipped / max(post_burn_in, 1),
        }
