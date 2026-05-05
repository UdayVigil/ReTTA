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
    """
    Return only affine normalization parameters.
    This is the safest way to keep the implementation aligned with the algorithm.
    """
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
            raise ImportError("pytorch_wavelets is required. Install with: pip install pytorch_wavelets")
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
    Compute \bar{f}_{ŷ} = W^T W_ŷ in logit space.
    Returns shape (B, K).
    """
    head = find_classifier_head(energy_model.f)
    W = head.weight.detach()  # (K, d)
    W_y = W[y_hat]            # (B, d)
    return torch.einsum("kd,bd->bk", W, W_y)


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
    Stage 1 + Stage 2 from the final algorithm.

    Stage 1:
      - wavelet decomposition
      - freeze LL
      - initialize delta = 0
      - compute class anchor

    Stage 2:
      - K-step HF-ASGLD in high-frequency coefficients only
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
        s_k = F.cosine_similarity(logits, f_bar_y, dim=-1)
        joint_loss = energy.mean() + gamma * (1.0 - s_k.mean())

        grad_x = torch.autograd.grad(joint_loss, x_tilde, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            _, grad_yh = wavelet.decompose(grad_x)
            if fixed_noise:
                gamma_k = beta
            else:
                c_k = probs.max(dim=-1).values.mean().item()
                exponent = max(min(c_k - conf_threshold, 5.0), -5.0)
                gamma_k = beta * math.exp(exponent)

            for level_idx in range(len(deltas)):
                eps = torch.randn_like(deltas[level_idx])
                deltas[level_idx] = deltas[level_idx] - alpha * grad_yh[level_idx]
                deltas[level_idx] = deltas[level_idx] + gamma_k * math.sqrt(alpha) * eps
                deltas[level_idx] = deltas[level_idx].clamp(-r_levels[level_idx], r_levels[level_idx])

    with torch.no_grad():
        final_yh = [base + delta for base, delta in zip(yh_base, deltas)]
        return wavelet.reconstruct(yl, final_yh).detach()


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
    Stage 3 + Stage 4 from the final algorithm.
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
        c_final = probs_fake.max(dim=-1).values.mean().item()
        s_final = F.cosine_similarity(logits_fake, f_bar_y, dim=-1).mean().item()

    did_update = False
    if (not use_gate) or (c_final >= conf_threshold and s_final >= cosine_threshold):
        energy_real, _, _ = energy_model(x_test)
        energy_fake, _, _ = energy_model(x_tilde_K.detach())
        loss_tta = (energy_real - energy_fake).mean()

        optimizer.zero_grad(set_to_none=True)
        loss_tta.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    info = {
        "did_update": did_update,
        "conf_final": c_final,
        "cosine_final": s_final,
    }
    return logits_out, info


class HFWSTTA(nn.Module):
    """
    Final-algorithm-aligned HF-WS-TTA.

    Important constraints kept explicit:
      - only normalization affine params should be optimized
      - low-frequency wavelet residual is frozen during confabulation
      - CD update uses original x_test and final confabulation x_tilde_K
      - prediction is always on the original x_test after the optional update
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

        self.num_seen = 0
        self.num_skipped = 0

        self._model_state = {k: v.detach().clone() for k, v in self.energy_model.state_dict().items()}
        self._optim_state = optimizer.state_dict()

    def reset(self) -> None:
        self.energy_model.load_state_dict(self._model_state)
        self.optimizer.load_state_dict(self._optim_state)
        self.num_seen = 0
        self.num_skipped = 0

    def forward(self, x: torch.Tensor, if_adapt: bool = True) -> torch.Tensor:
        if self.episodic:
            self.reset()

        self.num_seen += x.size(0)

        if self.num_seen <= self.burn_in:
            with torch.no_grad():
                return self.energy_model.classify(x)

        if not if_adapt:
            with torch.no_grad():
                return self.energy_model.classify(x)

        out = None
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
            if not info["did_update"]:
                self.num_skipped += x.size(0)
        return out

    def stats(self) -> dict:
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "num_seen": self.num_seen,
            "num_skipped": self.num_skipped,
            "skip_rate": self.num_skipped / max(post_burn_in, 1),
        }
