"""HF-WS-TTA with a persistent replay buffer (TEA-style).

Key difference from hf_ws_tta.py:
  - A 10 000-sample replay buffer stores previously generated negative images.
  - Each adaptation step seeds SGLD from buffer samples (with reinit_freq chance
    of re-initialising from uniform noise) rather than always starting from x_test.
  - After SGLD, the final chain states are written back into the buffer.
  - The contrastive CD loss uses energy(x_real) - energy(x_buffer_fake), exactly
    like TEA but with HF-wavelet SGLD chains instead of pixel-space chains.
  - The LCS classifier anchor is dropped for buffer samples (no per-sample y_hat),
    keeping the sampling unconditional and consistent with long-running chains.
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


# ── wavelet helpers (identical to hf_ws_tta.py) ──────────────────────────────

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
            raise ImportError("pytorch_wavelets is required for HF-WS-TTA-Buf")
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


def _per_level_clip_budget(band: torch.Tensor, r: float) -> float:
    d = band.dim()
    if d < 2:
        return max(float(r * band.std(unbiased=False).item()), 1e-6)
    st = band.std(dim=tuple(range(1, d)), unbiased=False).mean()
    return max(float(r * st.item()), 1e-6)


# ── replay buffer helpers ─────────────────────────────────────────────────────

def _init_buffer(buffer_size: int, im_sz: int = 32, n_ch: int = 3) -> torch.Tensor:
    return torch.FloatTensor(buffer_size, n_ch, im_sz, im_sz).uniform_(-1, 1)


def _sample_buffer(
    replay_buffer: torch.Tensor,
    bs: int,
    reinit_freq: float,
    im_sz: int,
    n_ch: int,
    device: torch.device,
):
    """Return (samples, buffer_inds) exactly like energy.py sample_p_0."""
    buffer_size = replay_buffer.size(0)
    inds = torch.randint(0, buffer_size, (bs,))
    buf_samples = replay_buffer[inds].to(device)
    rand_samples = torch.FloatTensor(bs, n_ch, im_sz, im_sz).uniform_(-1, 1).to(device)
    choose_random = (torch.rand(bs, device=device) < reinit_freq).float()[:, None, None, None]
    samples = choose_random * rand_samples + (1 - choose_random) * buf_samples
    return samples, inds


# ── HF-wavelet SGLD on arbitrary seed images ─────────────────────────────────

@torch.enable_grad()
def _hf_sgld_from_seeds(
    energy_model: EnergyModel,
    x_seed: torch.Tensor,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    noise_std: float,
) -> torch.Tensor:
    """Unconditional HF-wavelet SGLD starting from x_seed.

    LL subband is always frozen (only HF subbands are perturbed), consistent
    with the core invariant of HF-WS-TTA.
    """
    wavelet.ensure(x_seed.device)

    with torch.no_grad():
        yl_base, yh_base = wavelet.decompose(x_seed)
        yl_base = yl_base.detach()
        yh_base = [band.detach() for band in yh_base]
        budgets = [_per_level_clip_budget(band, r) for band in yh_base]

    deltas = [torch.zeros_like(band) for band in yh_base]

    for _ in range(K):
        yh_perturbed = [base + delta for base, delta in zip(yh_base, deltas)]
        x_tilde = wavelet.reconstruct(yl_base, yh_perturbed).detach().requires_grad_(True)

        energy, _, _ = energy_model(x_tilde)
        grad_x = torch.autograd.grad(energy.sum(), x_tilde, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            _, grad_yh = wavelet.decompose(grad_x)
            for level_idx in range(len(deltas)):
                band = deltas[level_idx]
                eps = torch.randn_like(band)
                deltas[level_idx] = (
                    band
                    - alpha * grad_yh[level_idx]
                    + noise_std * math.sqrt(alpha) * eps
                ).clamp(-budgets[level_idx], budgets[level_idx])

    with torch.no_grad():
        final_yh = [base + delta for base, delta in zip(yh_base, deltas)]
        return wavelet.reconstruct(yl_base, final_yh).detach()


# ── per-batch adaptation step ─────────────────────────────────────────────────

@torch.enable_grad()
def forward_and_adapt(
    x_test: torch.Tensor,
    energy_model: EnergyModel,
    optimizer: torch.optim.Optimizer,
    replay_buffer: torch.Tensor,
    wavelet: WaveletAdapter,
    K: int,
    alpha: float,
    r: float,
    noise_std: float,
    reinit_freq: float,
    conf_threshold: float,
    cosine_threshold: float,
    use_gate: bool,
    im_sz: int,
    n_ch: int,
):
    bs = x_test.size(0)
    device = x_test.device

    # 1. Draw seeds from the replay buffer (or random noise)
    x_seed, buf_inds = _sample_buffer(
        replay_buffer, bs=bs, reinit_freq=reinit_freq,
        im_sz=im_sz, n_ch=n_ch, device=device,
    )

    # 2. Run HF-wavelet SGLD from those seeds
    energy_model.eval()
    x_fake = _hf_sgld_from_seeds(
        energy_model=energy_model,
        x_seed=x_seed,
        wavelet=wavelet,
        K=K,
        alpha=alpha,
        r=r,
        noise_std=noise_std,
    )
    energy_model.train()

    # 3. Write final chain states back into the buffer
    replay_buffer[buf_inds] = x_fake.cpu()

    # 4. Optional gate: check confidence + cosine of fakes
    did_update = False
    if use_gate:
        with torch.no_grad():
            _, logits_fake, probs_fake = energy_model(x_fake)
            y_fake = logits_fake.argmax(dim=1)
            from core.adazoo.hf_ws_tta import _find_classifier_head
            head = _find_classifier_head(energy_model.f)
            W = head.weight.detach()
            f_bar_y = torch.einsum("kd,bd->bk", W, W[y_fake])
            conf = probs_fake.max(dim=-1).values
            cosine = F.cosine_similarity(logits_fake, f_bar_y, dim=-1)
            valid_mask = (conf >= conf_threshold) & (cosine >= cosine_threshold)
    else:
        valid_mask = torch.ones(bs, dtype=torch.bool, device=device)

    if int(valid_mask.sum().item()) > 0:
        energy_real, _, _ = energy_model(x_test[valid_mask])
        energy_fake_v, _, _ = energy_model(x_fake[valid_mask].detach())
        loss = (energy_real - energy_fake_v).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        did_update = True

    with torch.no_grad():
        logits_out = energy_model.classify(x_test)

    return logits_out, did_update


# ── module ────────────────────────────────────────────────────────────────────

class HF_WS_TTA_Buf(nn.Module):
    """HF-WS-TTA with a persistent replay buffer for high-frequency SGLD chains."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        burnin: int = 64,
        buffer_size: int = 10000,
        reinit_freq: float = 0.05,
        dwt_levels: int = 3,
        sgld_steps: int = 20,
        sgld_lr: float = 0.01,
        pertub_budget: float = 0.5,
        base_noise: float = 0.01,
        conf_threshold: float = 0.7,
        cosine_threshold: float = 0.9,
        wave: str = "haar",
        use_gate: bool = False,
        im_sz: int = 32,
        n_ch: int = 3,
        logger=None,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.use_gate = use_gate

        self.burn_in = burnin
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.perturb_budget = pertub_budget
        self.base_noise = base_noise
        self.conf_threshold = conf_threshold
        self.cosine_threshold = cosine_threshold
        self.reinit_freq = reinit_freq

        self.im_sz = im_sz
        self.n_ch = n_ch

        self.replay_buffer = _init_buffer(buffer_size, im_sz=im_sz, n_ch=n_ch)
        self.wavelet = WaveletAdapter(levels=dwt_levels, wave=wave)

        self.num_seen = 0
        self.num_skipped = 0

        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.energy_model, self.optimizer)
        self.logger = logger

    def reset(self):
        load_model_and_optimizer(self.energy_model, self.optimizer, self.model_state, self.optimizer_state)
        self.num_skipped = 0
        self.num_seen = 0

    def _adapt(self, x: torch.Tensor) -> torch.Tensor:
        out = None
        any_update = False
        for _ in range(self.steps):
            out, did_update = forward_and_adapt(
                x_test=x,
                energy_model=self.energy_model,
                optimizer=self.optimizer,
                replay_buffer=self.replay_buffer,
                wavelet=self.wavelet,
                K=self.sgld_steps,
                alpha=self.sgld_lr,
                r=self.perturb_budget,
                noise_std=self.base_noise,
                reinit_freq=self.reinit_freq,
                conf_threshold=self.conf_threshold,
                cosine_threshold=self.cosine_threshold,
                use_gate=self.use_gate,
                im_sz=self.im_sz,
                n_ch=self.n_ch,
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

        # Burn-in: entire batch still within warm-up window
        if (not self.episodic) and (seen_before + b <= self.burn_in):
            self.num_seen += b
            with torch.no_grad():
                return self.energy_model.classify(x)

        # Batch straddles the burn-in boundary
        if (not self.episodic) and (seen_before < self.burn_in) and (seen_before + b > self.burn_in):
            n_burn = self.burn_in - seen_before
            x_b, x_a = x[:n_burn], x[n_burn:]
            with torch.no_grad():
                logits_b = self.energy_model.classify(x_b)
            out_a = self._adapt(x_a)
            self.num_seen += b
            return torch.cat([logits_b, out_a], dim=0)

        # Normal post-burn-in adaptation
        self.num_seen += b
        return self._adapt(x)

    def get_stats(self):
        post_burn_in = max(self.num_seen - self.burn_in, 0)
        return {
            "samples_seen": self.num_seen,
            "gate_skips": self.num_skipped,
            "skip_rate": self.num_skipped / max(post_burn_in, 1),
        }
