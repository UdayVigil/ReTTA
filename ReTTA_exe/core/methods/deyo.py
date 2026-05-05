"""
DeYO — Entropy is Not Enough for Test-Time Adaptation:
        From the Perspective of Disentangled Factors
Lee et al., ICLR 2024

Sample selection via two filters:
  1. Entropy filter  : keep samples with H(x) < e_margin
  2. PLPD filter     : keep samples whose pseudo-label probability
                       is stable under a destructive augmentation
                       PLPD = |p(y_hat|x) - p(y_hat|flip(x))|  < plpd_threshold
Then minimise entropy on the surviving samples.
"""

import math
import torch
import torch.nn as nn
from copy import deepcopy


class DeYO(nn.Module):
    def __init__(self, model: nn.Module, optimizer,
                 steps: int = 1, episodic: bool = False,
                 num_classes: int = 10,
                 plpd_threshold: float = 0.2):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.e_margin = math.log(num_classes) * 0.4
        self.plpd_threshold = plpd_threshold
        self.model_state = deepcopy(model.state_dict())
        self.optimizer_state = deepcopy(optimizer.state_dict())

    def forward(self, x: torch.Tensor, if_adapt: bool = True) -> torch.Tensor:
        if self.episodic:
            self._reset()
        if if_adapt:
            for _ in range(self.steps):
                outputs = self._adapt_step(x)
        else:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()
    def _adapt_step(self, x: torch.Tensor) -> torch.Tensor:
        self.model.train()
        logits = self.model(x)
        probs = logits.softmax(1)
        entropy = -(probs * (probs + 1e-8).log()).sum(1)

        # ── Filter 1: entropy ─────────────────────────────────────────────────
        mask_e = entropy < self.e_margin
        if mask_e.sum() == 0:
            return logits.detach()

        x_filt = x[mask_e]
        probs_filt = probs[mask_e].detach()
        pseudo = probs_filt.argmax(1)

        # ── Filter 2: PLPD (horizontal flip) ──────────────────────────────────
        with torch.no_grad():
            self.model.eval()
            probs_aug = self.model(torch.flip(x_filt, dims=[3])).softmax(1)
            self.model.train()

        idx = torch.arange(len(pseudo), device=x.device)
        plpd = (probs_filt[idx, pseudo] - probs_aug[idx, pseudo]).abs()
        mask_p = plpd < self.plpd_threshold
        if mask_p.sum() == 0:
            return logits.detach()

        # ── Entropy minimisation on selected samples ───────────────────────────
        sel_logits = logits[mask_e][mask_p]
        sel_probs = sel_logits.softmax(1)
        loss = -(sel_probs * (sel_probs + 1e-8).log()).sum(1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return logits.detach()

    def reset(self):
        self._reset()

    def _reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
