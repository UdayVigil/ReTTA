"""
AEA — Augmentation-based Entropy Alignment
(as compared in ReTTA, NeurIPS 2024)

For each test batch:
  1. Forward pass on original x  → p(y|x)
  2. Forward pass on augmented x → p(y|aug(x))  (no grad)
  3. Loss = H(p(y|x))  +  KL( p(y|x) || p(y|aug(x)) )

The KL term forces consistent predictions across augmentations
while H drives down overall uncertainty.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


class AEA(nn.Module):
    def __init__(self, model: nn.Module, optimizer,
                 steps: int = 1, episodic: bool = False,
                 lam: float = 1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.lam = lam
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

        # ── Original forward ───────────────────────────────────────────────────
        logits = self.model(x)
        probs = logits.softmax(1)

        # ── Entropy loss ───────────────────────────────────────────────────────
        loss_h = -(probs * (probs + 1e-8).log()).sum(1).mean()

        # ── Augmented forward (horizontal flip, no grad) ───────────────────────
        with torch.no_grad():
            self.model.eval()
            probs_aug = self.model(torch.flip(x, dims=[3])).softmax(1)
            self.model.train()

        # ── KL alignment: KL( p_orig || p_aug ) ───────────────────────────────
        loss_kl = F.kl_div(
            (probs_aug + 1e-8).log(),
            probs,
            reduction='batchmean'
        )

        loss = loss_h + self.lam * loss_kl
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return logits.detach()

    def reset(self):
        self._reset()

    def _reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
