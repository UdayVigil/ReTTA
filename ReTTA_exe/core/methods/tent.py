"""
TENT — Test-time Entropy Minimization (baseline)
Wang et al., ICLR 2021

Adapts a model by minimizing prediction entropy on each test batch.
Only normalization layer affine parameters are updated.

Loss: L_EM(θ) = -Σ_k p_k · log p_k
"""

import torch
import torch.nn as nn
from copy import deepcopy

from core.losses.entropy import entropy_loss


class Tent(nn.Module):
    def __init__(self, model: nn.Module, optimizer, steps: int = 1,
                 episodic: bool = False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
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
        loss = entropy_loss(logits)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return logits.detach()

    def reset(self):
        self._reset()

    def _reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
