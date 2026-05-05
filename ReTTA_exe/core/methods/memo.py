"""
MEMO — Test Time Robustness via Adaptation and Augmentation
Zhang et al., NeurIPS 2022

For each test sample:
  1. Generate N random augmentations
  2. Compute marginal entropy: H(E_aug[p(y|aug(x))])
  3. Minimise marginal entropy → update norm-layer params
"""

import random
import torch
import torch.nn as nn
from copy import deepcopy
import torchvision.transforms.functional as TF


def _marginal_entropy(logits: torch.Tensor) -> torch.Tensor:
    """H( mean_aug( softmax(logits) ) ) — scalar."""
    probs = logits.softmax(1).mean(0)
    return -(probs * (probs + 1e-8).log()).sum()


def _augment(x: torch.Tensor, img_size: int) -> torch.Tensor:
    """Random augmentation on a single CHW tensor."""
    if random.random() > 0.5:
        x = TF.hflip(x)
    pad = max(img_size // 8, 1)
    x = TF.pad(x, pad)
    i = random.randint(0, 2 * pad)
    j = random.randint(0, 2 * pad)
    x = TF.crop(x, i, j, img_size, img_size)
    return x


class MEMO(nn.Module):
    def __init__(self, model: nn.Module, optimizer,
                 steps: int = 1, episodic: bool = False,
                 n_augmentations: int = 32, img_size: int = 32):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.n_aug = n_augmentations
        self.img_size = img_size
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
        results = []
        for i in range(x.shape[0]):
            xi = x[i]
            augs = torch.stack([
                _augment(xi.clone(), self.img_size)
                for _ in range(self.n_aug)
            ]).to(x.device)
            logits = self.model(augs)
            loss = _marginal_entropy(logits)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                results.append(self.model(xi.unsqueeze(0)))
        return torch.cat(results, 0).detach()

    def reset(self):
        self._reset()

    def _reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
