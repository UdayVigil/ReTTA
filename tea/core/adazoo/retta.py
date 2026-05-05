"""
ReTTA — Rethinking Entropy in Test-Time Adaptation (NeurIPS 2024)
Adapted for TEA framework interface.

L_ReTTA = L_EM + λ1 · L_SSM + λ2 · L_TCC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from core.param import load_model_and_optimizer, copy_model_and_optimizer


# ── Loss functions ────────────────────────────────────────────────────────────

def entropy_loss(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()

def tcc_loss(logits):
    pseudo_labels = logits.argmax(dim=1)
    return F.cross_entropy(logits, pseudo_labels)

def ssm_loss(model, x, n_ssm=4):
    # Use only n_ssm samples to limit memory for second-order gradients
    x_sub = x[:n_ssm].detach().requires_grad_(True)
    logits = model(x_sub)
    energy = -logits.logsumexp(dim=1)
    score = torch.autograd.grad(energy.sum(), x_sub, create_graph=True)[0]
    v = torch.randn_like(x_sub)
    vs = (v * score).flatten(start_dim=1).sum(dim=1)
    Hv = torch.autograd.grad(vs.sum(), x_sub, create_graph=True)[0]
    vHv = (v * Hv).flatten(start_dim=1).sum(dim=1)
    return (vHv + 0.5 * vs.pow(2)).mean()

def _flat_grad(loss, params, retain_graph=False):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph,
                                allow_unused=True, create_graph=False)
    return torch.cat([
        g.flatten() if g is not None else torch.zeros_like(p).flatten()
        for g, p in zip(grads, params)
    ])

def compute_lambda1(g_em, g_ssm):
    diff = g_ssm - g_em
    denom = diff.dot(diff) + 1e-8
    alpha = diff.dot(g_ssm) / denom
    alpha = alpha.item()
    if abs(alpha) < 1e-8:
        return 1.0
    lam1 = (1.0 - alpha) / (alpha + 1e-8)
    return float(max(min(lam1, 1.0), 0.0))


# ── ReTTA Module ──────────────────────────────────────────────────────────────

class ReTTA(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False, lambda2=1.0, use_ssm=True):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.lambda2 = lambda2
        self.use_ssm = use_ssm
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, if_adapt=True, counter=None, if_vis=False):
        if self.episodic:
            self.reset()
        if if_adapt:
            for _ in range(self.steps):
                outputs = self._adapt_step(x)
        else:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()
    def _adapt_step(self, x):
        self.model.train()
        ada_params = [p for p in self.model.parameters() if p.requires_grad]

        logits  = self.model(x)
        loss_em = entropy_loss(logits)

        if self.use_ssm:
            loss_ssm = ssm_loss(self.model, x)
            g_em  = _flat_grad(loss_em,  ada_params, retain_graph=True)
            g_ssm = _flat_grad(loss_ssm, ada_params, retain_graph=True)
            lam1  = compute_lambda1(g_em, g_ssm)
        else:
            loss_ssm = torch.tensor(0.0, device=x.device)
            lam1 = 0.0

        loss_tcc   = tcc_loss(logits)
        total_loss = loss_em + lam1 * loss_ssm + self.lambda2 * loss_tcc

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return logits.detach()

    def reset(self):
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
