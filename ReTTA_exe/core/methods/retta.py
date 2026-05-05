"""
ReTTA — Rethinking Entropy in Test-Time Adaptation
(NeurIPS 2024 — Park et al.)

=============================================================================
TOTAL OBJECTIVE (Eq. 17):
=============================================================================

    L_ReTTA(θ) = L_EM(θ)  +  λ1(α) · L_SSM(θ)  +  λ2 · L_TCC(θ)

where:
    L_EM   = entropy minimization          (reduce prediction uncertainty)
    L_SSM  = sliced score matching         (energy-based likelihood alignment)
    L_TCC  = targeted class convergence    (pseudo-label cross-entropy)
    λ1(α)  = self-adjusting weight         (computed per batch)
    λ2     = fixed hyperparameter          (default = 1.0)

=============================================================================
SELF-ADJUSTING COEFFICIENT (Eq. 18):
=============================================================================

    α = (g_SSM - g_EM)^T · g_SSM  /  ||g_EM - g_SSM||²

    λ1(α) = max( min( (1-α)/α,  1 ),  0 )

where g_EM and g_SSM are gradients of L_EM and L_SSM w.r.t. model params θ.

This automatically balances EM and SSM per batch without manual tuning.
"""

import torch
import torch.nn as nn
from copy import deepcopy

from core.losses.entropy import entropy_loss
from core.losses.ssm import ssm_loss
from core.losses.tcc import tcc_loss


def _flat_grad(loss: torch.Tensor, params, retain_graph: bool = False) -> torch.Tensor:
    """
    Compute gradient of scalar loss w.r.t. a list of parameters,
    return as a single flattened vector.
    """
    grads = torch.autograd.grad(
        loss, params,
        retain_graph=retain_graph,
        allow_unused=True,
        create_graph=False
    )
    # Replace None grads with zeros, then flatten and concat
    flat = torch.cat([
        g.flatten() if g is not None else torch.zeros_like(p).flatten()
        for g, p in zip(grads, params)
    ])
    return flat


def compute_lambda1(g_em: torch.Tensor, g_ssm: torch.Tensor) -> float:
    """
    Compute the self-adjusting balancing coefficient λ1.

    Formula (Eq. 18):
        α = (g_ssm - g_em)^T · g_ssm  /  ||g_em - g_ssm||²
        λ1(α) = clip( (1-α)/α, 0, 1 )

    Args:
        g_em  : flattened gradient vector of L_EM  w.r.t. θ
        g_ssm : flattened gradient vector of L_SSM w.r.t. θ

    Returns:
        λ1 as a Python float
    """
    diff = g_ssm - g_em
    denom = diff.dot(diff) + 1e-8
    alpha = diff.dot(g_ssm) / denom
    alpha = alpha.item()

    # λ1 = (1-α)/α, clipped to [0, 1]
    if abs(alpha) < 1e-8:
        return 1.0
    lam1 = (1.0 - alpha) / (alpha + 1e-8)
    return float(max(min(lam1, 1.0), 0.0))


class ReTTA(nn.Module):
    """
    ReTTA adapter — wraps a pre-trained model and adapts it at test time.

    Only the normalization layer parameters (BatchNorm / GroupNorm / LayerNorm
    affine scale γ and shift β) are updated. All other weights are frozen.

    Args:
        model      : pre-trained classifier (already configured for TTA)
        optimizer  : optimizer over normalization params only
        steps      : number of gradient update steps per test batch (default=1)
        episodic   : if True, reset model to source weights every batch
        lambda2    : weight for TCC loss (default=1.0)
    """

    def __init__(self, model: nn.Module, optimizer, steps: int = 1,
                 episodic: bool = False, lambda2: float = 1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.lambda2 = lambda2

        # Save initial weights so we can reset if episodic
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
        """
        One adaptation step implementing Eq. 17:
            L_ReTTA = L_EM + λ1 · L_SSM + λ2 · L_TCC

        Steps:
            1. Compute L_EM and L_SSM
            2. Get their gradients w.r.t. θ → compute λ1(α)
            3. Add λ2 · L_TCC
            4. Backward + optimizer step
        """
        self.model.train()

        # Collect the adapted parameters (normalization layer affines)
        ada_params = [p for p in self.model.parameters() if p.requires_grad]

        # ── Step 1: compute L_EM ─────────────────────────────────────────────
        logits = self.model(x)                    # (B, K)
        loss_em = entropy_loss(logits)            # scalar

        # ── Step 2: compute L_SSM ────────────────────────────────────────────
        loss_ssm = ssm_loss(self.model, x)        # scalar

        # ── Step 3: compute self-adjusting λ1 ───────────────────────────────
        # Need gradients of each loss w.r.t. θ (retain_graph for L_SSM
        # because we need a second backward for the final combined loss)
        g_em  = _flat_grad(loss_em,  ada_params, retain_graph=True)
        g_ssm = _flat_grad(loss_ssm, ada_params, retain_graph=True)
        lam1  = compute_lambda1(g_em, g_ssm)

        # ── Step 4: compute L_TCC ────────────────────────────────────────────
        # Re-use the logits we already have (from the same forward pass)
        loss_tcc = tcc_loss(logits)               # scalar

        # ── Step 5: combined loss + update ───────────────────────────────────
        # L_ReTTA = L_EM + λ1 · L_SSM + λ2 · L_TCC   (Eq. 17)
        total_loss = loss_em + lam1 * loss_ssm + self.lambda2 * loss_tcc

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return logits.detach()

    def reset(self):
        """Public reset for episodic mode or between corruption types."""
        self._reset()

    def _reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
