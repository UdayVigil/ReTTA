"""
Sliced Score Matching (SSM) Loss — Loss 2 of ReTTA

This is the energy-based component. It maximizes the log-likelihood of test
data under the model's learned distribution — WITHOUT generating fake samples
(unlike TEA which uses SGLD/Langevin sampling).

=============================================================================
BACKGROUND — Why energy matters (ReTTA paper, Section 3.1):
=============================================================================
The energy function is defined as:

    E_θ(x) = -log Σ_k exp(f_θ(x)[k])          ... (Eq. 3)
           = -LogSumExp(f_θ(x))

This is the negative log-partition function. Lower energy = the model thinks
this data is more likely. The marginal distribution is:

    p_θ(x) = exp(-E_θ(x)) / Z(θ)               ... (Eq. 7)

Maximizing log p_θ(x) over θ requires:

    ∇_θ E[log p_θ(x)] = E_pθ[∇_θ E_θ(x)] - E_pt[∇_θ E_θ(x)]   ... (Eq. 8)

The first term requires generating samples from p_θ (like TEA does with SGLD).
ReTTA avoids this by using Fisher Divergence + Sliced Score Matching.

=============================================================================
KEY INSIGHT (Lemma 3 from paper):
=============================================================================
A one-step Langevin update from x_t ~ p_t(x) approximates the gradient of
the Fisher Divergence between p_t and p_θ:

    ∇_θ E[log p_θ(x)] ≈ (μ²/2) · ∇_θ D_F(p_t || p_θ)    ... (Eq. 10)

Fisher Divergence = score matching = comparing ∇_x log p:

    D_F(p_t || p_θ) = E_pt[|| ∇_x log p_t(x) - ∇_x log p_θ(x) ||²]
                    ≈ E_pt[Tr(∇²_x log p_θ(x)) + (1/2)||∇_x log p_θ(x)||²]
                                                              ... (Eq. 12)

Since ∇_x log p_θ(x) = -∇_x E_θ(x)  (the score function), this becomes:

    D_F ≈ E_pt[Tr(∇²_x E_θ(x)) - (1/2)||∇_x E_θ(x)||²]

The Hessian trace Tr(∇²_x E) is O(D²) to compute in high dimensions.

=============================================================================
SLICED SCORE MATCHING — Final Formula (Eq. 13–15):
=============================================================================
Instead of the full Hessian, project onto random directions v ~ N(0, I):

    D_SF(p_t || p_θ) = E_{x,v}[ v^T ∇²_x E_θ(x) v + (1/2)(v^T ∇_x E_θ(x))² ]

This gives our SSM loss (Eq. 15):

    L_SSM(θ) = (1/|B|) Σ_{x ∈ B} [
                   Σ_i Σ_j (∂²E_θ(x))/(∂x_i ∂x_j) · v_i · v_j
                   + (1/2) · (Σ_i ∂E_θ(x)/∂x_i · v_i)²
               ]

where v ~ N(0, I_D) is a random projection vector.

=============================================================================
EFFICIENT IMPLEMENTATION (using autograd):
=============================================================================
Let s = ∇_x E_θ(x)   (score = gradient of energy w.r.t. input x)
Let vs = v^T s        (scalar dot product per sample)

Then:
    Hessian-vector product: H_x v = ∇_x (vs)  (one backward pass!)
    v^T H v = v · (∇_x vs)                     (element-wise dot)

So:
    Term1 = v^T H v  =  (v * grad(vs.sum(), x))[...].sum(spatial dims)
    Term2 = (1/2) * (vs)²

    L_SSM = mean(Term1 + Term2)
"""

import torch
import torch.nn.functional as F


def energy_fn(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute per-sample energy from logits.

    E_θ(x) = -LogSumExp(f_θ(x))     ... (Eq. 3)

    Args:
        logits: (B, K) model output logits

    Returns:
        energy: (B,) per-sample energy scores
    """
    return -logits.logsumexp(dim=1)


def ssm_loss(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Compute Sliced Score Matching loss for a batch of test inputs.

    This loss pushes the model to assign higher likelihood (lower energy)
    to test samples without needing to generate fake samples.

    Args:
        model  : the neural network (frozen except normalization layers)
        x      : (B, C, H, W) test input batch

    Returns:
        scalar SSM loss
    """
    # We need gradients w.r.t. x to compute the score ∇_x E_θ(x)
    # x is detached from training graph — we only use it for input-space grad
    x_in = x.detach().requires_grad_(True)

    # Forward pass: get logits → energy per sample
    logits = model(x_in)                      # (B, K)
    energy = energy_fn(logits)                # (B,)

    # Score: s = ∇_x E_θ(x)  —  gradient of energy w.r.t. input
    # create_graph=True keeps the computation graph for the second derivative
    score = torch.autograd.grad(
        outputs=energy.sum(),
        inputs=x_in,
        create_graph=True
    )[0]                                       # (B, C, H, W)

    # Random projection direction v ~ N(0, I)
    v = torch.randn_like(x_in)

    # v^T s  (dot product in the spatial/channel dimensions)
    # vs shape: (B,)
    vs = (v * score).flatten(start_dim=1).sum(dim=1)

    # Hessian-vector product: H v = ∇_x (v^T s)
    # create_graph=True so gradient can flow back through θ
    Hv = torch.autograd.grad(
        outputs=vs.sum(),
        inputs=x_in,
        create_graph=True
    )[0]                                       # (B, C, H, W)

    # v^T H v  per sample
    vHv = (v * Hv).flatten(start_dim=1).sum(dim=1)   # (B,)

    # Final SSM loss per sample = v^T H v + (1/2)(v^T s)²
    loss_per_sample = vHv + 0.5 * vs.pow(2)
    return loss_per_sample.mean()
