"""
Entropy Minimization (EM) Loss — Loss 1 of ReTTA

Formula (from paper Eq. 4 / standard EM):
    L_EM(θ) = -Σ_k p(y=k|x) · log p(y=k|x)
            = H(softmax(f_θ(x)))

where:
    - f_θ(x)      : model logits (raw scores per class)
    - p(y=k|x)    : softmax probability for class k
    - H(·)        : Shannon entropy

Goal: minimize uncertainty → model becomes more confident about test samples.

NOTE: This alone is insufficient (see ReTTA paper Section 3.1):
    - Does NOT guarantee energy reduction
    - Can get stuck when multiple classes are equally likely
    - Needs SSM + TCC to work properly
"""

import torch
import torch.nn.functional as F


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute entropy minimization loss from logits.

    Args:
        logits: (B, K) raw model outputs — one score per class per sample

    Returns:
        scalar loss — mean entropy across the batch
    """
    # softmax converts logits to probabilities: p_k = exp(z_k) / Σ exp(z_j)
    # log_softmax is numerically more stable than log(softmax(...))
    # entropy = -Σ_k p_k * log(p_k)
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
