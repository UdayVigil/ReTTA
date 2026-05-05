"""
Targeted Class Convergence (TCC) Loss — Loss 3 of ReTTA

=============================================================================
WHY THIS IS NEEDED (ReTTA paper, Section 4.2):
=============================================================================
Even with SSM reducing energy, the Softmax output can remain ambiguous when
multiple classes have similar logit values (the k=2,3,... "band" in Fig 1d).

In that zone, entropy minimization alone CANNOT push predictions to zero
entropy because the non-zero probabilities in Softmax cause different
convergence speeds for each class. The model gets stuck.

Solution: Treat the model's MOST CONFIDENT prediction as a pseudo-label
and supervise the model with cross-entropy toward it. This forces the model
to commit to the dominant class → breaking ambiguity → reaching the k=1 band.

=============================================================================
FORMULA (Eq. 16):
=============================================================================
    ỹ = argmax_k p(y=k|x)          (pseudo-label = most likely class)

    L_TCC(θ) = (1/|B|) Σ_{x ∈ B} [ -log( exp(f_θ(x)[ỹ]) / Σ_k exp(f_θ(x)[k]) ) ]
             = CrossEntropy( f_θ(x), ỹ )

This is standard cross-entropy where the "label" comes from the model itself
(self-training / pseudo-labeling style).

=============================================================================
KEY DIFFERENCES FROM PLAIN PSEUDO-LABELING:
=============================================================================
- We always use the top-1 prediction (no confidence threshold filtering)
- Combined with EM + SSM, not used alone (TCC alone can collapse)
- The three losses together provide balanced convergence
"""

import torch
import torch.nn.functional as F


def tcc_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute Targeted Class Convergence loss.

    Args:
        logits: (B, K) model output logits

    Returns:
        scalar TCC loss
    """
    # pseudo-label: the class with highest predicted probability
    # ỹ = argmax_k softmax(logits)_k  = argmax_k logits_k  (monotone)
    pseudo_labels = logits.argmax(dim=1)          # (B,)  — integer class indices

    # Cross-entropy: -log p(ỹ | x) = -log softmax(logits)[ỹ]
    return F.cross_entropy(logits, pseudo_labels)
