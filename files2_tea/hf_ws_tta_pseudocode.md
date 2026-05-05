# HF-WS-TTA: Algorithm Pseudocode

---

## Notation

| Symbol | Meaning |
|---|---|
| `f_θ` | Frozen classifier (conv weights fixed throughout) |
| `θ_norm` | Trainable BN affine parameters only |
| `E_θ(x)` | Energy = −log Σ_k exp(logit_k) |
| `W` | Classifier head weight matrix, shape (K, d) |
| `DWT_L` | L-level discrete wavelet transform |
| `IDWT_L` | Inverse DWT |
| `c_LL` | Low-frequency (LL) wavelet coefficients — FROZEN |
| `c_H^(l)` | High-frequency (HF) coefficients at level l |
| `δ^(l)` | Perturbation in HF subspace at level l |
| `α` | SGLD step size |
| `β` | Base noise scale |
| `γ` | LCS (cosine alignment) loss weight |
| `r` | Per-level perturbation budget |
| `C₀` | Confidence threshold |
| `S*` | Cosine similarity threshold |
| `K` | Number of SGLD steps |
| `M` | Burn-in sample count (streaming mode only) |

---

## Top-Level Inference Loop

```
Input : stream of test batches {x_t}, pre-trained model f_θ
Output: predictions ŷ_t, adapted θ_norm

Initialise:
    num_seen ← 0
    Snapshot θ_norm_0  ← current θ_norm          // for episodic reset

For each test batch x of size B:

    If EPISODIC mode:
        θ_norm ← θ_norm_0                        // reset to source weights
        goto ADAPT                                // skip burn-in entirely

    num_seen ← num_seen + B

    If num_seen ≤ M:                              // STAGE 0 — Burn-In
        ŷ ← argmax f_θ(x)                        // inference only, no update
        continue

    ADAPT:
    any_update ← False
    Repeat steps_per_batch times:
        logits, did_update ← ForwardAndAdapt(x)
        If did_update: any_update ← True

    If not any_update:
        num_skipped ← num_skipped + B            // batch-level counter

    Return argmax logits
```

---

## STAGE 0 — Burn-In (streaming mode only)

```
Purpose: allow BN running statistics to stabilise on the test distribution
         before any parameter update is attempted.

For the first M test samples:
    Run f_θ(x) in eval() mode            // uses running mean/var, not batch stats
    Return predictions
    Do NOT update θ_norm
```

---

## STAGE 1 — Structural Decomposition
*(called once per batch inside HF-ASGLD)*

```
Input : x_test ∈ R^(B×3×32×32)

// Wavelet decomposition — lossless rearrangement
(c_LL, {c_H^(l)}_{l=1..L}) ← DWT_L(x_test)

Freeze c_LL permanently for this batch         // LF carries object identity

// Per-level clip radii proportional to each band's own energy
For l = 1..L:
    r_l ← max(r · std(c_H^(l)), 1e-6)

// Class prototype in logit space
ŷ   ← argmax f_θ(x_test)                      // predicted class, shape (B,)
W_ŷ ← W[ŷ]                                    // classifier row for each sample, (B, d)
f̄_ŷ ← W · W_ŷᵀ  (einsum kd,bd→bk)           // ideal logit vector, shape (B, K)

// Initialise perturbation at zero
δ^(l) ← 0   for all l                         // no prior drift
```

---

## STAGE 2 — HF-ASGLD (K steps)
*(operates entirely in the HF wavelet subspace)*

```
Input : c_LL, {c_H^(l)}, {δ^(l)}, f̄_ŷ, r_levels

For k = 1..K:

    // 2a. Reconstruct confabulation from frozen LF + perturbed HF
    x̃_k ← IDWT_L(c_LL,  {c_H^(l) + δ^(l)})

    // 2b. Forward pass through f_θ in eval() mode
    energy, logits, probs ← f_θ(x̃_k)
        energy = −log Σ_k exp(logits_k)        // shape (B,)
        probs  = softmax(logits)               // shape (B, K)

    // 2c. Cosine alignment to class prototype (LCS term)
    s_k ← cosine_similarity(logits, f̄_ŷ)     // shape (B,)

    // 2d. Joint loss
    L(δ_k) ← mean(energy) + γ · (1 − mean(s_k))

    // 2e. Pixel-space gradient, then project into HF subspace
    g_x ← ∂L/∂x̃_k                            // pixel-space gradient
    (_, {g_H^(l)}) ← DWT_L(g_x)              // extract HF gradient components

    // 2f. Per-sample confidence-adaptive noise scale  [FIX 1]
    c_k^(i) ← max_j probs^(i)_j              // per-sample confidence, shape (B,)
    Γ_k^(i) ← β · exp(clamp(c_k^(i) − C₀, −5, 5))   // shape (B,)
    //   high confidence → more noise (explore)
    //   low  confidence → less  noise (conserve)

    // 2g. Per-level delta update with per-sample noise broadcast
    For l = 1..L:
        ε^(l) ~ N(0, I)                       // same shape as δ^(l)
        Γ_k   ← reshape Γ_k to (B,1,1,1,1)   // broadcast over spatial dims
        δ^(l) ← clip(
                     δ^(l) − α · g_H^(l)      // gradient descent in HF
                     + Γ_k · √α · ε^(l),      // Langevin noise
                     −r_l, r_l                 // per-level budget constraint
                 )

// Final confabulation
x̃_K ← IDWT_L(c_LL, {c_H^(l) + δ^(l)})
Return x̃_K
```

---

## STAGE 3 — Validity Gate  (per-sample)  [FIX 2]

```
Input : x_test, x̃_K, f̄_ŷ

// Re-evaluate confabulation quality
(_, logits_fake, probs_fake) ← f_θ(x̃_K)   // eval() mode, no grad

// Per-sample metrics — shape (B,)
c^(i) ← max_j probs_fake^(i)_j             // confidence per sample
s^(i) ← cosine_similarity(logits_fake^(i), f̄_ŷ^(i))   // alignment per sample

// Per-sample boolean gate
valid^(i) ← (c^(i) ≥ C₀)  AND  (s^(i) ≥ S*)

valid_set ← {i : valid^(i) = True}

If |valid_set| = 0:
    Skip optimizer step                     // no valid confabulations in batch
    Return argmax f_θ(x_test),  did_update=False
```

---

## STAGE 4 — Contrastive Divergence Update

```
Input : x_test, x̃_K, valid_set

// CD loss restricted to valid samples only  [FIX 2]
E_real ← mean E_θ(x_test[valid_set])
E_fake ← mean E_θ(x̃_K[valid_set])         // x̃_K detached — no grad through SGLD

L_TTA ← E_real − E_fake
    // Minimising this raises energy of x̃_K (reject) and lowers energy of x_test (accept)
    // Both share the same LF structure → contrast is purely over HF distribution

θ_norm ← θ_norm − optimizer_step(∂L_TTA / ∂θ_norm)
    // Only BN affine parameters (γ, β per layer) are updated
    // All conv weights remain frozen

// Prediction is always on the original test image (never the confabulation)
Return argmax f_θ(x_test),  did_update=True
```

---

## Supporting Procedures

### ClassifierAnchor(f_θ, ŷ)
```
W   ← classifier head weight matrix, shape (K, d)   // detached, no grad
W_ŷ ← W[ŷ]                                          // row lookup, shape (B, d)
Return W · W_ŷᵀ   (einsum kd,bd→bk)                 // shape (B, K)
```

### EnergyModel(x)
```
logits ← f_θ(x)                        // classifier forward pass
energy ← −logsumexp(logits, dim=1)     // free energy (unnormalised log-partition)
probs  ← softmax(logits, dim=1)
Return energy, logits, probs
```

### CollectNormParams(f_θ)
```
// Returns only BN/GN/LN affine weight and bias parameters
// Conv weights are excluded — they are never updated during TTA
params ← []
For each module m in f_θ:
    If m is a normalisation layer with affine=True:
        Append m.weight, m.bias to params
Return params
```

---

## Hyperparameter Reference

| Hyperparameter | Default | Role |
|---|---|---|
| `M` (burn_in) | 64 | Samples before first update |
| `L` (dwt_levels) | 3 | Wavelet decomposition depth |
| `K` (sgld_steps) | 20 | SGLD chain length |
| `α` (sgld_lr) | 0.01 | SGLD step size |
| `r` (perturb_budget) | 0.5 | Per-level clip radius multiplier |
| `β` (base_noise) | 0.1 | Base Langevin noise scale |
| `γ` (lcs_weight) | 1.0 | LCS alignment loss weight |
| `C₀` (conf_threshold) | 0.7 | Confidence gate threshold |
| `S*` (cosine_threshold) | 0.9 | Cosine similarity gate threshold |
| `steps_per_batch` | 1 | Adaptation steps per incoming batch |

---

## Algorithm Flow Diagram

```
x_test ──► [STAGE 0] ──► burn-in? ──yes──► predict only
                │
               no
                │
                ▼
           [STAGE 1]  Structural Decomposition
                │
                │   freeze c_LL
                │   compute f̄_ŷ = W⊤W_ŷ
                │   init δ = 0
                │
                ▼
           [STAGE 2]  HF-ASGLD  (K steps)
                │
                │   reconstruct x̃ from frozen LF + perturbed HF
                │   compute joint loss: E(x̃) + γ(1 − cosine(logits, f̄_ŷ))
                │   project gradient → HF bands
                │   apply per-sample adaptive noise  ← FIX 1
                │   clip per-level budget
                │
                ▼
           [STAGE 3]  Per-Sample Validity Gate    ← FIX 2
                │
          ┌─────┴─────┐
       valid=0      valid>0
          │             │
          ▼             ▼
       skip        [STAGE 4]  CD Update
                        │
                        │   L_TTA = E(x_test[valid]) − E(x̃_K[valid])
                        │   update θ_norm only (BN affine params)
                        │
                        ▼
                   predict on x_test  (never on confabulation)
```
