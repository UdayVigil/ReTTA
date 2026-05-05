# ReTTA Project — What We Are Doing

## Project Goal

We are implementing and experimenting with **ReTTA** (Rethinking Entropy in Test-Time Adaptation), a machine learning method that helps AI models work better when they encounter new types of data they haven't seen before.

---

## The Problem (In Plain English)

Imagine you train a dog-breed classifier on clear, sunny photos of dogs. Now someone gives you blurry, foggy, or snowy photos. Your model breaks because it has never seen that kind of image before. This gap between training and real-world data is called a **distribution shift**.

**Test-Time Adaptation (TTA)** is a technique to fix this *on the fly* — without re-training the model. The model sees the new data and quietly adjusts itself before making predictions.

---

## What This Code Does

This codebase implements the full **ReTTA pipeline**:

1. Load a pre-trained model (ResNet-50 or ViT-Base)
2. Feed corrupted/shifted test data through it
3. At each test batch, run ReTTA's three-loss adaptation step
4. Evaluate and log accuracy across all corruption types

---

## Datasets We Are Using

| Dataset | Classes | Image Size | What It Tests |
|---------|---------|-----------|--------------|
| **CIFAR-10-C** | 10 | 32×32 px | Robustness: small images with 15 types of corruption |
| **CIFAR-100-C** | 100 | 32×32 px | Same as CIFAR-10 but harder — 100 fine-grained classes |
| **TinyImageNet-C** | 200 | 64×64 px | Medium-scale robustness benchmark |
| **ImageNet-C** | 1000 | 224×224 px | Large-scale benchmark — main result in the paper |
| **PACS** | 7 | 224×224 px | Domain shift: Photo → Art → Cartoon → Sketch |

All **-C** datasets have **15 corruption types** at **5 severity levels**:
- **Noise**: Gaussian, Shot, Impulse
- **Blur**: Defocus, Glass, Motion, Zoom
- **Weather**: Snow, Frost, Fog, Brightness
- **Digital**: Contrast, Elastic, Pixelate, JPEG compression

---

## Architectures Used

| Architecture | Norm Layer | Used For | Parameters |
|-------------|-----------|----------|-----------|
| **ResNet-50 (BN)** | BatchNorm | CIFAR-10/100-C, TinyImageNet-C | ~25M |
| **ResNet-50 (GN)** | GroupNorm | ImageNet-C (main paper result) | ~25M |
| **ViT-Base (LN)** | LayerNorm | ImageNet-C (transformer result) | ~86M |
| **ResNet-50 (BN)** | BatchNorm | PACS domain generalization | ~25M |

**Only the normalization layer parameters (~1% of weights) are updated during adaptation.** Everything else is frozen.

---

## ReTTA Method — The Three Losses

```
Total Loss = L_EM  +  λ1 · L_SSM  +  λ2 · L_TCC
```

### Loss 1: Entropy Minimization (L_EM)
```
L_EM = -Σ_k p_k · log(p_k)
```
Makes the model more confident. Standard baseline used in TENT, EATA, SAR.

### Loss 2: Sliced Score Matching (L_SSM) — The New Energy Part
```
E_θ(x) = -log Σ_k exp(f_θ(x)[k])          ← energy = negative log-sum-exp

L_SSM = mean over batch of:
    v^T · Hessian_x(E_θ(x)) · v  +  (1/2) · (v^T · ∇_x E_θ(x))²
```
Where `v ~ N(0, I)` is a random direction vector. This is **sampling-free** — no fake image generation needed (unlike TEA).

### Loss 3: Targeted Class Convergence (L_TCC)
```
ỹ = argmax_k p(y=k|x)      ← pseudo-label (model's own top-1 prediction)

L_TCC = CrossEntropy(logits, ỹ)
```
Forces commitment to the dominant class when the model is stuck between two equally probable answers.

### Self-Adjusting Weight λ1
```
α  = (g_SSM - g_EM)^T · g_SSM  /  ||g_EM - g_SSM||²
λ1 = clip( (1-α)/α,  min=0,  max=1 )
```
Automatically balances EM and SSM every batch — no manual domain-specific tuning.

---

## Code Structure

```
ReTTA_exe/
├── main.py                    ← Entry point — run this
├── requirements.txt
├── configs/                   ← Ready-to-use settings per experiment
│   ├── imagenet_resnet50_gn.yaml
│   ├── imagenet_vitbase.yaml
│   ├── cifar10_resnet50_bn.yaml
│   ├── cifar100_resnet50_bn.yaml
│   ├── tinyimagenet_resnet50_bn.yaml
│   └── pacs_resnet50_bn.yaml
│
├── core/
│   ├── config.py              ← All command-line arguments / hyperparameters
│   ├── data.py                ← Dataset loaders for all 5 datasets
│   ├── eval.py                ← Evaluation loop (corruption / PACS)
│   ├── param.py               ← Freeze model, collect norm-layer params
│   ├── utils.py               ← Logging, seeding, result saving
│   │
│   ├── model/
│   │   └── __init__.py        ← Build ResNet-50 BN/GN, ViT-Base, ResNet-18
│   │
│   ├── losses/
│   │   ├── entropy.py         ← L_EM  (Eq. 4)
│   │   ├── ssm.py             ← L_SSM (Eq. 15) — core energy loss
│   │   └── tcc.py             ← L_TCC (Eq. 16) — pseudo-label loss
│   │
│   └── methods/
│       ├── retta.py           ← ReTTA adapter (Eq. 17 + Eq. 18)
│       └── tent.py            ← TENT baseline (entropy minimization only)
│
└── datasets/
    └── download_datasets.py   ← Setup script for all datasets
```

---

## How to Run

### Step 1 — Install dependencies
```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
pip install -r requirements.txt
```

### Step 2 — Download datasets
```bash
python datasets/download_datasets.py --root ../datasets --dataset cifar10
python datasets/download_datasets.py --root ../datasets --dataset cifar100
# For ImageNet-C and PACS: follow the manual instructions printed by the script
```

### Step 3 — Run ReTTA
```bash
# CIFAR-10-C
python main.py --dataset cifar10 --arch resnet50_bn --method retta \
               --ckpt /path/to/checkpoint.pth --num_classes 10 \
               --data_root ../datasets

# ImageNet-C with ResNet-50 (GN)
python main.py --dataset imagenet --arch resnet50_gn --method retta \
               --ckpt /path/to/resnet50_gn.pth \
               --data_root ../datasets --severities 5

# ImageNet-C with ViT-Base (pretrained from timm)
python main.py --dataset imagenet --arch vitbase --method retta \
               --pretrained --lr 0.001 \
               --data_root ../datasets --severities 5

# Compare with TENT baseline
python main.py --dataset imagenet --arch resnet50_gn --method tent \
               --ckpt /path/to/resnet50_gn.pth --data_root ../datasets

# No adaptation (source model only)
python main.py --dataset imagenet --arch resnet50_gn --method source \
               --ckpt /path/to/resnet50_gn.pth --data_root ../datasets
```

---

## Expected Results (from the paper)

### ImageNet-C at Severity 5 — Average Accuracy (%)

| Method | ResNet-50 (BN) | ResNet-50 (GN) | ViT-Base |
|--------|----------------|----------------|----------|
| Source | 22.0 | 30.6 | 47.7 |
| TENT   | 40.4 | 46.4 | 58.1 |
| SAR    | 41.9 | 47.9 | 58.5 |
| TEA    | 41.6 | 48.3 | — |
| **ReTTA** | **43.1** | **50.2** | **61.7** |

---

## Datasets Folder Structure (after download)

```
datasets/
├── CIFAR-10-C/
│   ├── gaussian_noise.npy   ← shape (50000, 32, 32, 3)
│   ├── labels.npy           ← shape (50000,)
│   └── ... (15 files)
├── CIFAR-100-C/
│   └── ... (same structure)
├── Tiny-ImageNet-C/
│   ├── gaussian_noise/
│   │   ├── 1/ 2/ 3/ 4/ 5/  ← ImageFolder per severity
│   └── ...
├── ImageNet-C/
│   ├── gaussian_noise/
│   │   ├── 1/ 2/ 3/ 4/ 5/
│   └── ...
└── pacs/
    ├── photo/
    ├── art_painting/
    ├── cartoon/
    └── sketch/
```

---

## References

- **ReTTA**: Park et al., *"Rethinking Entropy in Test-Time Adaptation: The Missing Piece from Energy Duality"*, NeurIPS 2024
- **TEA**: Yuan et al., *"TEA: Test-time Energy Adaptation"*, CVPR 2024
- **TENT**: Wang et al., *"Tent: Fully Test-time Adaptation by Entropy Minimization"*, ICLR 2021
- **ImageNet-C**: Hendrycks & Dietterich, *"Benchmarking Neural Network Robustness to Common Corruptions"*, ICLR 2019
- **PACS**: Li et al., *"Deeper Broader Artier Domain Generalization"*, ICCV 2017
