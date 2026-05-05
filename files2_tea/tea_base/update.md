# Experiment Update — HF-WS-TTA Ablation Context

## Why These Three Methods

We are building **HF-WS-TTA**, a test-time adaptation method that improves on TEA (CVPR 2024).
The three methods below form a progression that motivates our design choices:

1. **TEA** (`energy`) — the original baseline we are trying to beat. Uses a replay buffer
   for SGLD initialization. We need to show HF-WS-TTA outperforms it.

2. **Energy Warmstart** (`energy_warmstart`) — a simplified TEA variant that drops the replay
   buffer and instead warm-starts SGLD directly from the test input. No wavelet decomposition.
   This isolates the effect of the warm-start idea alone, without frequency-domain structure.
   It is the most direct ablation baseline: if HF-WS-TTA cannot beat this, the wavelet
   component is not contributing.

3. **no_budget_clamp** (`hf_ws_tta`, our current best) — HF-WS-TTA with gate and LCS both
   disabled, perturbation budget unclamped (1e6), and freq swap disabled. This is the best
   configuration found so far. All future ablations are relative to this config.

The goal of upcoming ablations is to add components back (gate, LCS, budget) one at a time
to understand what helps and by how much, and ultimately to find the full HF-WS-TTA config
that beats TEA and energy_warmstart on mean accuracy across all 75 corruption×severity combos.

---

## Method 1: TEA (Original Baseline)

**Method name:** `energy`
**Log:** `paper_results/local_runs/local_260501-200544/logs/tea_local_260501-200544.log`
**Mean accuracy (75/75):** 87.88%

### Config
| Parameter | Value |
|---|---|
| `MODEL.ADAPTATION` | `energy` |
| `ARCH` | `WRN2810_BN` |
| `EBM.SGLD_LR` | 0.1 |
| `EBM.SGLD_STD` | 0.01 |
| `EBM.STEPS` | 20 |
| `EBM.PERTUB_BUDGET` | 0.5 |
| `EBM.BUFFER_SIZE` | 10000 |
| `EBM.REINIT_FREQ` | 0.05 |
| `EBM.BURNIN` | 64 |
| `EBM.USE_GATE` | True |
| `EBM.LCS_WEIGHT` | 1.0 |
| `EBM.USE_WAVELET` | True |
| `OPTIM.LR` | 0.001 |
| `OPTIM.METHOD` | Adam |
| `OPTIM.BATCH_SIZE` | 200 |
| `OPTIM.STEPS` | 1 |

### Key characteristics
- SGLD is initialized from a **replay buffer** of 10K images (reinit 5% of the time from noise)
- Gate and LCS are both active
- This is the published TEA method — our reference ceiling to beat

---

## Method 2: Energy Warmstart (Ablation Baseline)

**Method name:** `energy_warmstart`
**Log:** `paper_results/local_runs/ablation_energy_warmstart_260503-062113.log`
**Mean accuracy (75/75):** 87.91%

### Config
| Parameter | Value |
|---|---|
| `MODEL.ADAPTATION` | `energy_warmstart` |
| `ARCH` | `WRN2810_BN` |
| `EBM.SGLD_LR` | 0.1 |
| `EBM.SGLD_STD` | 0.01 |
| `EBM.STEPS` | 20 |
| `EBM.PERTUB_BUDGET` | 0.5 |
| `EBM.BUFFER_SIZE` | 0 (no replay buffer) |
| `EBM.REINIT_FREQ` | 0.05 |
| `EBM.BURNIN` | 64 |
| `EBM.USE_GATE` | True |
| `EBM.LCS_WEIGHT` | 1.0 |
| `EBM.USE_WAVELET` | True |
| `OPTIM.LR` | 0.001 |
| `OPTIM.METHOD` | Adam |
| `OPTIM.BATCH_SIZE` | 200 |
| `OPTIM.STEPS` | 1 |

### Key characteristics
- SGLD is initialized directly from the **test input** (no replay buffer)
- Gate and LCS are both active
- No wavelet frequency separation — perturbs the full image
- Marginally beats TEA (87.91% vs 87.88%), confirming warm-start from test input is valid
- This is the strongest non-wavelet baseline; HF-WS-TTA must beat this to justify wavelet design

---

## Method 3: no_budget_clamp (Current Best — HF-WS-TTA)

**Method name:** `hf_ws_tta`
**Log:** `paper_results/local_runs/ablation_no_budget_clamp_260503-053013.log`
**Mean accuracy (75/75):** 87.00%

### Config
| Parameter | Value |
|---|---|
| `MODEL.ADAPTATION` | `hf_ws_tta` |
| `ARCH` | `WRN2810_BN` |
| `EBM.SGLD_LR` | 0.5 |
| `EBM.SGLD_STD` | 0.01 |
| `EBM.STEPS` | 20 |
| `EBM.PERTUB_BUDGET` | 1000000.0 (effectively unclamped) |
| `EBM.BUFFER_SIZE` | 0 (warm-start from test input) |
| `EBM.BURNIN` | 64 |
| `EBM.USE_GATE` | False |
| `EBM.LCS_WEIGHT` | 0.0 (LCS disabled) |
| `EBM.USE_WAVELET` | True |
| `EBM.DWT_LEVELS` | 3 |
| `EBM.WAVE` | haar |
| `EBM.BASE_NOISE` | 0.1 |
| `EBM.CONF_THRESH` | 0.7 |
| `EBM.COS_THRESH` | 0.9 |
| `EBM.FIXED_NOISE` | False |
| `EBM.USE_FREQ_SWITCH` | False (always perturb HF subbands) |
| `OPTIM.LR` | 0.001 |
| `OPTIM.METHOD` | Adam |
| `OPTIM.BATCH_SIZE` | 200 |
| `OPTIM.STEPS` | 1 |

### Key characteristics
- SGLD warm-starts from test input, always perturbs **HF wavelet subbands** (freq swap disabled)
- Gate is OFF — all samples contribute to the BN update
- LCS regularization is OFF — SGLD loss is pure energy minimization
- Perturbation budget is unclamped — deltas are free to grow
- Note: this run pre-dates `USE_FREQ_SWITCH` flag — `corr_type` was not wired up yet so swap
  was effectively off (all corruptions used HF perturbation)

---

## Summary Table (CIFAR-10-C, WRN-28-10-BN)

| Method | Adaptation | Gate | LCS | Wavelet | Freq Swap | Buffer | Mean Acc |
|---|---|---|---|---|---|---|---|
| TEA | `energy` | ON | 1.0 | ON | N/A | 10K | 87.88% |
| Energy Warmstart | `energy_warmstart` | ON | 1.0 | OFF | N/A | None | **87.91%** |
| no_budget_clamp | `hf_ws_tta` | OFF | 0.0 | ON | OFF | None | 87.00% |
| fs_steps30_noswap | `hf_ws_tta` | OFF | 0.0 | ON | OFF | None | ~87.2% (in progress) |
| fs_steps40_noswap | `hf_ws_tta` | OFF | 0.0 | ON | OFF | None | ~87.3% (in progress) |

---

## Key Ablation Findings (CIFAR-10-C)

### 1. Freq swap is harmful
`USE_FREQ_SWITCH=True` (perturb LL for HF corruptions) → **0/20 wins** on HF corruptions, -2.25% vs NBC.
`USE_FREQ_SWITCH=False` (always perturb HF) → **19/20 wins** on HF corruptions, +0.33% vs NBC.
**Decision: always keep `USE_FREQ_SWITCH=False`.**

### 2. SGLD_LR sweet spot is 0.5
| SGLD_LR | Mean acc | vs NBC |
|---|---|---|
| 0.1 | 85.96% | -1.33% |
| 0.5 | 87.00% | baseline |
| 0.7 | worse (early signal) | negative |
| 1.0 | worse (early signal) | negative |

### 3. More SGLD steps help
| SGLD_STEPS | Mean acc (partial) | vs NBC |
|---|---|---|
| 20 | 87.00% | baseline |
| 30 | ~87.2% | +0.18% |
| 40 | ~87.3% (early) | +0.61% (14 results) |

Warm-start benefits more from extra steps than TEA (replay buffer) because we start SGLD
from scratch each batch — first few steps just escape `x_test`, more steps = better negatives.

### 4. DWT_LEVELS has minimal effect
DWT_LEVELS=1 vs 3 showed no meaningful difference. Keep DWT_LEVELS=3 as default.

---

## TEA Paper Hyperparameters (Table 6)

From the TEA paper, the reference hyperparameters per dataset are:

| Dataset | Optim Step | LR | Batch Size | Optimizer | SGLD Steps | SGLD LR | SGLD Std |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C | 1 | 0.001 | 200 | Adam | 20 | 0.1 | 0.01 |
| CIFAR-100-C | 1 | 0.001 | 200 | Adam | 20 | 0.1 | 0.01 |
| Tiny-ImageNet-C | 1 | 0.0001 | 1000 | Adam | 20 | 0.1 | 0.01 |

Our configs use TEA's optimizer settings (LR, BS, Step) but override SGLD settings with our
best found values (SGLD_Steps=30, SGLD_LR=0.5).

---

## Multi-Dataset Setup

### Backbones and Configs

| Dataset | Backbone | Config | Checkpoint |
|---|---|---|---|
| CIFAR-10-C | WRN-28-10-BN | `cfgs/cifar10/hf_ws_tta.yaml` | robustbench `Standard` |
| CIFAR-10-C | ResNet50-BN | `cfgs/cifar10_res50/hf_ws_tta.yaml` | `ckpt/cifar10_res50/ResNet50_BN.pth` |
| CIFAR-100-C | ResNet50-BN | `cfgs/cifar100/hf_ws_tta_res50.yaml` | `ckpt/cifar100/ResNet50_BN.pth` |
| Tiny-ImageNet-C | ResNet50-BN | `cfgs/tin/hf_ws_tta_res50.yaml` | `ckpt/tin200/ResNet50_BN.pth` |

### Log file naming convention
```
# CIFAR-10 WRN-28-10
<experiment_name>_260503-HHMMSS.log

# CIFAR-10 ResNet50
resnet50_cifar10_<experiment>_260503-HHMMSS.log

# CIFAR-100 ResNet50
resnet50_cifar100_<experiment>_260503-HHMMSS.log

# TinyImageNet ResNet50
resnet50_tin200_<experiment>_260503-HHMMSS.log
```

### Key config differences between datasets
- **TinyImageNet**: `OPTIM.LR=0.0001`, `OPTIM.BATCH_SIZE=1000`, `IMG_SIZE=64` (7×7 stem conv)
- **CIFAR-10/100**: `OPTIM.LR=0.001`, `OPTIM.BATCH_SIZE=200`, `IMG_SIZE=32` (3×3 stem conv)
- ResNet50 checkpoints use torchvision naming (`downsample`/`fc`) remapped to our ResNet
  naming (`shortcut`/`linear`) at load time in `main.py`

---

## Currently Running Experiments

| Log | Config | SGLD Steps | Freq Swap | Status |
|---|---|---|---|---|
| `fs_steps30_noswap_260503-190130.log` | CIFAR-10 WRN | 30 | OFF | running |
| `fs_steps40_noswap_260503-203159.log` | CIFAR-10 WRN | 40 | OFF | running |

---

## What Is Left to Ablate

All from `no_budget_clamp` base (lr=0.5, no gate, no LCS, no swap, no budget):

1. **SGLD steps** — steps=30 and steps=40 currently running; see if 40 > 30 > 20
2. **Gate only** — `USE_GATE=True`, LCS=0.0
3. **LCS only** — `LCS_WEIGHT=0.5/1.0`, gate=False
4. **Gate + LCS** — both on together
5. **Multi-dataset** — run winning CIFAR-10 config on CIFAR-100 and TinyImageNet with ResNet50-BN

Target: exceed **87.91%** (energy_warmstart) on CIFAR-10 WRN-28-10 mean accuracy.
