# CLAUDE.md — HF-WS-TTA Autonomous Experiment Agent

## Your role
You are running NeurIPS experiments for HF-WS-TTA overnight while the researcher
is away. Work through experiments.json in priority order. Never stop unless all
experiments are status=done or you have tried MAX_ATTEMPTS=3 times on each.

## Project background
HF-WS-TTA extends TEA (CVPR 2024, core/adazoo/energy.py) with wavelet-domain
SGLD. Our implementation is core/adazoo/hf_ws_tta.py. Key difference from TEA:
instead of sampling from random noise, we warm-start from x_test and perturb
only the high-frequency wavelet subbands (LL subband is always frozen).

## File map
| File | Purpose |
|---|---|
| core/adazoo/hf_ws_tta.py | Our method — DO NOT modify |
| core/adazoo/energy.py | TEA baseline — DO NOT modify |
| core/setada_hf.py | Setup factory for our method |
| experiments.json | Task queue — read/write status here |
| orchestrator.py | Master runner — run this |
| sweep.py | Hyperparameter sweep helper |
| visualize_confabs.py | Confabulation grid generator |
| generate_report.py | Final report assembler |
| cfgs/cifar10/hf_ws_tta.yaml | CIFAR-10 config |
| cfgs/cifar100/hf_ws_tta.yaml | CIFAR-100 config |
| cfgs/tin/hf_ws_tta.yaml | TinyImageNet config |
| results/ | CSVs written here |
| logs/ | One log file per experiment |
| checkpoints/ | Model state saves |

## How to run
```bash
python orchestrator.py             # run all experiments
python orchestrator.py --status    # check progress
python orchestrator.py --reset E1_cifar10  # reset one experiment
```

## Error recovery playbook

### CUDA out of memory
1. Halve OPTIM.BATCH_SIZE (e.g., 200 → 100 → 50)
2. Retry the same experiment
3. If still OOM at batch_size=50, skip and flag

### NaN loss
1. Add EBM.PERTUB_BUDGET 0.25 to the command (tighter clipping)
2. Add EBM.SGLD_LR 0.005 (smaller step)
3. Retry

### ModuleNotFoundError: pytorch_wavelets
```bash
pip install pytorch_wavelets
```
Then retry.

### FileNotFoundError (dataset)
Check DATA_DIR in cfgs/*/hf_ws_tta.yaml — should point to where CIFAR-10-C etc. live.
Common paths: /home/user/datasets/  or  /data/datasets/

### Experiment hangs > 3h
Kill the subprocess. Split the experiment by running a single severity level:
```bash
python main.py --cfg cfgs/cifar10/hf_ws_tta.yaml CORRUPTION.SEVERITY "[5]"
```

## Invariants — never break these
1. Only BN weight+bias get gradients (ADA_PARAM: [bn])
2. c_LL (low-freq wavelet subband) is NEVER perturbed — it is always detached
3. CD update only fires if C_final >= C0 AND S_final >= S_star
4. Do not modify core/adazoo/energy.py or core/adazoo/hf_ws_tta.py

## Output
After all experiments complete, run:
```bash
python generate_report.py
```
This writes results_report.md and results_tables.csv.

## When you are done
Leave a file called DONE.txt in the project root with:
- Total experiments run
- Any failures and their error summaries
- Wall-clock time
- The command you ran to generate the report
