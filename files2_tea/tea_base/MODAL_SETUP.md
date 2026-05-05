# Modal GPU Run Guide (TEA / HF-WS-TTA)

This guide runs `main.py` on Modal GPU and stores logs/results in a Modal Volume.

## 1) Install and login

```bash
pip install -U modal
python3 -m modal setup
```

## 2) Create Modal volumes

```bash
python3 -m modal volume create tea-cifar10c-data
python3 -m modal volume create tea-cifar10c-results
```

## 3) Upload CIFAR-10-C once

Upload the **folder** that contains corruption `.npy` files and `labels.npy`:

```bash
python3 -m modal volume put tea-cifar10c-data \
  /Users/vasu/Downloads/files/data/CIFAR-10-C \
  /CIFAR-10-C
```

Check uploaded files:

```bash
python3 -m modal volume ls tea-cifar10c-data /CIFAR-10-C
```

## 4) Run smoke test (cheap)

```bash
cd /Users/vasu/Downloads/files/tea_base
python3 -m modal run modal_run_cifar10c_suite.py --mode smoke --methods hf_ws_tta
```

This runs:
- method: `hf_ws_tta`
- `CORRUPTION.NUM_EX=500`
- `CORRUPTION.SEVERITY=[5]`
- GPU: `A10G`

## 5) Phase 1 — clean + **severity 5 only** (parallel, compare all baselines)

Runs **5 jobs at once** (one GPU each): `source`, `norm`, `tent`, `tea` (energy), `hf_ws_tta`.  
Each pass does: **CIFAR-10-C** with `CORRUPTION.SEVERITY [5]` only (15 corruptions), then **clean CIFAR-10** (`evaluate_ori` with `if_adapt=False` for paper-style clean).  
Use this to compare methods before a full `SEVERITY [5,4,3,2,1]` run.

```bash
cd /Users/vasu/Downloads/files/tea_base
python3 -m modal run modal_run_cifar10c_suite.py::sev5_baseline_compare
```

Same thing with an explicit tag / manifest:

```bash
python3 -m modal run modal_run_cifar10c_suite.py::sweep \
  --manifest paper_results/modal_sev5_baseline_compare.json \
  --run-tag sev5_clean_compare
```

**Rough wall time (per job):** often **~1 h** for HF-WS-TTA on A10G for sev-5 + clean (15 corruption passes instead of 75); the wall clock of the step is set by the **slowest** of the five jobs (usually HF or TEA).

**After this:** run full severities, e.g. `::sweep` with a manifest using `"severities": [5, 4, 3, 2, 1]`, or `--mode full` for a **single** method (sequential inside one `run_suite` call).

## 5a) Run full (all severities, single or sequential `run_suite`)

```bash
cd /Users/vasu/Downloads/files/tea_base
python3 -m modal run modal_run_cifar10c_suite.py --mode full --methods hf_ws_tta --num-ex 10000
```

Multiple methods (one after another on **one** GPU; use `::sweep` for parallel per-method):

```bash
python3 -m modal run modal_run_cifar10c_suite.py \
  --mode full \
  --methods source,norm,tent,tea,hf_ws_tta \
  --num-ex 10000
```

## 5b) Shell-compatible entrypoint (same order/naming as run_cifar10c_suite.sh)

Current shell script defaults to only HF. Same behavior on Modal:

```bash
cd /Users/vasu/Downloads/files/tea_base
python3 -m modal run modal_run_cifar10c_suite.py::shell_compatible
```

Enable additional methods explicitly:

```bash
python3 -m modal run modal_run_cifar10c_suite.py::shell_compatible \
  --run-source \
  --run-norm \
  --run-tent \
  --run-tea \
  --run-hf-ws-tta \
  --num-ex 10000
```

## 5c) Multi-GPU full sweep (non-proxy, paper-comparable)

Use the ready manifest `paper_results/sweep_full_manifest.json` (all runs use `NUM_EX=10000`).

```bash
cd /Users/vasu/Downloads/files/tea_base
python3 -m modal run modal_run_cifar10c_suite.py::sweep \
  --manifest paper_results/sweep_full_manifest.json \
  --run-tag neurips_full_sweep
```

This fans out each manifest entry as an independent Modal GPU task in parallel.

### Smaller HF sweep (after burn-in / spec fixes)

```bash
python3 -m modal run modal_run_cifar10c_suite.py::sweep \
  --manifest paper_results/sweep_hf_manifest_subset.json \
  --run-tag hf_post_burnin_subset
```

Full grid: `paper_results/sweep_full_manifest_large.json`. Ablations only: `paper_results/ablation_manifest.json`.

### Relative mCE vs RobustBench Standard (post-hoc on logs)

```bash
python3 paper_results/mce_cifar10c.py paper_results/modal_results/logs/hf_ws_tta_*.log
python3 paper_results/parse_logs.py paper_results/modal_results/logs \
  --out-csv paper_results/modal_results/sweep_parsed.csv \
  --out-json paper_results/modal_results/sweep_parsed.json
```

`parse_logs` now adds `mce_relative_vs_standard_all` and `_sev5` when the URL or `cifar10c_standard_ref_bundled.csv` is available.

## 5d) Compare only against paper table values

1) Fill `paper_results/paper_targets_template.csv` with numbers from paper tables.  
2) Run comparison:

```bash
python3 paper_results/compare_against_paper.py \
  --results-csv /Users/vasu/Downloads/files/tea_base/paper_results/modal_results/sweep_neurips_full_sweep.csv \
  --paper-csv paper_results/paper_targets_template.csv \
  --dataset cifar10c \
  --out-csv paper_results/compare_vs_paper.csv \
  --out-md paper_results/compare_vs_paper.md
```

## 5e) Generate publication-style report bundle and visuals

```bash
python3 paper_results/generate_neurips_report.py \
  --results-csv /Users/vasu/Downloads/files/tea_base/paper_results/modal_results/sweep_neurips_full_sweep.csv \
  --logs-dir /Users/vasu/Downloads/files/tea_base/paper_results/modal_results/logs \
  --paper-csv paper_results/paper_targets_template.csv \
  --dataset cifar10c \
  --out-dir paper_results
```

This writes:
- `paper_results/neurips_report.md`
- `paper_results/compare_vs_paper.csv`
- `paper_results/compare_vs_paper.md`
- `paper_results/report_assets/mean_accuracy_by_method.png`
- `paper_results/report_assets/gain_vs_tea_by_corruption.png`
- `paper_results/report_assets/severity_trends_top_methods.png`

## 6) Download logs/results

```bash
mkdir -p /Users/vasu/Downloads/files/tea_base/paper_results/modal_results
python3 -m modal volume get tea-cifar10c-results / \
  /Users/vasu/Downloads/files/tea_base/paper_results/modal_results
```

The runner also attempts to create:
- `results_*.csv`
- `results_*.json`
from `paper_results/parse_logs.py`.
