# Local GPU Sweep Guide (HF vs TEA, non-Modal)

This guide runs local GPU sweeps end-to-end, keeping Modal workflows unchanged.

## Goal

- Tune `HF-WS-TTA` against `TEA` with the same protocol.
- Target: **HF mean accuracy >= TEA mean accuracy + 3.0 pp** on CIFAR-10-C.

## Files added

- `paper_results/local_hf_sweep_space.json`  
  Hyperparameter grid for HF (`EBM.STEPS`, `SGLD_LR`, `PERTUB_BUDGET`, gate thresholds, batch size).
- `paper_results/run_local_hf_tea_sweep.py`  
  Local scheduler across one or more GPUs (via `CUDA_VISIBLE_DEVICES`), runs baselines + HF grid, parses logs, writes summary.
- `run_local_hf_end2end.sh`  
  One-command pipeline (sweep + parsing + report artifacts).

## 1) Quick start (recommended)

From repo root:

```bash
chmod +x run_local_hf_end2end.sh
bash run_local_hf_end2end.sh /ABS/PATH/TO/DATA "0,1" full
```

Examples:

```bash
# Full protocol on one GPU
bash run_local_hf_end2end.sh /Users/vasu/Downloads/files/data "0" full

# Severity-5 only smoke/proxy on two GPUs
bash run_local_hf_end2end.sh /Users/vasu/Downloads/files/data "0,1" sev5
```

Outputs:

- `paper_results/local_runs/<run_tag>/logs/*.log`
- `paper_results/local_runs/<run_tag>/results.csv`
- `paper_results/local_runs/<run_tag>/results.json`
- `paper_results/local_runs/<run_tag>/hf_vs_tea_summary.txt`
- `paper_results/local_runs/<run_tag>/tea_style_table1.*`
- `paper_results/local_runs/<run_tag>/neurips_report.md` (if paper target CSV is present)

## 2) Run manually (advanced)

```bash
python3 paper_results/run_local_hf_tea_sweep.py \
  --data-dir /ABS/PATH/TO/DATA \
  --gpus 0,1 \
  --severities "[5,4,3,2,1]" \
  --space-json paper_results/local_hf_sweep_space.json \
  --run-tag local_full_custom
```

Useful flags:

- `--max-hf-runs 20` for a bounded subset.
- `--baseline-methods source,norm,tent,tea` to control baseline set.

## 3) Target-check output

The script writes:

- `hf_vs_tea_summary.txt` with:
  - best TEA mean accuracy
  - top HF runs
  - per-run `delta_vs_tea`
  - `target_met=YES/NO` for +3.0 pp goal

## 4) Fair-comparison checklist

- Use identical:
  - `DATA_DIR`
  - `CORRUPTION.NUM_EX`
  - `CORRUPTION.SEVERITY`
  - model checkpoint (`Standard` WRN in this repo path)
- Compare only runs with complete cells:
  - sev-5 only: 15 rows
  - full protocol: 75 rows

## 5) Scheduling suggestions

- For long runs on your own machine:

```bash
nohup bash run_local_hf_end2end.sh /ABS/PATH/TO/DATA "0,1" full > local_sweep.out 2>&1 &
```

- Monitor progress:

```bash
tail -f local_sweep.out
```
