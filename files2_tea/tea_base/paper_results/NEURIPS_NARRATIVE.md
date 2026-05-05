# NeurIPS positioning when headline mCE is within ~0–2% of TEA

## Honest full-benchmark table

- Report **mean accuracy** and **`mce_relative_vs_standard_*`** from `parse_logs.py` (RobustBench **Standard** reference, not original AlexNet—see `mce_cifar10c.py` docstring).
- Show **per-corruption** bars using `plot_sweep_results.py` and saved logs.
- If overall mCE is not +2–3% vs TEA, the paper can still be strong with:

## 1. Structured wins (families of corruptions)

- Group the 15 types into **Noise**, **Blur**, **Weather**, **Digital**; report mean gain vs TEA on subsets where wavelet structure should help (often **noise** / **high-frequency**).
- Pre-register this split in the appendix (or hold out corruptions for early stopping during sweeps—avoid p-hacking the same 15).

## 2. Self-regulation analysis (from your doc Section 3)

- **Gate fire rate** and **skip rate** from `get_stats()`: show that bad confabulations are rejected per-sample.
- **Γ trace** (optional future): log `gamma_k` in `hf_asgld` under a flag for a small subset of images; plot “explore vs exploit” along inner step `k`.
- Ablate **USE_GATE** and **DWT_LEVELS** using `ablation_manifest.json` to quantify each component.

## 3. Statistics

- Re-run 3+ seeds (data order / RNG) and report 95% CI on mCE and mean acc.
- Match **compute** to TEA (same EBM step budget where possible) in the main text.

## 4. Artifacts in this folder

- `mce_cifar10c.py` — relative mCE vs RobustBench Standard.
- `cifar10c_standard_ref_bundled.csv` — offline copy of the reference row.
- `sweep_hf_manifest_subset.json` — quick Modal sweep.
- `ablation_manifest.json` — component ablations.
- `sweep_full_manifest_large.json` — full hyperparameter search.

## Figure checklist (build from existing scripts)

1. `plot_sweep_results.py` on `modal_results/logs/` — mean acc by method, gain vs TEA, severity trends.
2. Per-type accuracy CSV exported from a notebook or small script slicing logs by corruption prefix.
3. Optional: schematic of HF-ASGLD (export from your doc).
