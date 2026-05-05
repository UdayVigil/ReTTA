# NeurIPS Results Draft

## Protocol
- Dataset: full CIFAR-10-C (15 corruptions x 5 severities, 10k each).
- Comparison: best full-run results vs paper table values.

## Top Deltas vs Paper
| Method | Paper (%) | Ours (%) | Our #cells | Delta (pp) |
|---|---:|---:|---:|---:|
| tea | 87.880 | 83.683 | 15 | -4.197 |
| hf_ws_tta | 87.880 | 82.237 | 75 | -5.643 |
| source | 73.450 | 0.000 | 0 | -73.450 |
| norm | 85.630 | 0.000 | 0 | -85.630 |
| tent | 86.750 | 0.000 | 0 | -86.750 |

## Artifacts
- Comparison table: `paper_results/compare_vs_paper.csv`
- Comparison markdown: `paper_results/compare_vs_paper.md`
- Mean accuracy chart: `paper_results/report_assets/mean_accuracy_by_method.png`
- HF vs TEA corruption gains: `paper_results/report_assets/gain_vs_tea_by_corruption.png`
- Severity trends: `paper_results/report_assets/severity_trends_top_methods.png`

## Notes
- Fill paper target CSV carefully from the exact table you cite.
- Use only full-run outputs for main claims; keep proxy as appendix/debug.
- `Our #cells` should be **75** for a complete CIFAR-10-C mean; lower counts are partial runs (not comparable to paper).
