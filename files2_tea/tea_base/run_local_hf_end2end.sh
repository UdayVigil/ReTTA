#!/usr/bin/env bash
set -euo pipefail

# End-to-end local GPU run:
# 1) baseline + HF sweep
# 2) parse logs
# 3) optional report/table generation from best HF log
#
# Usage:
#   bash run_local_hf_end2end.sh /absolute/path/to/data "0,1" full
#   bash run_local_hf_end2end.sh /absolute/path/to/data "0" sev5
#
# Args:
#   $1 DATA_DIR   (required) path containing CIFAR-10 and CIFAR-10-C assets
#   $2 GPUS       (optional, default "0")
#   $3 MODE       (optional: full|sev5, default full)

if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_local_hf_end2end.sh <DATA_DIR> [GPUS=0] [MODE=full|sev5]"
  exit 1
fi

DATA_DIR="$1"
GPUS="${2:-0}"
MODE="${3:-full}"

if [[ "$MODE" == "sev5" ]]; then
  SEVS='[5]'
  TAG_PREFIX="local_sev5"
  MAX_HF_RUNS=0
else
  SEVS='[5,4,3,2,1]'
  TAG_PREFIX="local_full"
  MAX_HF_RUNS=0
fi

RUN_TAG="${TAG_PREFIX}_$(date +%y%m%d-%H%M%S)"
OUT_ROOT="paper_results/local_runs/${RUN_TAG}"

echo "==> Run tag: ${RUN_TAG}"
echo "==> GPUs: ${GPUS}"
echo "==> Severities: ${SEVS}"
echo "==> Data dir: ${DATA_DIR}"

python3 paper_results/run_local_hf_tea_sweep.py \
  --data-dir "${DATA_DIR}" \
  --gpus "${GPUS}" \
  --severities "${SEVS}" \
  --run-tag "${RUN_TAG}" \
  --max-hf-runs "${MAX_HF_RUNS}" \
  --space-json paper_results/local_hf_sweep_space.json

echo "==> Sweep complete. Collecting best HF log for table/report..."

BEST_LOG=$(python3 - <<'PY'
import csv
from pathlib import Path
res = Path("paper_results/local_runs")
latest = sorted(res.glob("local_*/results.csv"))[-1]
rows = list(csv.DictReader(latest.open()))
hf = [r for r in rows if r["method"].startswith("hf_") or r["method"] == "hf_ws_tta"]
best = sorted(hf, key=lambda r: float(r["mean_accuracy_pct"]), reverse=True)[0]
print(best["log"])
PY
)

echo "==> Best HF log: ${BEST_LOG}"

python3 paper_results/generate_tea_style_report.py \
  --ours-log "${BEST_LOG}" \
  --out-md "${OUT_ROOT}/tea_style_table1.md" \
  --out-csv "${OUT_ROOT}/tea_style_table1.csv" \
  --out-tex "${OUT_ROOT}/tea_style_table1.tex"

if [[ -f "paper_results/paper_targets_template.csv" ]]; then
  python3 paper_results/generate_neurips_report.py \
    --results-csv "${OUT_ROOT}/results.csv" \
    --logs-dir "${OUT_ROOT}/logs" \
    --paper-csv paper_results/paper_targets_template.csv \
    --dataset cifar10c \
    --out-dir "${OUT_ROOT}"
else
  echo "==> Skipped generate_neurips_report.py (paper_targets_template.csv not found)."
fi

echo "==> Done. Outputs in ${OUT_ROOT}"
