#!/usr/bin/env bash
# TEA-native CIFAR-10-C paper-like sweep (15 corruptions × 5 severities, NUM_EX=10000).
# Usage: ./paper_results/run_cifar10c_suite.sh [DATA_DIR]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA_DIR="${1:-/Users/vasu/Downloads/files/data}"
OUT="$ROOT/paper_results/logs"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1

run_one() {
  local name="$1"
  local cfg="$2"
  local log="$OUT/${name}_$(date +%y%m%d-%H%M%S).log"
  echo "=== $name ===" | tee -a "$log"
  python3 main.py --cfg "$cfg" \
    DATA_DIR "$DATA_DIR" \
    CORRUPTION.NUM_EX 10000 \
    2>&1 | tee -a "$log"
  echo "Wrote $log"
}

# run_one source cfgs/cifar10/source.yaml
# run_one norm   cfgs/cifar10/norm.yaml
# run_one tent   cfgs/cifar10/tent.yaml
# run_one tea    cfgs/cifar10/energy.yaml
run_one hf_ws_tta cfgs/cifar10/hf_ws_tta.yaml

echo "All runs finished. Logs in $OUT"
