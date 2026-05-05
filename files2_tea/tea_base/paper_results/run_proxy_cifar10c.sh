#!/usr/bin/env bash
# CPU-friendly proxy: 5 representative CIFAR-10-C corruptions at severity 5.
# Same TEA pipeline/protocol, reduced scope for practical local CPU turnaround.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA_DIR="${1:-/Users/vasu/Downloads/files/data}"
OUT="$ROOT/paper_results/logs"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1

OPTS=(
  DATA_DIR "$DATA_DIR"
  CORRUPTION.NUM_EX 100
  CORRUPTION.SEVERITY "[5]"
  CORRUPTION.TYPE "['gaussian_noise','shot_noise','defocus_blur','snow','contrast']"
)

run_one() {
  local name="$1"
  local cfg="$2"
  local log="$OUT/proxy_${name}_$(date +%y%m%d-%H%M%S).log"
  echo "=== $name ===" | tee "$log"
  python3 main.py --cfg "$cfg" "${OPTS[@]}" 2>&1 | tee -a "$log"
}

run_one source cfgs/cifar10/source.yaml
run_one norm cfgs/cifar10/norm.yaml
run_one tent cfgs/cifar10/tent.yaml
run_one tea cfgs/cifar10/energy.yaml
run_one hf_ws_tta cfgs/cifar10/hf_ws_tta.yaml

echo "Proxy suite done. Logs in $OUT"
