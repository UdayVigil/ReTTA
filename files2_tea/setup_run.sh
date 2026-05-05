#!/usr/bin/env bash
# setup_run.sh — run once before you leave for work
# Usage: bash setup_run.sh
set -e

echo "========================================"
echo "  HF-WS-TTA Experiment Setup"
echo "========================================"

# ── 1. Dependencies ────────────────────────────────────────────────────────────
echo "[1/6] Checking dependencies..."
pip install pytorch_wavelets -q
pip install Pillow pandas -q
python -c "from pytorch_wavelets import DWTForward; print('  pytorch_wavelets OK')"

# ── 2. Patch config.py ────────────────────────────────────────────────────────
echo "[2/6] Patching core/config.py with new EBM keys..."
python - <<'PYEOF'
import re
from pathlib import Path

config_path = Path("core/config.py")
text = config_path.read_text()

new_keys = """
# ------------------------------- HF-WS-TTA options ----------------------- #

_C.EBM.BURNIN        = 64
_C.EBM.DWT_LEVELS    = 3
_C.EBM.PERTUB_BUDGET = 0.5
_C.EBM.BASE_NOISE    = 0.1
_C.EBM.LCS_WEIGHT    = 1.0
_C.EBM.CONF_THRESH   = 0.7
_C.EBM.COS_THRESH    = 0.9
_C.EBM.WAVE          = 'haar'
_C.EBM.USE_WAVELET   = True
_C.EBM.USE_GATE      = True
_C.EBM.FIXED_NOISE   = False
"""

marker = "# ------------------------------- EATA options"
if "HF-WS-TTA options" in text:
    print("  config.py already patched — skipping")
else:
    patched = text.replace(marker, new_keys + "\n" + marker)
    config_path.write_text(patched)
    print("  config.py patched OK")
PYEOF

# ── 3. Patch main.py ──────────────────────────────────────────────────────────
echo "[3/6] Patching main.py to register hf_ws_tta..."
python - <<'PYEOF'
from pathlib import Path

main_path = Path("main.py")
text = main_path.read_text()

import_line = "from core.setada_hf import setup_hf_ws_tta"
branch_code = """    elif cfg.MODEL.ADAPTATION == "hf_ws_tta":
        logger.info("test-time adaptation: HF-WS-TTA")
        model = setup_hf_ws_tta(base_model, cfg, logger)
"""

if "hf_ws_tta" in text:
    print("  main.py already patched — skipping")
else:
    # add import after existing setada import
    text = text.replace(
        "from core.setada import *",
        "from core.setada import *\n" + import_line
    )
    # add elif branch before the final else
    text = text.replace(
        '    elif cfg.MODEL.ADAPTATION == "pl":',
        branch_code + '    elif cfg.MODEL.ADAPTATION == "pl":'
    )
    main_path.write_text(text)
    print("  main.py patched OK")
PYEOF

# ── 4. Smoke test ─────────────────────────────────────────────────────────────
echo "[4/6] Running smoke test (1 corruption, 1 severity, 1 batch)..."
python main.py \
  --cfg cfgs/cifar10/hf_ws_tta.yaml \
  CORRUPTION.TYPE "['gaussian_noise']" \
  CORRUPTION.SEVERITY "[5]" \
  CORRUPTION.NUM_EX 200 \
  EBM.BURNIN 0 \
  EBM.STEPS 3 2>&1 | tail -15

echo ""
echo "[4/6] Smoke test complete. If accuracy printed above, you are ready."

# ── 5. Create output dirs ─────────────────────────────────────────────────────
echo "[5/6] Creating output directories..."
mkdir -p results checkpoints logs save
echo "  results/  checkpoints/  logs/  save/  OK"

# ── 6. Launch overnight run ───────────────────────────────────────────────────
echo "[6/6] Launching orchestrator in background..."
nohup python orchestrator.py > logs/master.log 2>&1 &
ORCH_PID=$!
echo $ORCH_PID > orchestrator.pid

echo ""
echo "========================================"
echo "  LAUNCHED  PID=$ORCH_PID"
echo "  Tail logs:   tail -f logs/master.log"
echo "  Check status: python orchestrator.py --status"
echo "  Stop:         kill \$(cat orchestrator.pid)"
echo "========================================"
echo ""
echo "Safe to close this terminal. Have a good day!"
