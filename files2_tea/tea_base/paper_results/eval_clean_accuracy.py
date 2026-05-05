#!/usr/bin/env python3
"""
Paper-aligned clean accuracy on CIFAR-10 (no corruption loop).

Does not modify core/adazoo/hf_ws_tta.py. For HF-WS-TTA we apply the
recommended stream reset in-process: after ``reset()``, set ``num_seen = 0``
so the clean pass can use burn-in / ``if_adapt=False`` semantics like a
fresh stream.

Run from repo root ``tea_base``:
  python paper_results/eval_clean_accuracy.py --cfg cfgs/cifar10/hf_ws_tta.yaml \\
    DATA_DIR /path/to/data CORRUPTION.NUM_EX 10000
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import torch

# Run as: cd tea_base && python paper_results/eval_clean_accuracy.py ...
_TEA_BASE = Path(__file__).resolve().parents[1]
if str(_TEA_BASE) not in sys.path:
    sys.path.insert(0, str(_TEA_BASE))

from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model

from core.config import cfg, merge_from_file, reset_cfg
from core.data import load_data
from core.setada import setup_energy
from core.setada_hf import setup_hf_ws_tta
from core.utils import set_seed

logger = logging.getLogger(__name__)


def load_cfg_local(cfg_path: Path, opts: list[str]) -> None:
    reset_cfg()
    merge_from_file(str(cfg_path))
    if opts:
        cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.LOG_TIME = datetime.now().strftime("%y%m%d-%H%M%S")
    cfg.LOG_DEST = "stdout"
    cfg.freeze()


def build_base_model(device: torch.device):
    if cfg.CORRUPTION.DATASET == "cifar10" and cfg.MODEL.ARCH == "WRN2810_BN":
        name = "Standard"
        return load_model(name, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).to(device)
    raise NotImplementedError(
        f"eval_clean_accuracy only supports WRN2810_BN + cifar10 for now; got "
        f"{cfg.MODEL.ARCH} / {cfg.CORRUPTION.DATASET}"
    )


@torch.no_grad()
def accuracy_percent_classifier(
    forward_fn,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    """Mean top-1 accuracy (%) over all samples; forward_fn(batch_x) -> logits."""
    n = x.shape[0]
    correct = 0
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size].to(device)
        yb = y[start : start + batch_size].to(device)
        logits = forward_fn(xb)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        correct += (logits.argmax(1) == yb).sum().item()
    return 100.0 * correct / n


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Clean CIFAR-10 accuracy (paper-style, no OOD loop)")
    ap.add_argument("--cfg", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None, help="Write metrics JSON here")
    args, unknown = ap.parse_known_args()
    opts = [o for o in unknown if o]
    load_cfg_local(args.cfg, opts)
    set_seed(cfg)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_ex = cfg.CORRUPTION.NUM_EX
    x_test, y_test = load_data("cifar10", n_examples=n_ex, data_dir=cfg.DATA_DIR)
    x_test = x_test.to(device)
    y_test = y_test.to(device)
    bs = cfg.OPTIM.BATCH_SIZE

    base = build_base_model(device)
    base.eval()

    pretrained_pct = accuracy_percent_classifier(
        lambda xb: base(xb),
        x_test,
        y_test,
        device,
        bs,
    )
    logger.info("Pretrained WRN (no TTA wrapper): clean acc = %.2f%%", pretrained_pct)

    out = {
        "cfg": str(args.cfg),
        "n_examples": int(n_ex),
        "device": str(device),
        "pretrained_clean_acc_pct": round(pretrained_pct, 3),
        "adaptation": cfg.MODEL.ADAPTATION,
    }

    ada = cfg.MODEL.ADAPTATION
    if ada == "hf_ws_tta":
        tta = setup_hf_ws_tta(base, cfg, logger)
        tta.eval()

        def hf_no_adapt(xb):
            return tta(xb, if_adapt=False)

        tta.reset()
        pct_reset_only = accuracy_percent_classifier(hf_no_adapt, x_test, y_test, device, bs)
        logger.info("HF-WS-TTA after reset() only (num_seen may be stale): clean acc = %.2f%%", pct_reset_only)

        tta.reset()
        if hasattr(tta, "num_seen"):
            tta.num_seen = 0
        pct_fixed = accuracy_percent_classifier(hf_no_adapt, x_test, y_test, device, bs)
        logger.info(
            "HF-WS-TTA after reset() + num_seen=0, if_adapt=False: clean acc = %.2f%%  "
            "(use this for paper-style clean vs ~93-94%%)",
            pct_fixed,
        )
        out["hf_after_reset_only_clean_acc_pct"] = round(pct_reset_only, 3)
        out["hf_reset_and_num_seen_zero_if_adapt_false_clean_acc_pct"] = round(pct_fixed, 3)

    elif ada == "energy":
        tta = setup_energy(base, cfg, logger)
        tta.eval()

        def tea_no_adapt(xb):
            return tta(xb, if_adapt=False)

        tta.reset()
        pct_tea = accuracy_percent_classifier(tea_no_adapt, x_test, y_test, device, bs)
        logger.info("TEA (Energy) after reset(), if_adapt=False: clean acc = %.2f%%", pct_tea)
        out["tea_reset_if_adapt_false_clean_acc_pct"] = round(pct_tea, 3)
    else:
        logger.info("Skipping TTA wrapper metrics (adaptation=%s); compare pretrained line only.", ada)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        logger.info("Wrote %s", args.out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
