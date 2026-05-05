"""
visualize_confabs.py — save a grid of (x_test, x̃_K) pairs
to visually verify that HF-ASGLD modifies only high-frequency content.

Usage:
    python visualize_confabs.py \
        --cfg cfgs/cifar10/hf_ws_tta.yaml \
        --n_samples 20 \
        --out results/confabulation_grid.png
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision
import numpy as np

# project imports
from core.config import cfg, load_cfg_fom_args
from core.model import build_model_wrn2810bn
from core.adazoo.hf_ws_tta import (
    EnergyModel, _make_dwt, _decompose, _reconstruct, hf_asgld
)

CORRUPTIONS_TO_VIZ = [
    "gaussian_noise",
    "defocus_blur",
    "snow",
    "contrast",
    "jpeg_compression",
]


def load_one_batch(dataset_root, corruption, severity, img_size, batch_size, device):
    """Load a small batch from a corruption dataset (numpy .npy format)."""
    import numpy as np
    data_path = Path(dataset_root) / "CIFAR-10-C" / f"{corruption}.npy"
    labels_path = Path(dataset_root) / "CIFAR-10-C" / "labels.npy"

    if not data_path.exists():
        print(f"  [skip] {data_path} not found")
        return None, None

    data   = np.load(data_path)
    labels = np.load(labels_path)

    sev_idx = (severity - 1) * 10000
    imgs = data[sev_idx: sev_idx + batch_size]      # (N, H, W, C)
    lbls = labels[sev_idx: sev_idx + batch_size]

    imgs_t = torch.from_numpy(imgs).float().permute(0, 3, 1, 2) / 255.0
    lbls_t = torch.from_numpy(lbls).long()
    return imgs_t.to(device), lbls_t.to(device)


def make_grid_image(rows):
    """
    rows: list of (label_str, [tensor_C×H×W, ...])
    Returns a combined grid as a PIL image.
    """
    from PIL import Image, ImageDraw, ImageFont

    cell_h, cell_w = rows[0][1][0].shape[1:]
    pad   = 4
    label_w = 120
    n_cols = len(rows[0][1])
    n_rows = len(rows)

    W = label_w + n_cols * (cell_w + pad) + pad
    H = n_rows * (cell_h + pad) + pad

    canvas = Image.new("RGB", (W, H), color=(240, 240, 240))
    draw   = ImageDraw.Draw(canvas)

    for ri, (label, imgs) in enumerate(rows):
        y = ri * (cell_h + pad) + pad
        draw.text((4, y + cell_h // 2 - 7), label[:16], fill=(60, 60, 60))
        for ci, img_t in enumerate(imgs):
            x = label_w + ci * (cell_w + pad) + pad
            arr = (img_t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            cell = Image.fromarray(arr)
            canvas.paste(cell, (x, y))

    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",       required=True)
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--severity",  type=int, default=5)
    parser.add_argument("--out",       default="results/confabulation_grid.png")
    parser.add_argument("--data_dir",  default=None)
    args = parser.parse_args()

    # minimal config load
    sys.argv = [sys.argv[0], "--cfg", args.cfg]
    load_cfg_fom_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_root = args.data_dir or cfg.DATA_DIR

    # load model
    from robustbench.utils import load_model
    from robustbench.model_zoo.enums import ThreatModel
    base_model = load_model("Standard", cfg.CKPT_DIR, "cifar10", ThreatModel.corruptions).to(device)
    energy_model = EnergyModel(base_model).to(device)
    energy_model.eval()

    # wavelet
    dwt, idwt = _make_dwt(cfg.EBM.DWT_LEVELS, "haar", device)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for corruption in CORRUPTIONS_TO_VIZ:
        imgs, lbls = load_one_batch(
            data_root, corruption, args.severity,
            cfg.CORRUPTION.IMG_SIZE, args.n_samples, device
        )
        if imgs is None:
            continue

        with torch.no_grad():
            _, logits, _ = energy_model(imgs)
            y_hat = logits.argmax(dim=1)

        x_tilde_K = hf_asgld(
            energy_model, imgs, y_hat,
            dwt, idwt,
            K     = cfg.EBM.STEPS,
            alpha = cfg.EBM.SGLD_LR,
            r     = cfg.EBM.PERTUB_BUDGET,
            beta  = cfg.EBM.BASE_NOISE,
            gamma = cfg.EBM.LCS_WEIGHT,
            C0    = cfg.EBM.CONF_THRESH,
        )

        # pick first 4 samples for the grid
        n_show = min(4, args.n_samples)
        orig_imgs  = [imgs[i] for i in range(n_show)]
        confab_imgs = [x_tilde_K[i] for i in range(n_show)]

        # interleave: orig, confab, orig, confab, ...
        interleaved = []
        for i in range(n_show):
            interleaved.append(orig_imgs[i])
            interleaved.append(confab_imgs[i])

        all_rows.append((corruption[:16], interleaved))

        # also compute pixel-level difference for analysis
        diff = (imgs[:n_show] - x_tilde_K[:n_show]).abs()
        print(f"  {corruption:20s}  mean_diff={diff.mean():.4f}  max_diff={diff.max():.4f}")

    if all_rows:
        grid = make_grid_image(all_rows)
        grid.save(args.out)
        print(f"\nSaved confabulation grid → {args.out}")
        print("Column pairs: [original | confabulation] × 4 samples per corruption")
    else:
        print("No data loaded — check DATA_DIR path.")


if __name__ == "__main__":
    main()
