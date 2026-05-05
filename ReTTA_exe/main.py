"""
ReTTA — Main Entry Point
========================
Rethinking Entropy in Test-Time Adaptation: The Missing Piece from Energy Duality
(NeurIPS 2024 — Park et al.)

Usage examples:
--------------
# ReTTA on ImageNet-C with ResNet-50 (GN):
python main.py --dataset imagenet --arch resnet50_gn --method retta \
               --ckpt /path/to/resnet50_gn.pth --severities 5

# ReTTA on CIFAR-10-C with ResNet-50 (BN):
python main.py --dataset cifar10 --arch resnet50_bn --method retta \
               --ckpt /path/to/resnet50_bn.pth --severities 5 --num_classes 10

# ReTTA on ImageNet-C with ViT-Base:
python main.py --dataset imagenet --arch vitbase --method retta --pretrained \
               --lr 0.001 --severities 5

# Baseline: Tent entropy minimization:
python main.py --dataset imagenet --arch resnet50_gn --method tent --ckpt ...

# Baseline: No adaptation (source model):
python main.py --dataset imagenet --arch resnet50_gn --method source --ckpt ...

# PACS domain generalization:
python main.py --dataset pacs --arch resnet18_bn --method retta \
               --ckpt /path/to/resnet18_pacs.pth --num_classes 7
"""

import os
import logging
import torch
import torch.optim as optim

from core.config import get_config
from core.utils import set_seed, setup_logger, save_results
from core.model import build_model
from core.param import configure_model, collect_params
from core.methods.retta import ReTTA
from core.methods.tent import Tent
from core.methods.memo import MEMO
from core.methods.deyo import DeYO
from core.methods.aea import AEA
from core.eval import run_evaluation


def build_optimizer(params, cfg):
    if cfg.optimizer == 'sgd':
        return optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum)
    elif cfg.optimizer == 'adam':
        return optim.Adam(params, lr=cfg.lr)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def infer_norm_types(arch: str):
    """Automatically determine which norm layer types to adapt."""
    if 'gn' in arch:
        return ['gn']
    elif 'vitbase' in arch:
        return ['ln']
    else:
        return ['bn']


def main():
    cfg = get_config()

    # ── Setup ─────────────────────────────────────────────────────────────────
    log_name = f"{cfg.dataset}_{cfg.arch}_{cfg.method}"
    logger = setup_logger(cfg.output_dir, name=log_name)
    set_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    logger.info(f"Config: {vars(cfg)}")

    # ── Build model ───────────────────────────────────────────────────────────
    logger.info(f"Loading model: {cfg.arch}  (classes={cfg.num_classes})")
    model = build_model(
        arch=cfg.arch,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        ckpt_path=cfg.ckpt
    ).to(device)

    # ── Setup TTA ─────────────────────────────────────────────────────────────
    if cfg.METHOD == 'source':
        logger.info("Method: SOURCE (no adaptation)")
        # Source model — eval mode, no updates needed
        model.eval()
        # Wrap in a minimal object that has .reset() for the eval loop
        class SourceWrapper(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x, if_adapt=True): return self.m(x)
            def reset(self): pass
        adapted_model = SourceWrapper(model)

    else:
        # Determine which norm layers to adapt
        norm_types = cfg.norm_types or infer_norm_types(cfg.arch)
        logger.info(f"Adapting norm types: {norm_types}")

        # Configure: freeze all, unfreeze norm affines
        configure_model(model, norm_types=norm_types)
        params, param_names = collect_params(model, norm_types=norm_types)
        logger.info(f"Adapted parameters ({len(param_names)}): {param_names[:5]}...")

        optimizer = build_optimizer(params, cfg)

        if cfg.METHOD == 'retta':
            logger.info("Method: ReTTA (EM + SSM + TCC)")
            adapted_model = ReTTA(
                model=model,
                optimizer=optimizer,
                steps=cfg.steps,
                episodic=cfg.episodic,
                lambda2=cfg.lambda2
            )
        elif cfg.METHOD == 'tent':
            logger.info("Method: TENT (entropy minimization only)")
            adapted_model = Tent(
                model=model,
                optimizer=optimizer,
                steps=cfg.steps,
                episodic=cfg.episodic
            )
        elif cfg.METHOD == 'memo':
            img_size = {'cifar10': 32, 'cifar100': 32, 'tinyimagenet': 64}.get(cfg.dataset, 224)
            logger.info(f"Method: MEMO (marginal entropy, img_size={img_size})")
            adapted_model = MEMO(
                model=model,
                optimizer=optimizer,
                steps=cfg.steps,
                episodic=cfg.episodic,
                n_augmentations=32,
                img_size=img_size
            )
        elif cfg.METHOD == 'deyo':
            logger.info("Method: DeYO (entropy + PLPD sample selection)")
            adapted_model = DeYO(
                model=model,
                optimizer=optimizer,
                steps=cfg.steps,
                episodic=cfg.episodic,
                num_classes=cfg.num_classes
            )
        elif cfg.METHOD == 'aea':
            logger.info("Method: AEA (entropy + augmentation alignment)")
            adapted_model = AEA(
                model=model,
                optimizer=optimizer,
                steps=cfg.steps,
                episodic=cfg.episodic
            )
        else:
            raise ValueError(f"Unknown method: {cfg.method}")

    adapted_model = adapted_model.to(device)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    logger.info("Starting evaluation...")
    results = run_evaluation(adapted_model, cfg, device)

    # ── Save results ──────────────────────────────────────────────────────────
    save_results(results, cfg.output_dir, filename=f'{log_name}_results.json')
    logger.info("Done.")


if __name__ == '__main__':
    main()
