"""
Configuration — all hyperparameters in one place.

Use argparse for CLI overrides. Default values match the ReTTA paper settings.
"""

import argparse
from core.data import CORRUPTIONS, PACS_DOMAINS


def get_config():
    parser = argparse.ArgumentParser(description='ReTTA: Test-Time Adaptation')

    # ── Dataset ───────────────────────────────────────────────────────────────
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['cifar10', 'cifar100', 'tinyimagenet', 'imagenet', 'pacs'],
                        help='Which dataset to evaluate on')
    parser.add_argument('--data_root', type=str,
                        default='/u/student/2021/cs21resch15002/ReTTA/datasets',
                        help='Root folder containing all dataset subdirectories')
    parser.add_argument('--n_examples', type=int, default=None,
                        help='Limit test samples per corruption (None = all)')

    # ── Corruption settings ───────────────────────────────────────────────────
    parser.add_argument('--corruptions', nargs='+', default=CORRUPTIONS,
                        help='Corruption types to evaluate')
    parser.add_argument('--severities', nargs='+', type=int, default=[5],
                        help='Severity levels to evaluate (1–5)')

    # ── PACS ──────────────────────────────────────────────────────────────────
    parser.add_argument('--source_domain', type=str, default='photo',
                        choices=PACS_DOMAINS,
                        help='Source domain (trained on) for PACS')

    # ── Architecture ──────────────────────────────────────────────────────────
    parser.add_argument('--arch', type=str, default='resnet50_gn',
                        choices=['resnet50_bn', 'resnet50_gn', 'resnet18_bn', 'vitbase'],
                        help='Model architecture')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Path to model checkpoint (.pth)')
    parser.add_argument('--pretrained', action='store_true',
                        help='Use torchvision/timm pretrained weights')
    parser.add_argument('--num_classes', type=int, default=1000,
                        help='Number of output classes')

    # ── TTA method ────────────────────────────────────────────────────────────
    parser.add_argument('--method', type=str, default='retta',
                        choices=['retta', 'tent', 'memo', 'deyo', 'aea', 'source'],
                        help='TTA method to use')
    parser.add_argument('--norm_types', nargs='+', default=None,
                        help='Normalization types to adapt: bn gn ln (auto-detected if None)')
    parser.add_argument('--steps', type=int, default=1,
                        help='Gradient update steps per test batch')
    parser.add_argument('--episodic', action='store_true',
                        help='Reset model between batches')

    # ── ReTTA hyperparameters ─────────────────────────────────────────────────
    parser.add_argument('--lambda2', type=float, default=1.0,
                        help='Weight for TCC loss (λ2 in Eq. 17)')

    # ── Optimizer ─────────────────────────────────────────────────────────────
    parser.add_argument('--lr', type=float, default=0.00025,
                        help='Learning rate (0.00025 ResNet, 0.001 ViT)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum')
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['sgd', 'adam'],
                        help='Optimizer type')

    # ── Misc ──────────────────────────────────────────────────────────────────
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Test batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: cuda or cpu')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory for logs and results')

    cfg = parser.parse_args()

    # Derived fields
    cfg.DATASET = cfg.dataset.lower()
    cfg.DATA_ROOT = cfg.data_root
    cfg.METHOD = cfg.method.lower()
    cfg.CORRUPTION_TYPES = cfg.corruptions
    cfg.SEVERITY_LEVELS = cfg.severities
    cfg.BATCH_SIZE = cfg.batch_size
    cfg.N_EXAMPLES = cfg.n_examples

    return cfg
