"""
Model parameter management for test-time adaptation.

Rule: Only adapt normalization layer affine parameters (γ, β).
    - BatchNorm  → BN  params  (ResNet-50 BN, ResNet-18)
    - GroupNorm  → GN  params  (ResNet-50 GN)
    - LayerNorm  → LN  params  (ViT-Base)

These account for ~1% of total parameters but directly control the
feature distribution, making them ideal for lightweight TTA.
"""

import torch.nn as nn
from typing import List, Tuple


def configure_model(model: nn.Module, norm_types: List[str] = None) -> nn.Module:
    """
    Prepare model for TTA:
        - Set to train mode (so BN/GN/LN use batch statistics)
        - Freeze ALL parameters
        - Unfreeze only normalization affine params

    Args:
        model      : pre-trained model
        norm_types : list of norm types to adapt — ['bn', 'gn', 'ln']
                     defaults to all of BN + GN + LN

    Returns:
        configured model (in-place)
    """
    if norm_types is None:
        norm_types = ['bn', 'gn', 'ln']

    model.train()
    model.requires_grad_(False)

    NORM_MAP = {
        'bn': nn.BatchNorm2d,
        'gn': nn.GroupNorm,
        'ln': nn.LayerNorm,
    }

    for key in norm_types:
        cls = NORM_MAP.get(key)
        if cls is None:
            continue
        for m in model.modules():
            if isinstance(m, cls):
                m.requires_grad_(True)
                # Force use of batch statistics (not running stats)
                if hasattr(m, 'track_running_stats'):
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None

    return model


def collect_params(model: nn.Module,
                   norm_types: List[str] = None) -> Tuple[list, list]:
    """
    Collect the affine (weight/bias) parameters from normalization layers.

    Args:
        model      : configured model (after configure_model)
        norm_types : which norm layers to adapt

    Returns:
        (params, names) — lists of parameter tensors and their names
    """
    if norm_types is None:
        norm_types = ['bn', 'gn', 'ln']

    NORM_MAP = {
        'bn': nn.BatchNorm2d,
        'gn': nn.GroupNorm,
        'ln': nn.LayerNorm,
    }

    params, names = [], []
    target_classes = tuple(NORM_MAP[k] for k in norm_types if k in NORM_MAP)

    for nm, m in model.named_modules():
        if isinstance(m, target_classes):
            for np_name, p in m.named_parameters():
                if np_name in ('weight', 'bias') and p.requires_grad:
                    params.append(p)
                    names.append(f'{nm}.{np_name}')

    return params, names
