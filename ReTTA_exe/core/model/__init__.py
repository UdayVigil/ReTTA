"""
Model builder — supports:
    - ResNet-50 with BatchNorm  (BN)   → for CIFAR-10-C / CIFAR-100-C / TinyImageNet-C
    - ResNet-50 with GroupNorm  (GN)   → for ImageNet-C
    - ViT-Base  with LayerNorm  (LN)   → for ImageNet-C  (via timm)
    - ResNet-50 with BatchNorm  (BN)   → for CIFAR-10-C / CIFAR-100-C / TinyImageNet-C / PACS

Only normalization-layer affine parameters are adapted at test time (~1% of params).
All other weights remain frozen from source training.
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


# ─── ResNet-50 with BatchNorm ────────────────────────────────────────────────

def build_resnet50_bn(num_classes: int = 1000, pretrained: bool = False) -> nn.Module:
    """Standard ResNet-50 with BatchNorm (torchvision)."""
    model = tv_models.resnet50(pretrained=pretrained)
    if num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ─── ResNet-50 with GroupNorm ────────────────────────────────────────────────

def _replace_bn_with_gn(module: nn.Module, num_groups: int = 32) -> nn.Module:
    """Recursively replace all BatchNorm2d layers with GroupNorm."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            gn = nn.GroupNorm(
                num_groups=min(num_groups, child.num_features),
                num_channels=child.num_features,
                affine=True
            )
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child, num_groups)
    return module


def build_resnet50_gn(num_classes: int = 1000, num_groups: int = 32,
                      pretrained: bool = False) -> nn.Module:
    """ResNet-50 with GroupNorm — used in ReTTA for ImageNet-C experiments."""
    model = tv_models.resnet50(pretrained=pretrained)
    if num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = _replace_bn_with_gn(model, num_groups=num_groups)
    return model


# ─── ResNet-18 with BatchNorm ────────────────────────────────────────────────

def build_resnet18_bn(num_classes: int = 7, pretrained: bool = False) -> nn.Module:
    """ResNet-18 — used for PACS domain generalization."""
    model = tv_models.resnet18(pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ─── ViT-Base with LayerNorm ─────────────────────────────────────────────────

def build_vitbase(num_classes: int = 1000, pretrained: bool = True) -> nn.Module:
    """
    ViT-Base/16 with LayerNorm from timm.

    Architecture: 12 transformer blocks, 12 attention heads, 768-dim embeddings.
    Patch size: 16×16. Input: 224×224.

    For TTA, only LayerNorm affine parameters are updated.
    """
    if not TIMM_AVAILABLE:
        raise ImportError(
            "timm is required for ViT-Base. Install it with: pip install timm"
        )
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=pretrained,
        num_classes=num_classes
    )
    return model


# ─── Dispatcher ──────────────────────────────────────────────────────────────

def build_model(arch: str, num_classes: int, pretrained: bool = False,
                ckpt_path: str = None) -> nn.Module:
    """
    Build a model by architecture name.

    Args:
        arch        : one of 'resnet50_bn', 'resnet50_gn', 'resnet18_bn', 'vitbase'
        num_classes : number of output classes
        pretrained  : load ImageNet weights from torchvision/timm
        ckpt_path   : path to a local checkpoint (.pth) to load

    Returns:
        nn.Module
    """
    arch = arch.lower()
    if arch == 'resnet50_bn':
        model = build_resnet50_bn(num_classes, pretrained)
    elif arch == 'resnet50_gn':
        model = build_resnet50_gn(num_classes, pretrained=pretrained)
    elif arch == 'resnet18_bn':
        model = build_resnet18_bn(num_classes, pretrained)
    elif arch == 'vitbase':
        model = build_vitbase(num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown architecture: {arch}. "
                         f"Choose from: resnet50_bn, resnet50_gn, resnet18_bn, vitbase")

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        # Handle both raw state_dict and checkpoint dicts
        state = ckpt.get('state_dict', ckpt.get('model', ckpt))
        model.load_state_dict(state, strict=True)

    return model
