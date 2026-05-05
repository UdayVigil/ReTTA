"""
Dataset loaders for all ReTTA experiments.

Supported datasets:
    1. CIFAR-10-C      — 10 classes, 32×32, 15 corruptions × 5 severities
    2. CIFAR-100-C     — 100 classes, 32×32, 15 corruptions × 5 severities
    3. TinyImageNet-C  — 200 classes, 64×64, 15 corruptions × 5 severities
    4. ImageNet-C      — 1000 classes, 224×224, 15 corruptions × 5 severities
    5. PACS            — 7 classes, 4 domains (Photo/Art/Cartoon/Sketch)

Dataset folder structure expected (set DATA_ROOT in config):

    DATA_ROOT/
    ├── CIFAR-10-C/          # .npy files: <corruption>.npy + labels.npy
    ├── CIFAR-100-C/
    ├── Tiny-ImageNet-C/     # <corruption>/<severity>/  (ImageFolder format)
    │   └── gaussian_noise/
    │       └── 1/ 2/ 3/ 4/ 5/
    ├── ImageNet-C/          # <corruption>/<severity>/  (ImageFolder format)
    └── pacs/                # <domain>/  (ImageFolder format)
        ├── photo/
        ├── art_painting/
        ├── cartoon/
        └── sketch/

All 15 standard corruption types:
    gaussian_noise, shot_noise, impulse_noise,          ← Noise
    defocus_blur, glass_blur, motion_blur, zoom_blur,   ← Blur
    snow, frost, fog, brightness,                       ← Weather
    contrast, elastic_transform, pixelate, jpeg_compression  ← Digital
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, Dataset
import torchvision.transforms as T
from torchvision import datasets

# ── Standard corruption types ────────────────────────────────────────────────

CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog', 'brightness',
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression'
]

# ── Transforms ───────────────────────────────────────────────────────────────

def get_transforms(dataset: str):
    """Return (train_transform, test_transform) for a dataset."""
    d = dataset.lower()
    if 'cifar' in d:
        train_tf = T.Compose([
            T.Resize(32),
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        test_tf = T.Compose([
            T.Resize(32),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    elif 'tiny' in d or 'tin' in d:
        train_tf = T.Compose([
            T.Resize(64),
            T.RandomCrop(64, padding=8),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
        ])
        test_tf = T.Compose([
            T.Resize(64),
            T.ToTensor(),
            T.Normalize((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
        ])
    elif 'imagenet' in d:
        train_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        test_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    elif 'pacs' in d:
        train_tf = T.Compose([
            T.Resize(224),
            T.RandomCrop(224, padding=28),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        test_tf = T.Compose([
            T.Resize(224),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    else:
        raise ValueError(f"Unknown dataset for transforms: {dataset}")
    return train_tf, test_tf


# ── CIFAR-10-C / CIFAR-100-C ─────────────────────────────────────────────────

def load_cifar_c(data_root: str, dataset: str, corruption: str, severity: int,
                 n_examples: int = None, batch_size: int = 64) -> DataLoader:
    """
    Load CIFAR-10-C or CIFAR-100-C.

    The .npy files are structured as 10000 × (severity levels stacked):
        x.npy shape: (50000, 32, 32, 3)  — 5 severity levels × 10000
        labels.npy:  (50000,)

    Args:
        data_root  : path to dataset root folder (contains CIFAR-10-C/ etc.)
        dataset    : 'cifar10' or 'cifar100'
        corruption : name of corruption (e.g. 'gaussian_noise')
        severity   : 1–5
        n_examples : number of test samples to use (None = all 10000)
        batch_size : DataLoader batch size

    Returns:
        DataLoader over (image_tensor, label_tensor)
    """
    folder = 'CIFAR-10-C' if dataset == 'cifar10' else 'CIFAR-100-C'
    data_dir = os.path.join(data_root, folder)

    x = np.load(os.path.join(data_dir, f'{corruption}.npy'))
    y = np.load(os.path.join(data_dir, 'labels.npy'))

    # Each severity occupies 10000 samples; pick the requested severity block
    n = 10000
    start = (severity - 1) * n
    x = x[start: start + n]   # (10000, 32, 32, 3)  uint8
    y = y[start: start + n]

    if n_examples is not None:
        x, y = x[:n_examples], y[:n_examples]

    # Convert HWC uint8 [0,255] → CHW float [0,1], then normalize
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std  = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    x = (x - mean) / std

    y = torch.from_numpy(y).long()
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4,
                      pin_memory=True)


# ── TinyImageNet-C ────────────────────────────────────────────────────────────

def load_tinyimagenet_c(data_root: str, corruption: str, severity: int,
                        batch_size: int = 64) -> DataLoader:
    """
    Load TinyImageNet-C from ImageFolder structure:
        data_root/Tiny-ImageNet-C/<corruption>/<severity>/
    """
    data_dir = os.path.join(data_root, 'Tiny-ImageNet-C', corruption, str(severity))
    _, test_tf = get_transforms('tinyimagenet')
    ds = datasets.ImageFolder(data_dir, transform=test_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4,
                      pin_memory=True)


# ── ImageNet-C ────────────────────────────────────────────────────────────────

def load_imagenet_c(data_root: str, corruption: str, severity: int,
                    batch_size: int = 64) -> DataLoader:
    """
    Load ImageNet-C from ImageFolder structure:
        data_root/ImageNet-C/<corruption>/<severity>/
    """
    data_dir = os.path.join(data_root, 'ImageNet-C', corruption, str(severity))
    _, test_tf = get_transforms('imagenet')
    ds = datasets.ImageFolder(data_dir, transform=test_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4,
                      pin_memory=True)


# ── PACS ──────────────────────────────────────────────────────────────────────

PACS_DOMAINS = ['photo', 'art_painting', 'cartoon', 'sketch']

def load_pacs(data_root: str, domain: str, batch_size: int = 64,
              shuffle: bool = False) -> DataLoader:
    """
    Load a single PACS domain for evaluation.

    Args:
        data_root : path containing pacs/ folder
        domain    : one of 'photo', 'art_painting', 'cartoon', 'sketch'
        batch_size: DataLoader batch size
        shuffle   : whether to shuffle

    Returns:
        DataLoader
    """
    domain_dir = os.path.join(data_root, 'pacs', domain)
    _, test_tf = get_transforms('pacs')
    ds = datasets.ImageFolder(domain_dir, transform=test_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=4,
                      pin_memory=True)


# ── Clean (unorrupted) test loaders ──────────────────────────────────────────

def load_clean(data_root: str, dataset: str, batch_size: int = 64) -> DataLoader:
    """Load clean (uncorrupted) test set for CIFAR-10, CIFAR-100, or TinyImageNet."""
    _, test_tf = get_transforms(dataset)
    d = dataset.lower()
    if d == 'cifar10':
        ds = datasets.CIFAR10(root=data_root, train=False, download=False, transform=test_tf)
    elif d == 'cifar100':
        ds = datasets.CIFAR100(root=data_root, train=False, download=False, transform=test_tf)
    elif d in ('tinyimagenet', 'tin200'):
        val_dir = os.path.join(data_root, 'tiny-imagenet-200', 'val')
        ds = datasets.ImageFolder(val_dir, transform=test_tf)
    else:
        raise ValueError(f"No clean loader for dataset: {dataset}")
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


# ── Universal loader ──────────────────────────────────────────────────────────

def get_test_loader(dataset: str, data_root: str, corruption: str = None,
                    severity: int = 5, domain: str = None,
                    n_examples: int = None, batch_size: int = 64) -> DataLoader:
    """
    Unified test-time DataLoader entry point.

    Args:
        dataset    : 'cifar10', 'cifar100', 'tinyimagenet', 'imagenet', 'pacs'
        data_root  : root folder containing all dataset folders
        corruption : corruption name (for *-C datasets)
        severity   : severity level 1–5 (for *-C datasets)
        domain     : PACS domain name
        n_examples : limit number of test samples
        batch_size : batch size

    Returns:
        DataLoader
    """
    d = dataset.lower()
    if d == 'cifar10':
        return load_cifar_c(data_root, 'cifar10', corruption, severity,
                            n_examples, batch_size)
    elif d == 'cifar100':
        return load_cifar_c(data_root, 'cifar100', corruption, severity,
                            n_examples, batch_size)
    elif d in ('tinyimagenet', 'tin200'):
        return load_tinyimagenet_c(data_root, corruption, severity, batch_size)
    elif d == 'imagenet':
        return load_imagenet_c(data_root, corruption, severity, batch_size)
    elif d == 'pacs':
        return load_pacs(data_root, domain, batch_size)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
