"""
Evaluation loop for ReTTA.

Supports two evaluation modes:
    - Corruption benchmark: iterate over all 15 corruptions × 5 severities
    - Domain generalization: iterate over PACS domains
"""

import logging
import numpy as np
import torch

from core.data import CORRUPTIONS, PACS_DOMAINS, get_test_loader, load_clean

logger = logging.getLogger(__name__)


@torch.no_grad()
def accuracy_on_loader(model, loader, device, method: str = 'retta') -> float:
    """
    Compute top-1 accuracy over a DataLoader.

    For TTA methods (retta, tent), the model adapts on each batch.
    For source (no adaptation), the model is frozen.
    """
    correct = 0
    total = 0
    is_source = (method == 'source')

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        if is_source:
            model.eval()
            with torch.no_grad():
                logits = model(x)
        else:
            # TTA: model adapts + returns logits
            # torch.no_grad is the outer context, but ReTTA/Tent enable grad internally
            logits = model(x, if_adapt=True)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    return 100.0 * correct / total


def compute_mce(results: dict, severities: list) -> dict:
    """
    Compute mean Corruption Error (mCE) relative to the Source model baseline.
    mCE = mean over corruptions of (error_method / error_source * 100)
    where error = 1 - accuracy/100.

    Since source baseline is not always available at call time,
    we store raw per-corruption mean accuracy and compute mCE in main.
    Here we just return per-severity mean accuracy for each corruption.
    """
    mce = {}
    for corruption, sev_dict in results.items():
        if corruption.startswith('__'):
            continue
        accs = [sev_dict[s] for s in severities if s in sev_dict]
        mce[corruption] = np.mean(accs) if accs else 0.0
    return mce


def evaluate_corruption(model, cfg, device) -> dict:
    """
    Evaluate on a full corruption benchmark (e.g. CIFAR-10-C, ImageNet-C).

    Returns:
        results dict with keys:
            '__clean__'        : clean accuracy
            '__mean_sev5__'    : mean accuracy at severity 5
            '__mean_sev1_5__'  : mean accuracy over severities 1-5
            '__mce_sev5__'     : mean corruption error at severity 5
            '__mce_sev1_5__'   : mean corruption error over severities 1-5
            per corruption: {severity: accuracy}
    """
    results = {}

    # ── Clean accuracy ────────────────────────────────────────────────────────
    if cfg.DATASET in ('cifar10', 'cifar100', 'tinyimagenet'):
        try:
            model.reset()
        except AttributeError:
            pass
        clean_loader = load_clean(cfg.DATA_ROOT, cfg.DATASET, cfg.BATCH_SIZE)
        clean_acc = accuracy_on_loader(model, clean_loader, device, method='source')
        results['__clean__'] = clean_acc
        logger.info(f"[clean]  acc = {clean_acc:.2f}%")

    # ── Corruption accuracy ───────────────────────────────────────────────────
    accs_sev5    = []
    accs_sev1_5  = []

    for corruption in cfg.CORRUPTION_TYPES:
        results[corruption] = {}
        for severity in cfg.SEVERITY_LEVELS:
            try:
                model.reset()
            except AttributeError:
                pass

            loader = get_test_loader(
                dataset=cfg.DATASET,
                data_root=cfg.DATA_ROOT,
                corruption=corruption,
                severity=severity,
                n_examples=cfg.N_EXAMPLES,
                batch_size=cfg.BATCH_SIZE
            )

            acc = accuracy_on_loader(model, loader, device, method=cfg.METHOD)
            results[corruption][severity] = acc
            accs_sev1_5.append(acc)
            if severity == 5:
                accs_sev5.append(acc)

            logger.info(f"[{corruption}][sev={severity}]  acc = {acc:.2f}%")

    # ── Summary stats ─────────────────────────────────────────────────────────
    if accs_sev5:
        mean_sev5 = float(np.mean(accs_sev5))
        mce_sev5  = round(100.0 - mean_sev5, 2)
        results['__mean_sev5__']  = mean_sev5
        results['__mce_sev5__']   = mce_sev5
        logger.info(f"Mean Acc  (sev=5):   {mean_sev5:.2f}%")
        logger.info(f"mCE       (sev=5):   {mce_sev5:.2f}")

    if accs_sev1_5:
        mean_sev1_5 = float(np.mean(accs_sev1_5))
        mce_sev1_5  = round(100.0 - mean_sev1_5, 2)
        results['__mean_sev1_5__'] = mean_sev1_5
        results['__mce_sev1_5__']  = mce_sev1_5
        logger.info(f"Mean Acc  (sev=1-5): {mean_sev1_5:.2f}%")
        logger.info(f"mCE       (sev=1-5): {mce_sev1_5:.2f}")

    return results


def evaluate_pacs(model, cfg, device) -> dict:
    """
    Evaluate on PACS domain generalization.

    The source model is trained on one domain (cfg.SOURCE_DOMAIN).
    We evaluate adaptation to all 4 domains.
    """
    results = {}
    for domain in PACS_DOMAINS:
        try:
            model.reset()
        except AttributeError:
            pass

        loader = get_test_loader(
            dataset='pacs',
            data_root=cfg.DATA_ROOT,
            domain=domain,
            batch_size=cfg.BATCH_SIZE
        )

        acc = accuracy_on_loader(model, loader, device, method=cfg.METHOD)
        results[domain] = acc
        logger.info(f"[PACS domain={domain}]  acc = {acc:.2f}%")

    mean_acc = np.mean(list(results.values()))
    logger.info(f"PACS mean accuracy: {mean_acc:.2f}%")
    results['__mean__'] = mean_acc
    return results


def run_evaluation(model, cfg, device) -> dict:
    """Entry point — dispatches to the right evaluator based on cfg.DATASET."""
    if cfg.DATASET == 'pacs':
        return evaluate_pacs(model, cfg, device)
    else:
        return evaluate_corruption(model, cfg, device)
