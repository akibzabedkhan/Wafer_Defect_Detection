"""""

Analytical yield loss computation from segmentation model outputs.
No additional training required — pure post-processing.

Yield Loss per defect class is defined as:
    DAR_c = (dies predicted defective AND belonging to class c) / total valid dies

Total yield loss is the union of all defective dies across all classes.
A die killed by both Donut and Scratch counts once in total yield loss
but is attributed to BOTH classes individually.
"""

import torch
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(__file__))
from segmentConfig import WM38_CLASS_NAMES, device


def compute_valid_dies(wafer_map):
    """
    Count total valid die positions on wafer.
    wafer_map: [H, W] tensor or array, values {0=background, 1=good, 2=defective}
    Returns: scalar int
    """
    if isinstance(wafer_map, torch.Tensor):
        return (wafer_map != 0).sum().item()
    return (wafer_map != 0).sum()


def compute_yield_loss(logits, wafer_maps, threshold   = 0.5, class_names = WM38_CLASS_NAMES[:8]):
    """
    Compute per-defect-class yield loss (DAR) from model logits.

    Args:
        logits     : [B, 8, H, W]  raw model output (pre-sigmoid)
        wafer_maps : [B, H, W]     original wafer maps, values {0,1,2}
                                   0=background, 1=good die, 2=defective die
        threshold  : float         sigmoid threshold for defect prediction
        class_names: list[str]     defect class names, length 8

    Returns:
        results: list of dicts, one per wafer in batch
        Each dict contains:
            'DAR'             : {class_name: float}  per-class yield loss
            'total_yield_loss': float                 union of all defective dies
            'overlap_dies'    : int                   dies attributed to 2+ classes
            'total_valid_dies': int                   valid die positions on wafer
    """
    # Sigmoid to get per-class probabilities
    probs = torch.sigmoid(logits)                       # [B, 8, H, W]

    # Binary predictions per class per pixel
    preds = (probs > threshold).float()                 # [B, 8, H, W]

    # Valid die mask — excludes background (pixel == 0)
    valid_mask = (wafer_maps != 0).float()              # [B, H, W]

    # Expand valid mask across class dimension
    valid_expanded = valid_mask.unsqueeze(1).expand_as(preds)  # [B, 8, H, W]

    # Apply valid mask — only count predictions on real die positions
    preds_valid = preds * valid_expanded                # [B, 8, H, W]

    results = []

    for b in range(logits.shape[0]):
        total_valid = valid_mask[b].sum().item()

        if total_valid == 0:
            # Edge case: wafer has no valid dies
            results.append({
                #defect area ratio
                'DAR':              {name: 0.0 for name in class_names},
                'total_yield_loss': 0.0,
                'overlap_dies':     0,
                'total_valid_dies': 0,
            })
            continue

        # Per-class DAR (Defect area ratio)
        DAR = {}
        for c, name in enumerate(class_names):
            defective_dies_c  = preds_valid[b, c].sum().item()
            DAR[name]         = defective_dies_c / total_valid

        # Total yield loss — union of all defective dies across classes
        # any(dim=0) → True if ANY class predicts defect at that die
        any_defect    = preds_valid[b].any(dim=0).float()      # [H, W]
        total_yl      = any_defect.sum().item() / total_valid

        # Overlap dies — attributed to 2 or more classes simultaneously
        class_count   = preds_valid[b].sum(dim=0)              # [H, W]
        overlap_dies  = (class_count >= 2).sum().item()

        results.append({
            'DAR':              DAR,
            'total_yield_loss': total_yl,
            'overlap_dies':     overlap_dies,
            'total_valid_dies': int(total_valid),
        })

    return results


def print_yield_report(result, wafer_idx=0):
    """
    Pretty-print yield loss for a single wafer result dict.
    """
    print(f"\n── Wafer {wafer_idx} Yield Report ──────────────────")
    print(f"  Total valid dies : {result['total_valid_dies']}")
    print(f"  Total yield loss : {result['total_yield_loss']*100:.2f}%")
    print(f"  Overlap dies     : {result['overlap_dies']} "
          f"(attributed to 2+ defect classes)")
    print(f"\n  Per-class Defect Area Ratio (DAR):")
    print(f"  {'Class':<12} {'DAR':>8} {'Yield Loss':>12}")
    print(f"  {'-'*34}")
    for name, dar in result['DAR'].items():
        if dar > 0:
            print(f"  {name:<12} {dar:>8.4f} {dar*100:>11.2f}%")
        else:
            print(f"  {name:<12} {dar:>8.4f} {'—':>12}")
    print(f"  {'-'*34}")


def batch_yield_summary(results, class_names=WM38_CLASS_NAMES[:8]):
    """
    Aggregate yield statistics across a batch or full dataset.

    Returns:
        summary dict with mean/std DAR per class and mean total yield loss
    """
    total_yls = [r['total_yield_loss'] for r in results]
    dar_by_class = {name: [] for name in class_names}

    for r in results:
        for name in class_names:
            dar_by_class[name].append(r['DAR'][name])

    summary = {
        'mean_total_yield_loss': float(np.mean(total_yls)),
        'std_total_yield_loss':  float(np.std(total_yls)),
        'per_class': {
            name: {
                'mean_DAR': float(np.mean(vals)),
                'std_DAR':  float(np.std(vals)),
            }
            for name, vals in dar_by_class.items()
        }
    }

    return summary


def print_batch_summary(summary, class_names=WM38_CLASS_NAMES[:8]):
    """
    Pretty-print aggregate yield statistics across a dataset.
    """
    print("\n── Dataset Yield Summary ───────────────────────────")
    print(f"  Mean total yield loss : "
          f"{summary['mean_total_yield_loss']*100:.2f}% "
          f"± {summary['std_total_yield_loss']*100:.2f}%")
    print(f"\n  Per-class Mean DAR:")
    print(f"  {'Class':<12} {'Mean DAR':>10} {'Std DAR':>10}")
    print(f"  {'-'*34}")
    for name in class_names:
        m = summary['per_class'][name]['mean_DAR']
        s = summary['per_class'][name]['std_DAR']
        print(f"  {name:<12} {m*100:>9.2f}% {s*100:>9.2f}%")
    print(f"  {'-'*34}")