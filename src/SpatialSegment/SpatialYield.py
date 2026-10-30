"""
SpatialYield.py
Yield analysis operating on unified prediction masks (values {-1, 0, 1}:
background / good die / defect), the same format produced by
SpatialDataload.make_pseudo_labels. Training-time logits are converted to
this format via logits_to_masks before any metric is computed, so there is
a single mask-based implementation used everywhere.

Provides:
  1. Dies lost / DAR per class — which defects cost the most dies.
  2. Co-occurrence matrix — which defect pairs most often share a die.
  3. Spatial hotspot heatmaps — where each defect most commonly appears.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import (
    WM38K_classes,
    WM38K_data,
    number_of_classes,
    background_label,
    defect_label,
    checkpoint_dir,
    device,
)

num_defect_classes = number_of_classes - 1  # 8
THRESHOLD = 0.5


def logits_to_masks(seg_logits, wafer_maps, thresholds):
    """
    Converts raw segmentation logits into the same {-1, 0, 1} mask format
    produced by make_pseudo_labels, so training-time metrics and
    pseudo-label metrics share one implementation downstream.

    seg_logits : [B, num_defect_classes, H, W] tensor
    wafer_maps : [B, H, W] tensor, values {0, 1, 2}
    thresholds : [1, num_defect_classes, 1, 1] tensor

    Returns: [B, num_defect_classes, H, W] tensor, values {-1, 0, 1}
    """
    probs = torch.sigmoid(seg_logits)
    preds = (probs > thresholds).float()

    valid = (wafer_maps != 0).float().unsqueeze(1).expand_as(preds)
    masks = preds * valid + (background_label * (1 - valid))
    return masks


def compute_dies_lost(masks):
    """
    masks : [N, num_defect_classes, H, W] numpy array, values {-1, 0, 1}

    Returns a list of per-wafer dicts:
        dies_lost, DAR, total_dies_lost, total_yield_loss,
        overlap_dies, total_valid_dies
    """
    valid_mask = (masks != background_label).any(axis=1)  # [N, H, W]
    preds = np.clip(masks, 0, 1)

    results = []
    for b in range(masks.shape[0]):
        total_valid = int(valid_mask[b].sum())

        if total_valid == 0:
            results.append({
                'dies_lost':        {name: 0 for name in WM38K_classes[:num_defect_classes]},
                'DAR':              {name: 0.0 for name in WM38K_classes[:num_defect_classes]},
                'total_dies_lost':  0,
                'total_yield_loss': 0.0,
                'overlap_dies':     0,
                'total_valid_dies': 0,
            })
            continue

        dies_lost, DAR = {}, {}
        for c, name in enumerate(WM38K_classes[:num_defect_classes]):
            count = int(preds[b, c].sum())
            dies_lost[name] = count
            DAR[name] = count / total_valid

        any_defect = preds[b].any(axis=0)
        total_dies_lost = int(any_defect.sum())

        class_count = preds[b].sum(axis=0)
        overlap_dies = int((class_count >= 2).sum())

        results.append({
            'dies_lost': dies_lost,
            'DAR': DAR,
            'total_dies_lost': total_dies_lost,
            'total_yield_loss': total_dies_lost / total_valid,
            'overlap_dies': overlap_dies,
            'total_valid_dies': total_valid,
        })

    return results


def batch_yield_summary(results, cooccurrence=None):
    """
    Aggregates per-wafer compute_dies_lost results across a dataset.
    Optionally folds in a dataset-level co-occurrence matrix.
    """
    total_valid = 0
    total_lost = 0
    total_overlap = 0
    dies_lost_per_class = {name: 0 for name in WM38K_classes[:num_defect_classes]}

    for r in results:
        total_valid += r['total_valid_dies']
        total_lost += r['total_dies_lost']
        total_overlap += r['overlap_dies']
        for name in WM38K_classes[:num_defect_classes]:
            dies_lost_per_class[name] += r['dies_lost'][name]

    DAR_per_class = {
        name: dies_lost_per_class[name] / max(total_valid, 1)
        for name in WM38K_classes[:num_defect_classes]
    }
    pct_of_total = {
        name: (dies_lost_per_class[name] / max(total_lost, 1)) * 100
        for name in WM38K_classes[:num_defect_classes]
    }

    summary = {
        'dies_lost_per_class': dies_lost_per_class,
        'DAR_per_class':       DAR_per_class,
        'pct_of_total_loss':   pct_of_total,
        'total_valid_dies':    total_valid,
        'total_dies_lost':     total_lost,
        'total_overlap_dies':  total_overlap,
        'total_yield_loss':    total_lost / max(total_valid, 1),
    }

    if cooccurrence is not None:
        summary['cooccurrence_matrix'] = cooccurrence
        summary['cooccurrence_share'] = cooccurrence_share(cooccurrence)

    return summary


# Counts the amount of dies that overlapped
def compute_cooccurrence_matrix(masks):
    """
    masks : [N, num_defect_classes, H, W] numpy array, values {-1, 0, 1}

    Returns a [C, C] int64 matrix (symmetric). Off-diagonal [i, j] = number
    of dies across the batch where both class i and class j fired. The
    diagonal [i, i] = total dies lost to class i (same as dies_lost[i]).
    """
    preds = np.clip(masks, 0, 1).astype(np.int64)  # [N, C, H, W]
    C = preds.shape[1]
    flat = preds.reshape(preds.shape[0], C, -1)  # [N, C, H*W]

    matrix = np.zeros((C, C), dtype=np.int64)
    for i in range(C):
        for j in range(i, C):
            count = int((flat[:, i] * flat[:, j]).sum())
            matrix[i, j] = count
            matrix[j, i] = count

    return matrix


def cooccurrence_share(matrix):
    """
    Row-normalized version of the co-occurrence matrix: share[i, j] is the
    fraction of class i's defective dies that also carry class j.
    Not symmetric (class i's share of j differs from j's share of i when
    the two classes have different total die counts).
    """
    diag = matrix.diagonal().clip(min=1)
    return matrix / diag[:, None]



def accumulate_die_heatmaps(masks, heatmaps=None):
    """
    Incrementally builds per-class spatial hotspot maps across batches.
    masks    : [N, num_defect_classes, H, W] numpy array, values {-1, 0, 1}
    heatmaps : dict with 'defect_count' [C,H,W] and 'valid_count' [C,H,W],
               or None to initialize fresh.
    """
    valid = (masks != background_label)
    defect = (masks == defect_label)

    defect_count = defect.sum(axis=0)  # [C, H, W]
    valid_count = valid.sum(axis=0)    # [C, H, W]

    if heatmaps is None:
        return {'defect_count': defect_count, 'valid_count': valid_count}

    heatmaps['defect_count'] += defect_count
    heatmaps['valid_count'] += valid_count
    return heatmaps


def die_defect_rate(heatmaps):
    """Per-class [C, H, W] map: fraction of wafers where a die was defective, given it was present."""
    return heatmaps['defect_count'] / heatmaps['valid_count'].clip(min=1)


def get_hotspot_dies(heatmaps, class_idx, top_k=10):
    """Top-k (row, col, rate) positions most frequently hit by a given defect class."""
    rate = die_defect_rate(heatmaps)[class_idx]
    flat_idx = np.argsort(rate.ravel())[::-1][:top_k]
    coords = np.unravel_index(flat_idx, rate.shape)
    return [(int(r), int(c), float(rate[r, c])) for r, c in zip(*coords)]


def visualize_hotspots(heatmaps, top_k=10, save_dir='visualizations/yield_hotspots/'):
    """
    Saves one heatmap image per defect class showing the die-level defect
    rate across the wafer, with the top-k hotspot dies circled and ranked.
    """
    os.makedirs(save_dir, exist_ok=True)
    rate_maps = die_defect_rate(heatmaps)  # [C, H, W]

    for c, name in enumerate(WM38K_classes[:num_defect_classes]):
        rate = rate_maps[c]
        top_dies = get_hotspot_dies(heatmaps, class_idx=c, top_k=top_k)

        fig, ax = plt.subplots(figsize=(5, 5))
        vmax = max(float(rate.max()), 1e-6)
        im = ax.imshow(rate, cmap='inferno', interpolation='nearest', vmin=0, vmax=vmax)

        for rank, (row, col, r) in enumerate(top_dies, start=1):
            ax.scatter(col, row, s=90, facecolors='none', edgecolors='cyan', linewidths=1.5)
            ax.annotate(str(rank), (col, row), color='cyan', fontsize=7,
                        ha='center', va='center', fontweight='bold')

        ax.set_title(f'{name} — defect rate ({len(top_dies)} hotspots ranked)', fontsize=10)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Defect rate')

        save_path = os.path.join(save_dir, f'{name}_hotspots.png')
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    print(f"\nDone — hotspot visuals saved to {save_dir}")


def print_yield_report(summary, cooccurrence_top_k=10):
    print("\n── Yield Loss Report ───────────────────────────────")
    print(f"  {'Class':<12} {'Dies Lost':>10} {'DAR':>8} {'% of Total Loss':>16}")
    print(f"  {'─'*50}")

    for name in WM38K_classes[:num_defect_classes]:
        dies = summary['dies_lost_per_class'][name]
        dar = summary['DAR_per_class'][name]
        pct = summary['pct_of_total_loss'][name]
        print(f"  {name:<12} {dies:>10,} {dar*100:>7.2f}% {pct:>15.1f}%")

    print(f"  {'─'*50}")
    print(f"  {'Total lost':<12} {summary['total_dies_lost']:>10,} "
          f"{summary['total_yield_loss']*100:>7.2f}%")
    print(f"  {'Overlap':<12} {summary['total_overlap_dies']:>10,} "
          f"  (attributed to 2+ classes)")
    print(f"  {'Valid dies':<12} {summary['total_valid_dies']:>10,}")
    print(f"  {'─'*50}")

    if 'cooccurrence_matrix' in summary:
        print_cooccurrence_report(summary['cooccurrence_matrix'], top_k=cooccurrence_top_k)


def print_cooccurrence_report(matrix, top_k=10):
    C = matrix.shape[0]
    pairs = []
    for i in range(C):
        for j in range(i + 1, C):
            if matrix[i, j] > 0:
                pairs.append((WM38K_classes[i], WM38K_classes[j], int(matrix[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)

    print("\n── Defect Co-occurrence (top pairs) ────────────────")
    print(f"  {'Class A':<12} {'Class B':<12} {'Shared Dies':>12}")
    for a, b, count in pairs[:top_k]:
        print(f"  {a:<12} {b:<12} {count:>12,}")
    if not pairs:
        print("  (no overlapping dies found)")



def run_pseudo_yield_analysis(model, images, label_vectors, batch_size=64):
    from SpatialDataload import make_pseudo_labels

    heatmaps = None
    all_results = []
    cooccurrence = np.zeros((num_defect_classes, num_defect_classes), dtype=np.int64)

    for i in range(0, len(images), batch_size):
        end = min(i + batch_size, len(images))
        masks = make_pseudo_labels(model, images[i:end], label_vectors[i:end], batch_size=batch_size)

        all_results.extend(compute_dies_lost(masks))
        heatmaps = accumulate_die_heatmaps(masks, heatmaps)
        cooccurrence += compute_cooccurrence_matrix(masks)

    summary = batch_yield_summary(all_results, cooccurrence=cooccurrence)
    print_yield_report(summary)
    return summary, heatmaps



def run_full_dataset_yield_analysis(checkpoint=None, batch_size=64, top_k=10):
    """
    Loads the trained model and runs pseudo-label yield analysis over every
    wafer in WM38K (single-defect, multi-defect, and none), not just the
    mixed-defect subset.
    """
    from SpatialModel import buildSpatialModel

    model, _, _, _ = buildSpatialModel()
    ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    data = np.load(WM38K_data)
    raw_images = data['arr_0']
    raw_labels = data['arr_1']  # [N, 8], one-hot over defect classes only

    print(f"Running whole-dataset yield analysis on {len(raw_images)} wafers...")
    summary, heatmaps = run_pseudo_yield_analysis(
        model, raw_images, raw_labels, batch_size=batch_size
    )

    print("\nTop hotspot dies per class:")
    for c, name in enumerate(WM38K_classes[:num_defect_classes]):
        top_dies = get_hotspot_dies(heatmaps, class_idx=c, top_k=top_k)
        print(f"\n  {name}:")
        for row, col, rate in top_dies:
            print(f"    ({row}, {col}): {rate*100:.1f}%")

    visualize_hotspots(heatmaps, top_k=top_k)

    return summary, heatmaps


if __name__ == "__main__":
    run_full_dataset_yield_analysis(top_k=20)