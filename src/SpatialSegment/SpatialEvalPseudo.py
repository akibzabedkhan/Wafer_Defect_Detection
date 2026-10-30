import numpy as np
import torch
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_classes, checkpoint_dir, device, loss_ignore_index
from SpatialModel import buildSpatialModel, num_defect_classes
from SpatialDataload import Holdout_classes, make_pseudo_labels
from SpatialBenchmark import load_clean_vs_noisy_benchmark

def compute_synthetic_metrics(pseudo_masks, gt_masks):
    all_tp = np.zeros(num_defect_classes)
    all_fp = np.zeros(num_defect_classes)
    all_fn = np.zeros(num_defect_classes)
    has_gt = np.zeros(num_defect_classes, dtype=bool)

    valid = (gt_masks != loss_ignore_index)
    targets = np.clip(gt_masks, 0.0, 1.0)
    preds = np.clip(pseudo_masks, 0.0, 1.0)

    for c in range(num_defect_classes):
        v = valid[:, c]
        p = preds[:, c][v]
        t = targets[:, c][v]
        has_gt[c] = v.any() and (t.sum() > 0)   # require an actual positive, not just on-wafer pixels
        all_tp[c] = (p * t).sum()
        all_fp[c] = (p * (1 - t)).sum()
        all_fn[c] = ((1 - p) * t).sum()

    iou = all_tp / (all_tp + all_fp + all_fn).clip(min=1e-6)
    precision = all_tp / (all_tp + all_fp).clip(min=1e-6)
    recall = all_tp / (all_tp + all_fn).clip(min=1e-6)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-6)

    # Classes with no ground truth in this benchmark contribute NaN, not 0,
    # so they're excluded from both means rather than penalized.
    iou = np.where(has_gt, iou, np.nan)
    precision = np.where(has_gt, precision, np.nan)
    recall = np.where(has_gt, recall, np.nan)
    f1 = np.where(has_gt, f1, np.nan)

    unweighted_miou = float(np.nanmean(iou))

    # Weighted mIoU — weight by instance count (tp + fn), restricted to
    # classes actually present in this benchmark (has_gt)
    instance_counts = all_tp + all_fn
    weighted_valid = has_gt & (instance_counts > 0)
    if weighted_valid.any():
        weighted_miou = float(
            (iou[weighted_valid] * instance_counts[weighted_valid]).sum()
            / instance_counts[weighted_valid].sum()
        )
    else:
        weighted_miou = float('nan')

    return {
        'iou_per_class': {WM38K_classes[c]: iou[c] for c in range(num_defect_classes)},
        'precision_per_class': {WM38K_classes[c]: precision[c] for c in range(num_defect_classes)},
        'recall_per_class': {WM38K_classes[c]: recall[c] for c in range(num_defect_classes)},
        'f1_per_class': {WM38K_classes[c]: f1[c] for c in range(num_defect_classes)},
        'unweighted_miou': unweighted_miou,
        'weighted_miou': weighted_miou,
        'has_gt': {WM38K_classes[c]: bool(has_gt[c]) for c in range(num_defect_classes)},
    }

def compute_wafer_accuracy(pseudo_masks, labels, active_class_idx):
    """
    Wafer-level exact-match accuracy, restricted to the classes actually
    present in this benchmark (active_class_idx). For each wafer, checks
    whether the set of active-class predictions exactly matches the set of
    true active classes — no partial credit, and classes outside
    active_class_idx (e.g. Near-Full/Random, never part of this benchmark)
    are excluded entirely rather than trivially counted as correct.

    pseudo_masks     : [N, num_defect_classes, H, W]  values {-1, 0, 1}
    labels           : [N, >=num_defect_classes]      one-hot ground truth
    active_class_idx : list/array of class indices to include in the check
    """
    active_class_idx = np.array(active_class_idx)

    predicted_active = (pseudo_masks == 1).any(axis=(2, 3))          # [N, num_defect_classes]
    true_active = (labels[:, :num_defect_classes] > 0.5)             # [N, num_defect_classes]

    predicted_active = predicted_active[:, active_class_idx]         # [N, len(active_class_idx)]
    true_active = true_active[:, active_class_idx]

    exact_match = (predicted_active == true_active).all(axis=1)      # [N]
    wafer_accuracy = float(exact_match.mean())

    per_class_accuracy = {
        WM38K_classes[c]: float((predicted_active[:, i] == true_active[:, i]).mean())
        for i, c in enumerate(active_class_idx)
    }

    return {
        'wafer_accuracy': wafer_accuracy,
        'per_class_presence_accuracy': per_class_accuracy,
        'exact_match_mask': exact_match,
    }


def compute_per_combo_metrics(pseudo_masks, gt_masks, combo_labels):
    results = {}
    for combo in np.unique(combo_labels):
        idx = np.where(combo_labels == combo)[0]
        combo_metrics = compute_synthetic_metrics(pseudo_masks[idx], gt_masks[idx])

        # Only average IoU over classes actually present in this combo
        active_names = combo.split('+')
        active_ious = [combo_metrics['iou_per_class'][name] for name in active_names]
        combo_metrics['combo_miou'] = float(np.mean(active_ious))

        results[combo] = combo_metrics
    return results

def evaluate_pseudo_labels_on_synthetic(checkpoint=None):
    noisy_maps, noisy_masks, clean_maps, clean_masks, labels, combo_labels = load_clean_vs_noisy_benchmark()

    model, _, _, _ = buildSpatialModel()
    ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    pseudo_masks = make_pseudo_labels(model, noisy_maps, labels)

    overall = compute_synthetic_metrics(pseudo_masks, clean_masks)
    print("\nOverall synthetic benchmark metrics:")
    for name in WM38K_classes[:num_defect_classes]:
        if not overall['has_gt'][name]:
            continue
        print(f"  {name:<12} IoU: {overall['iou_per_class'][name]:.4f}  "
              f"Prec: {overall['precision_per_class'][name]:.4f}  "
              f"Recall: {overall['recall_per_class'][name]:.4f}  "
              f"F1: {overall['f1_per_class'][name]:.4f}")
    print(f"  Unweighted mIoU: {overall['unweighted_miou']:.4f}")
    print(f"  Weighted mIoU:   {overall['weighted_miou']:.4f}")

    active_class_idx = [WM38K_classes.index(name) for name in Holdout_classes]
    wafer_acc = compute_wafer_accuracy(pseudo_masks, labels, active_class_idx)
    print(f"\nWafer-level exact-match accuracy: {wafer_acc['wafer_accuracy']:.4f}")
    print("  Per-class presence accuracy:")
    for name in Holdout_classes:
        print(f"    {name:<12} {wafer_acc['per_class_presence_accuracy'][name]:.4f}")

    per_combo = compute_per_combo_metrics(pseudo_masks, clean_masks, combo_labels)
    print("\nPer-combo mIoU:")
    for combo, metrics in sorted(per_combo.items(), key=lambda x: x[1]['combo_miou']):
        print(f"  {combo:<25} mIoU: {metrics['combo_miou']:.4f}")

    return overall, per_combo, wafer_acc

if __name__ == "__main__":
    evaluate_pseudo_labels_on_synthetic()