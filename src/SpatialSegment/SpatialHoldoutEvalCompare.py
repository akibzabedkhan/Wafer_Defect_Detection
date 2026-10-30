"""
SpatialHoldoutEvalCompare.py
Evaluates the trained stage-1 model on real WM38K holdout single-defect
wafers using the same pseudo-label pipeline and metrics as the synthetic
mixed-wafer benchmark (EvalPseudo.py), so results are directly comparable.

Ground truth is built from denoised wafer maps (same connected-component
cleaning used for the synthetic benchmark's clean masks) so precision/recall
are measured against the true defect region rather than raw sensor noise.
The model still runs inference on the original noisy images.
"""

import numpy as np
import torch
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_data, WM38K_classes, checkpoint_dir, device
from SpatialModel import buildSpatialModel, num_defect_classes
from SpatialDataload import make_pseudo_labels, get_holdout_classes
from SpatialData import build_spatial_masks
from SpatialBenchmark import denoise_wafer_map
from SpatialEvalPseudo import compute_synthetic_metrics, compute_wafer_accuracy


def build_gt_masks(images, label_vectors_8):
    """
    Ground-truth masks built from denoised wafer maps — each wafer is
    single-defect, so its dominant (one-hot active) class is used to
    select the right DENOISE_CONFIG entry before mask construction.
    """
    dominant = np.argmax(label_vectors_8, axis=1)
    cleaned_images = np.stack([
        denoise_wafer_map(images[i], dominant[i]) for i in range(len(images))
    ])
    return np.stack([
        build_spatial_masks(cleaned_images[i], label_vectors_8[i])
        for i in range(len(images))
    ])


def evaluate_holdout_singles(checkpoint=None, batch_size=64):
    model, _, _, _ = buildSpatialModel()
    ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    data = np.load(WM38K_data)
    raw_images = data["arr_0"]
    raw_labels = data["arr_1"]

    _, all_holdout_idx = get_holdout_classes(seed=42)
    images = raw_images[all_holdout_idx]
    label_vectors_8 = raw_labels[all_holdout_idx, :num_defect_classes]

    print(f"\nWM38K Holdout Singles: {len(images)} wafers")

    gt_masks = build_gt_masks(images, label_vectors_8)
    pseudo_masks = make_pseudo_labels(model, images, label_vectors_8, batch_size=batch_size)

    metrics = compute_synthetic_metrics(pseudo_masks, gt_masks)

    # Override has_gt using actual label activity — a class only counts as
    # "present" if it was ever the active diagnosis, not just because some
    # valid (non-background) die pixels exist for that channel.
    label_has_gt = (label_vectors_8.sum(axis=0) > 0)
    active_class_idx = [c for c in range(num_defect_classes) if label_has_gt[c]]

    print("\nPer-class metrics:")
    for c in active_class_idx:
        name = WM38K_classes[c]
        print(f"  {name:<12} IoU: {metrics['iou_per_class'][name]:.4f}  "
              f"Prec: {metrics['precision_per_class'][name]:.4f}  "
              f"Recall: {metrics['recall_per_class'][name]:.4f}  "
              f"F1: {metrics['f1_per_class'][name]:.4f}")

    # Recompute mIoU restricted to the truly-active classes
    active_ious = np.array([metrics['iou_per_class'][WM38K_classes[c]] for c in active_class_idx])
    unweighted_miou = float(np.mean(active_ious))
    print(f"  Unweighted mIoU: {unweighted_miou:.4f}")
    print(f"  Weighted mIoU:   {metrics['weighted_miou']:.4f}")

    wafer_acc = compute_wafer_accuracy(pseudo_masks, label_vectors_8, active_class_idx)

    print(f"\nWafer-level exact-match accuracy: {wafer_acc['wafer_accuracy']:.4f}")
    print("  Per-class presence accuracy:")
    for c in active_class_idx:
        name = WM38K_classes[c]
        print(f"    {name:<12} {wafer_acc['per_class_presence_accuracy'][name]:.4f}")

    return metrics, wafer_acc


if __name__ == "__main__":
    evaluate_holdout_singles()