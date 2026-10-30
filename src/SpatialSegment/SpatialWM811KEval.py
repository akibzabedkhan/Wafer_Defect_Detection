"""
SpatialWM811KEval.py
Evaluates the trained stage-1 model on real WM811K single-defect wafers,
using the same pseudo-label pipeline and metrics as EvalPseudo.py /
SpatialHoldoutEvalCompare.py, so results are directly comparable.

IMPORTANT — train/test leakage guard:
WM811K singles are folded into the combined WM38K+WM811K single pool in
SpatialDataload.getWM38KLoaders, and split train/val/test alongside the
WM38K singles at that point. That means some WM811K wafers were used for
training. To avoid scoring the model on wafers it has already seen, this
script reconstructs that exact split (same seed, same stratification logic)
and restricts evaluation to the WM811K wafers that fell in the val+test
partition only.

Ground truth is built directly from the raw (resized) WM811K wafer maps —
denoising is intentionally skipped here (see build_gt_masks for why). This
means precision/recall/IoU numbers from this script are NOT directly
comparable to the denoised-GT numbers from SpatialEvalPseudo /
SpatialHoldoutEvalCompare — treat this as a quick check of whether
detection is working at all on WM811K, not a final benchmark number.
"""

import numpy as np
import torch
import sys
import os
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_data, WM38K_classes, checkpoint_dir, device
from SpatialModel import buildSpatialModel, num_defect_classes
from SpatialDataload import make_pseudo_labels, get_holdout_classes
from SpatialData import build_spatial_masks
from SpatialEvalPseudo import compute_synthetic_metrics, compute_wafer_accuracy
from SpatialWm811K import load_wm811k_singles
from SpatialBenchmark import denoise_wafer_map_wm811k


def get_wm811k_eval_split(seed=42, include_train=False):
    """
    Reconstructs the exact train/val/test split performed in
    SpatialDataload.getWM38KLoaders on the combined WM38K+WM811K single
    pool, then extracts the WM811K-only portion of each partition.

    Returns:
        held_out_idx       : WM811K-local indices in val+test (never trained on)
        wm811k_images_all  : full WM811K single-defect image array
        wm811k_labels_all  : full WM811K single-defect one-hot [N, 8] label array

    If include_train=True, instead returns (train_idx, val_idx, test_idx)
    as WM811K-local indices, for diagnostics.
    """
    data = np.load(WM38K_data)
    raw_labels = data["arr_1"]

    defect_count = raw_labels.sum(axis=1)
    single = np.where(defect_count == 1)[0]

    # Same holdout-class exclusion applied in getWM38KLoaders before splitting
    _, holdout_idx = get_holdout_classes(seed=seed)
    single = np.setdiff1d(single, holdout_idx)
    n_wm38k_single = len(single)

    wm811k_defect_images, wm811k_defect_labels, _, _ = load_wm811k_singles()
    n_wm811k = len(wm811k_defect_images)

    # Same stratification target used in getWM38KLoaders
    combined_labels_8 = np.concatenate([raw_labels[single], wm811k_defect_labels], axis=0)
    dominant_label_single = np.argmax(combined_labels_8, axis=1)

    combined_n = n_wm38k_single + n_wm811k
    train_idx, temp_idx = train_test_split(
        np.arange(combined_n), test_size=0.30,
        random_state=seed, stratify=dominant_label_single
    )
    dominant_label_temp = dominant_label_single[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=dominant_label_temp
    )

    def to_wm811k_local(idx_array):
        # Combined-pool indices >= n_wm38k_single point into the WM811K
        # block; shift back down to local WM811K indexing.
        wm811k_mask = idx_array >= n_wm38k_single
        return idx_array[wm811k_mask] - n_wm38k_single

    wm811k_train = to_wm811k_local(train_idx)
    wm811k_val = to_wm811k_local(val_idx)
    wm811k_test = to_wm811k_local(test_idx)

    print(f"WM811K singles split — train: {len(wm811k_train)}  "
          f"val: {len(wm811k_val)}  test: {len(wm811k_test)}  "
          f"(total WM811K singles: {n_wm811k})")

    if include_train:
        return wm811k_train, wm811k_val, wm811k_test

    held_out_idx = np.concatenate([wm811k_val, wm811k_test])
    return held_out_idx, wm811k_defect_images, wm811k_defect_labels


def build_gt_masks(images, label_vectors_8):
    """
    Ground-truth masks built from denoised WM811K wafer maps, using
    denoise_wafer_map_wm811k (covers all 8 classes, including Near-Full
    and Random, unlike the WM38K DENOISE_CONFIG).
    """
    dominant = np.argmax(label_vectors_8, axis=1)
    cleaned_images = np.stack([
        denoise_wafer_map_wm811k(images[i], dominant[i]) for i in range(len(images))
    ])
    return np.stack([
        build_spatial_masks(cleaned_images[i], label_vectors_8[i])
        for i in range(len(images))
    ])

def evaluate_wm811k_singles(checkpoint=None, batch_size=64, seed=42):
    model, _, _, _ = buildSpatialModel()
    ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    held_out_idx, wm811k_images_all, wm811k_labels_all = get_wm811k_eval_split(seed=seed)

    images = wm811k_images_all[held_out_idx]
    label_vectors_8 = wm811k_labels_all[held_out_idx]

    print(f"\nWM811K Held-out Singles (val+test only): {len(images)} wafers")

    gt_masks = build_gt_masks(images, label_vectors_8)
    pseudo_masks = make_pseudo_labels(model, images, label_vectors_8, batch_size=batch_size)

    metrics = compute_synthetic_metrics(pseudo_masks, gt_masks)

    # Override has_gt using actual label activity — a class only counts as
    # "present" if it was ever the active diagnosis in this held-out set.
    label_has_gt = (label_vectors_8.sum(axis=0) > 0)
    active_class_idx = [c for c in range(num_defect_classes) if label_has_gt[c]]

    if not active_class_idx:
        print("No active classes present in the WM811K held-out split — nothing to score.")
        return metrics, None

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
    evaluate_wm811k_singles()