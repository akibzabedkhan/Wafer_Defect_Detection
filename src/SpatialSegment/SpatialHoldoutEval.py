"""
SpatialHoldoutEval.py
Evaluates the trained stage-1 model on the holdout wafers that were
set aside (via get_holdout_classes) before training began, and
visualizes raw wafer vs. model prediction per class.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_data, WM38K_classes, checkpoint_dir, device, Class_threshold
from SpatialDataload import get_holdout_classes
from SpatialData import WM38KDataset
from SpatialModel import buildSpatialModel
from SpatialTrain import evaluate, print_metrics
from SpatialDataload import clean_predictions

num_defect_classes = 8

CLASS_COLORS = [
    '#e41a1c', '#377eb8', '#4daf4a', '#ff7f00',
    '#984ea3', '#a65628', '#f781bf', '#999999',
]
BACKGROUND_COLOR = '#000000'
GOOD_DIE_COLOR   = '#ffffff'
OVERLAP_COLOR    = '#ffff00'


# ─────────────────────────────────────────────────────────────────
# Metric evaluation
# ─────────────────────────────────────────────────────────────────
def get_holdout_loader(seed=42, batch_size=32):
    data = np.load(WM38K_data)
    raw_images = data["arr_0"]
    raw_labels = data["arr_1"]

    no_defect = (raw_labels.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis=1)

    holdout_by_class, all_holdout_idx = get_holdout_classes(seed=seed)

    print(f"Holdout set: {len(all_holdout_idx)} wafers across {len(holdout_by_class)} classes")
    for name, idx in holdout_by_class.items():
        print(f"  {name}: {len(idx)} wafers")

    holdout_dataset = WM38KDataset(
        raw_images[all_holdout_idx], labels[all_holdout_idx], augment=False
    )
    holdout_loader = DataLoader(
        holdout_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )
    return holdout_loader


def evaluate_on_holdout(checkpoint=None, batch_size=32):
    model, seg_criterion, cls_criterion, _ = buildSpatialModel()
    ckpt = checkpoint or os.path.join(checkpoint_dir, "best_spatial_model.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    holdout_loader = get_holdout_loader(batch_size=batch_size)

    holdout_loss, holdout_metrics = evaluate(model, holdout_loader, seg_criterion, cls_criterion)
    print_metrics(holdout_metrics, split_name="Holdout")

    return holdout_loss, holdout_metrics


# ─────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────
def colorize_mask(wafer_map, mask):
    """mask: [8, H, W] binary (0/1), already thresholded"""
    H, W = wafer_map.shape
    color_map = np.ones((H, W, 3))
    color_map[wafer_map == 0] = [0, 0, 0]

    class_hits = (mask == 1).sum(axis=0)
    for c in range(num_defect_classes):
        single_class = (mask[c] == 1) & (class_hits == 1)
        color = np.array([int(CLASS_COLORS[c][i:i+2], 16) / 255 for i in (1, 3, 5)])
        color_map[single_class] = color

    color_map[class_hits >= 2] = [1.0, 1.0, 0.0]
    return color_map


def visualize_holdout_predictions(model=None, checkpoint=None, examples_per_class=10,
                                   save_dir='visualizations/holdout_predictions/'):
    os.makedirs(save_dir, exist_ok=True)

    if model is None:
        model, _, _, _ = buildSpatialModel()
        ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded checkpoint: {ckpt}")
    model.eval()

    data = np.load(WM38K_data)
    raw_images = data["arr_0"]

    holdout_by_class, _ = get_holdout_classes(seed=42)

    thresholds = torch.tensor(
        [Class_threshold[c] for c in range(num_defect_classes)], dtype=torch.float32
    ).view(1, -1, 1, 1).to(device)

    for class_name, indices in holdout_by_class.items():
        chosen = indices[:examples_per_class]
        n = len(chosen)

        batch = raw_images[chosen]

        imgs = torch.tensor(raw_images[chosen] / 2.0, dtype=torch.float32).unsqueeze(1).to(device)
        with torch.no_grad():
            seg_logits, _, _ = model(imgs)
            probs = torch.sigmoid(seg_logits)
            preds = (probs > thresholds).float().cpu().numpy()

        valid = (batch != 0).astype(np.float32)[:, None, :, :]
        preds *= valid
        
        preds = clean_predictions(preds)


        fig, axes = plt.subplots(2, n, figsize=(3 * n, 7))
        if n == 1:
            axes = axes.reshape(2, 1)
        fig.suptitle(f'Holdout: {class_name} ({n} examples)', fontsize=11, fontweight='bold')

        for col, idx in enumerate(chosen):
            wafer_map = raw_images[idx]

            raw_rgb = np.ones((*wafer_map.shape, 3))
            raw_rgb[wafer_map == 0] = [0, 0, 0]
            raw_rgb[wafer_map == 2] = [1, 0, 0]
            axes[0, col].imshow(raw_rgb, interpolation='nearest')
            axes[0, col].set_title(f'Wafer {idx} (raw)', fontsize=7)
            axes[0, col].axis('off')

            pred_rgb = colorize_mask(wafer_map, preds[col])
            axes[1, col].imshow(pred_rgb, interpolation='nearest')
            axes[1, col].set_title(f'Wafer {idx} (predicted)', fontsize=7)
            axes[1, col].axis('off')

        legend_handles = [
            mpatches.Patch(color=GOOD_DIE_COLOR, label='Good die', ec='grey'),
            mpatches.Patch(color=BACKGROUND_COLOR, label='Background'),
            mpatches.Patch(color=OVERLAP_COLOR, label='Overlap (2+ classes)'),
            mpatches.Patch(color=CLASS_COLORS[WM38K_classes.index(class_name)], label=class_name),
        ]
        fig.legend(handles=legend_handles, loc='lower center',
                   ncol=min(len(legend_handles), 5), fontsize=7, bbox_to_anchor=(0.5, -0.05))

        save_path = os.path.join(save_dir, f'{class_name}.png')
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    print(f"\nDone — all figures saved to {save_dir}")


if __name__ == "__main__":
    evaluate_on_holdout()
    visualize_holdout_predictions(examples_per_class=10)