import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_classes, device, checkpoint_dir
from SpatialDataload import make_pseudo_labels
from SpatialModel import buildSpatialModel
from SpatialBenchmark import load_clean_vs_noisy_benchmark

num_defect_classes = 8

CLASS_COLORS = [
    '#e41a1c', '#377eb8', '#4daf4a', '#ff7f00',
    '#984ea3', '#a65628', '#f781bf', '#999999',
]
BACKGROUND_COLOR = '#000000'
GOOD_DIE_COLOR   = '#ffffff'
OVERLAP_COLOR    = '#ffff00'


def colorize_mask(wafer_map, mask):
    H, W = wafer_map.shape
    color_map = np.ones((H, W, 3))

    bg = wafer_map == 0
    color_map[bg] = [0, 0, 0]

    class_hits = (mask == 1).sum(axis=0)

    for c in range(num_defect_classes):
        single_class = (mask[c] == 1) & (class_hits == 1)
        color = np.array([int(CLASS_COLORS[c][i:i+2], 16) / 255 for i in (1, 3, 5)])
        color_map[single_class] = color

    overlap = class_hits >= 2
    color_map[overlap] = [1.0, 1.0, 0.0]

    return color_map




def visualize_synthetic_comparison(model=None, checkpoint=None, examples_per_combo=5,
                                    save_dir='visualizations/synthetic_pseudo_compare/'):
    os.makedirs(save_dir, exist_ok=True)

    if model is None:
        model, _, _, _ = buildSpatialModel()
        ckpt = checkpoint or os.path.join(checkpoint_dir, 'best_spatial_model.pt')
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded checkpoint: {ckpt}")
    model.eval()

    noisy_maps, noisy_masks, clean_maps, clean_masks, labels, combo_labels = load_clean_vs_noisy_benchmark()

    print("Generating pseudo masks for noisy synthetic benchmark...")
    pseudo_masks = make_pseudo_labels(model, noisy_maps, labels)

    unique_combos = np.unique(combo_labels)
    print(f"Found {len(unique_combos)} combos in synthetic benchmark")

    for combo in unique_combos:
        indices = np.where(combo_labels == combo)[0][:examples_per_combo]
        n = len(indices)

        fig, axes = plt.subplots(5, n, figsize=(3 * n, 16))
        if n == 1:
            axes = axes.reshape(5, 1)

        fig.suptitle(f'Synthetic Benchmark: {combo}  ({n} examples)',
                     fontsize=11, fontweight='bold')

        for col, idx in enumerate(indices):
            noisy_map = noisy_maps[idx]
            clean_map = clean_maps[idx]

            # Row 0 — raw noisy overlapped wafer
            raw_rgb = np.ones((*noisy_map.shape, 3))
            raw_rgb[noisy_map == 0] = [0, 0, 0]
            raw_rgb[noisy_map == 2] = [1, 0, 0]
            axes[0, col].imshow(raw_rgb, interpolation='nearest')
            axes[0, col].set_title(f'Wafer {idx} (noisy raw)', fontsize=7)
            axes[0, col].axis('off')

            # Row 1 — noisy ground truth
            noisy_gt_rgb = colorize_mask(noisy_map, noisy_masks[idx])
            axes[1, col].imshow(noisy_gt_rgb, interpolation='nearest')
            axes[1, col].set_title(f'Wafer {idx} (noisy GT)', fontsize=7)
            axes[1, col].axis('off')

            # Row 2 — clean overlapped wafer
            clean_rgb = np.ones((*clean_map.shape, 3))
            clean_rgb[clean_map == 0] = [0, 0, 0]
            clean_rgb[clean_map == 2] = [1, 0, 0]
            axes[2, col].imshow(clean_rgb, interpolation='nearest')
            axes[2, col].set_title(f'Wafer {idx} (clean raw)', fontsize=7)
            axes[2, col].axis('off')

            # Row 3 — clean ground truth
            clean_gt_rgb = colorize_mask(clean_map, clean_masks[idx])
            axes[3, col].imshow(clean_gt_rgb, interpolation='nearest')
            axes[3, col].set_title(f'Wafer {idx} (clean GT)', fontsize=7)
            axes[3, col].axis('off')

            # Row 4 — model prediction (fed the noisy wafer)
            pseudo_rgb = colorize_mask(noisy_map, pseudo_masks[idx])
            axes[4, col].imshow(pseudo_rgb, interpolation='nearest')
            axes[4, col].set_title(f'Wafer {idx} (predicted)', fontsize=7)
            axes[4, col].axis('off')

        legend_handles = [
            mpatches.Patch(color=GOOD_DIE_COLOR, label='Good die', ec='grey'),
            mpatches.Patch(color=BACKGROUND_COLOR, label='Background'),
            mpatches.Patch(color=OVERLAP_COLOR, label='Overlap (2+ classes)'),
        ]
        active_classes = [c for c in combo.split('+')]
        for name in active_classes:
            c = WM38K_classes.index(name)
            legend_handles.append(mpatches.Patch(color=CLASS_COLORS[c], label=name))

        fig.legend(handles=legend_handles, loc='lower center',
                   ncol=min(len(legend_handles), 5), fontsize=7,
                   bbox_to_anchor=(0.5, -0.03))

        safe_name = combo.replace('+', '-')
        save_path = os.path.join(save_dir, f'{safe_name}.png')
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    print(f"\nDone — all figures saved to {save_dir}")

if __name__ == '__main__':
    visualize_synthetic_comparison(examples_per_combo=5)