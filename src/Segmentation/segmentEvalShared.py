"""
Re-score the 38K segmentation U-Net (checkpoints/segment_shared/best.pt) on the
SHARED 8:1:1 test split, with background pixels excluded from the wafer decision.

Why: collect() in segmentTrainShared.py marks a class present if ANY pixel's
sigmoid > 0.5, background included. masked_bce_loss never trains background
pixels, so their output is noise and every wafer ends up with every class
(exact match 0, all combo F1 = 0). Here only on-wafer (die) pixels count.

Nothing existing is modified. Run from the PROJECT ROOT:
    python src/Segmentation/segmentEvalShared.py                  # any die pixel (k=1)
    python src/Segmentation/segmentEvalShared.py --min-pixels 15  # k chosen on VAL
    python src/Segmentation/segmentEvalShared.py --sweep          # show VAL scores for several k

Outputs (new names, originals untouched) in checkpoints/segment_shared/:
    test_metrics_fixed.json, test_per_combination_fixed.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from segmentConfig import (WM38_DATA_PATH, SEG_BATCH_SIZE, SEG_LOSS_IGNORE_IDX,
                           CHECKPOINT_DIR, WM38_CLASS_NAMES, device)
from segmentModel import buildSegModel
from segmentData import WM38SegDataset
from segmentDataloadShared import make_splits
from segmentMetricsShared import per_combination_metrics, format_combo_report

OUT_DIR = os.path.join(CHECKPOINT_DIR, "segment_shared")
SWEEP_K = (1, 2, 3, 5, 8, 10, 15, 20, 25)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(OUT_DIR, "best.pt"))
    p.add_argument("--min-pixels", type=int, default=1,
                   help="die pixels a class must cover for the wafer to count as positive")
    p.add_argument("--sweep", action="store_true",
                   help="print VAL scores for several --min-pixels values (pick k here, not on test)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_loader(raw_images, labels, idx):
    ds = WM38SegDataset(raw_images[idx], labels[idx], augment=False)
    return DataLoader(ds, batch_size=SEG_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)


@torch.no_grad()
def die_pixel_counts(model, loader):
    """Per wafer and class: number of ON-WAFER pixels with sigmoid > 0.5.
    Returns counts [N, 8] and targets [N, 8]."""
    model.eval()
    counts, targets = [], []
    for images, masks, labels in loader:
        logits = model(images.to(device))
        # Background rows of the mask are all -1; die pixels are 0 (good) or the label vector
        die = (masks != SEG_LOSS_IGNORE_IDX).any(dim=3).unsqueeze(1).to(device)   # [B, 1, H, W]
        preds = (torch.sigmoid(logits) > 0.5) & die
        counts.append(preds.sum(dim=(2, 3)).cpu().numpy())
        targets.append(labels[:, :8].numpy())
    return np.vstack(counts), np.vstack(targets).astype(int)


def wafer_summary(preds, targets):
    return {
        "exact_match": float((preds == targets).all(axis=1).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
    }


def main():
    args = parse_args()

    data = np.load(WM38_DATA_PATH)
    raw_images, raw_labels = data["arr_0"], data["arr_1"]
    no_defect = (raw_labels.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis=1)         # [N, 9]

    _, idx_val, idx_test = make_splits(WM38_DATA_PATH, seed=args.seed)
    saved = os.path.join(OUT_DIR, "test_idx.npy")
    if os.path.exists(saved):
        same = np.array_equal(np.sort(np.load(saved)), np.sort(idx_test))
        print(f"Test split identical to {saved}: {same}")
        if not same:
            print("!!! WARNING: test wafers DIFFER from the training run -- results are NOT comparable. !!!")

    model, _, _ = buildSegModel()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    if args.sweep:
        print("\nVAL sweep (choose --min-pixels here, then rerun without --sweep):")
        val_counts, val_targets = die_pixel_counts(model, make_loader(raw_images, labels, idx_val))
        for k in SWEEP_K:
            vp = (val_counts >= k).astype(int)
            _, g = per_combination_metrics(vp, val_targets, WM38_CLASS_NAMES[:8])
            print(f"  k={k:3d}  exact={wafer_summary(vp, val_targets)['exact_match']:.4f}  "
                  f"All38 F1={g['All38']['f1']:.4f}")
        return

    # ── Score the TEST split once ──────────────────────────────────
    counts, targets = die_pixel_counts(model, make_loader(raw_images, labels, idx_test))
    preds = (counts >= args.min_pixels).astype(int)

    combo_metrics, group_avg = per_combination_metrics(preds, targets, WM38_CLASS_NAMES[:8])
    print(format_combo_report(combo_metrics, group_avg,
                              f"Segmentation U-Net on MixedWM38 -- TEST (n={len(targets)}, "
                              f"die pixels only, min_pixels={args.min_pixels})"))
    ws = wafer_summary(preds, targets)
    print(f"\nExact match: {ws['exact_match']:.4f} | Macro F1 (per class): {ws['macro_f1']:.4f} | "
          f"Micro F1: {ws['micro_f1']:.4f}")

    out = {"n_test": int(len(targets)), "min_pixels": args.min_pixels, "rule": "die pixels only",
           "wafer": ws, "group_avg": group_avg, "combo_metrics": combo_metrics}
    with open(os.path.join(OUT_DIR, "test_metrics_fixed.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT_DIR, "test_per_combination_fixed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["combination", "support", "accuracy", "precision", "recall", "f1"])
        for k, m in combo_metrics.items():
            w.writerow([k, m["support"], m["accuracy"] * 100, m["precision"] * 100,
                        m["recall"] * 100, m["f1"] * 100])
    print(f"\nSaved results to {OUT_DIR} (test_metrics_fixed.json, test_per_combination_fixed.csv)")


if __name__ == "__main__":
    main()
