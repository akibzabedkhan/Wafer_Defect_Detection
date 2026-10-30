"""
Re-evaluate a trained WM-811K LightWMNet checkpoint on the held-out test split.

    python -m lightwmnet.evaluate_wm811k
    python -m lightwmnet.evaluate_wm811k --img-size 128 --cls-threshold 0.4

--img-size must match the value used for training.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from lightwmnet.data.preprocess import CLASS_NAMES, NUM_SEG_CLASSES
from lightwmnet.data.wm811k import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR,
    load_wm811k_arrays, make_wm811k_splits, WaferArrayDataset,
)
from lightwmnet.losses import LightWMNetLoss
from lightwmnet.metrics_wm811k import wafer_metrics, format_report
from lightwmnet.models.lightwmnet import LightWMNet
from lightwmnet.train_wm811k import collect_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/best.pt")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-area", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    amp = device.type == "cuda"
    ckpt = args.ckpt or os.path.join(args.out_dir, "best.pt")

    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir)
    splits_file = os.path.join(args.out_dir, "splits.npz")
    if os.path.exists(splits_file):
        test_idx = np.load(splits_file)["test"]
    else:
        test_idx = make_wm811k_splits(bits, seed=args.seed)[2]

    ds = WaferArrayDataset(wafer_maps, bits, test_idx, augment=False, min_area=args.min_area)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model = LightWMNet(num_defect_types=8, num_seg_classes=NUM_SEG_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    criterion = LightWMNetLoss(num_seg_classes=NUM_SEG_CLASSES)

    preds, targets, _ = collect_predictions(model, loader, criterion, device,
                                            args.img_size, amp, args.cls_threshold)
    m = wafer_metrics(preds, targets, CLASS_NAMES)
    print(format_report(m, f"LightWMNet on WM-811K -- TEST (threshold {args.cls_threshold})"))
    with open(os.path.join(args.out_dir, "test_metrics_reeval.json"), "w") as f:
        json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
