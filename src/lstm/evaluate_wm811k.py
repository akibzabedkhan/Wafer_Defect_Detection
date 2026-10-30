"""
Re-evaluate a trained WM-811K LSTM checkpoint on the held-out test split.

    python -m lstm.evaluate_wm811k
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from lstm.data.wm811k import (
    CLASS_NAMES, DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR,
    load_wm811k_arrays, make_wm811k_splits, WM811KClassificationDataset,
)
from lstm.metrics_wm811k import wafer_metrics, format_report
from lstm.model import LSTMClassifier
from lstm.train_wm811k import collect_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/best.pt")
    p.add_argument("--img-size", type=int, default=52)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = args.ckpt or os.path.join(args.out_dir, "best.pt")

    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir)
    splits_file = os.path.join(args.out_dir, "splits.npz")
    test_idx = np.load(splits_file)["test"] if os.path.exists(splits_file) \
        else make_wm811k_splits(bits, seed=args.seed)[2]

    ds = WM811KClassificationDataset(wafer_maps, bits, test_idx, img_size=args.img_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = LSTMClassifier(img_size=args.img_size, hidden_size=args.hidden_size,
                           num_layers=args.num_layers, num_classes=8).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    criterion = torch.nn.BCEWithLogitsLoss()

    preds, targets, _ = collect_predictions(model, loader, criterion, device, args.cls_threshold)
    m = wafer_metrics(preds, targets, CLASS_NAMES)
    print(format_report(m, f"LSTM on WM-811K -- TEST (threshold {args.cls_threshold})"))
    with open(os.path.join(args.out_dir, "test_metrics_reeval.json"), "w") as f:
        json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
