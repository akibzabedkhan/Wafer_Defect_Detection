"""
Re-evaluate a trained 5-layer CNN WM-811K checkpoint on the held-out test split
with the same wafer_metrics / report as LightWMNet and WSCN.

Run from the PROJECT ROOT:
    python -m src.cnn.eval_cnn_wm811k
    python -m src.cnn.eval_cnn_wm811k --decode argmax
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.cnn.config import device
from src.cnn.model import buildModel
from src.cnn.wm811k_cnn_data import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR, CLASS_NAMES,
    load_wm811k_arrays, make_wm811k_splits, CNNWaferDataset,
)
from src.cnn.wm811k_metrics import wafer_metrics, format_report
from src.cnn.train_cnn_wm811k import collect


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/best.pt")
    p.add_argument("--decode", choices=["threshold", "argmax"], default="threshold")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ckpt = args.ckpt or os.path.join(args.out_dir, "best.pt")
    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir)
    splits_file = os.path.join(args.out_dir, "splits.npz")
    test_idx = np.load(splits_file)["test"] if os.path.exists(splits_file) \
        else make_wm811k_splits(bits, seed=args.seed)[2]

    loader = DataLoader(CNNWaferDataset(wafer_maps, bits, test_idx),
                        batch_size=args.batch_size, shuffle=False)
    model, criterion, _ = buildModel()
    model.load_state_dict(torch.load(ckpt, map_location=device))

    preds, targets, _ = collect(model, loader, criterion, args.decode)
    m = wafer_metrics(preds, targets, CLASS_NAMES)
    print(format_report(m, f"5-layer CNN on WM-811K -- TEST (decode={args.decode})"))
    with open(os.path.join(args.out_dir, f"test_metrics_reeval_{args.decode}.json"), "w") as f:
        json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
