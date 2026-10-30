"""
Re-evaluate a trained WSCN WM-811K checkpoint on the held-out test split,
using the same wafer_metrics / report as evaluate_wm811k for LightWMNet.

    python -m wscn.evaluate_wm811k
    python -m wscn.evaluate_wm811k --img-size 128      # must match training
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from wscn.data.dataset import CLASS_NAMES
from wscn.data.wm811k import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR, NUM_CLASSES9,
    load_wm811k_arrays, make_wm811k_splits, WSCNWaferArrayDataset,
)
from wscn.losses import WSCNLoss
from wscn.metrics_wm811k import wafer_metrics, format_report
from wscn.model import WSCN
from wscn.train_wm811k import collect_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/best.pt")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--resize", choices=["area", "nearest"], default="area")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = args.ckpt or os.path.join(args.out_dir, "best.pt")
    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir)
    splits_file = os.path.join(args.out_dir, "splits.npz")
    test_idx = np.load(splits_file)["test"] if os.path.exists(splits_file) \
        else make_wm811k_splits(bits, seed=args.seed)[2]

    ds = WSCNWaferArrayDataset(wafer_maps, bits, test_idx, args.img_size, False, args.resize)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = WSCN(num_classes=NUM_CLASSES9).to(args.device)
    model.load_state_dict(torch.load(ckpt, map_location=args.device))
    preds, targets, _ = collect_predictions(model, loader, WSCNLoss(), args.device)
    m = wafer_metrics(preds, targets, CLASS_NAMES)
    print(format_report(m, "WSCN on WM-811K -- TEST"))
    with open(os.path.join(args.out_dir, "test_metrics_reeval.json"), "w") as f:
        json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
