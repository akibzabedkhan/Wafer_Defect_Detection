"""
Train the 5-layer SimpleCNN on WM-811K (8 single defects + None) and report
wafer-level metrics with the SAME wafer_metrics() used for LightWMNet / WSCN.

Run from the PROJECT ROOT (same as train_cnn.py):
    python -m src.cnn.train_cnn_wm811k
    python -m src.cnn.train_cnn_wm811k --epochs 20 --samples-per-epoch 30000

Protocol (mirrors your LightWMNet WM-811K run, so the TEST wafers are identical):
  * cached arrays datasets/wm811k_singles_52.npz, stratified 80/20 split with
    val carved from train only; checkpoint = best val macro-F1 (9 classes);
  * default "legacy" weighted sampler (your make_weighted_sampler);
  * flip / rot90 augmentation on by default (--no-augment to disable).
Model, loss (BCEWithLogits on 9 outputs), lr and dropout come from src/model.py
and src/config.py unchanged.

Prediction decoding (--decode):
  threshold (default) : sigmoid(first 8 outputs) >= 0.5, same as eval_table9.py.
                        Several bits -> "multi" (counted wrong); none -> "None".
  argmax              : argmax over all 9 outputs (single-label decoding).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.cnn.config import device, CNN_EPOCHS, CNN_LEARNING_RATE, CNN_DROPOUT
from src.cnn.model import buildModel
from src.cnn.wm811k_cnn_data import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR, CLASS_NAMES, ID9_TO_BITS,
    load_wm811k_arrays, make_wm811k_splits, build_train_sampler, CNNWaferDataset,
)
from src.cnn.wm811k_metrics import wafer_metrics, format_report


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    p.add_argument("--lr", type=float, default=CNN_LEARNING_RATE)
    p.add_argument("--dropout", type=float, default=CNN_DROPOUT)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--sampler", choices=["legacy", "sqrt", "balanced", "none"], default="legacy")
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--decode", choices=["threshold", "argmax"], default="threshold")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def decode_bits(logits, mode):
    """logits (B,9) -> (B,8) uint8 predicted bit vectors."""
    prob = torch.sigmoid(logits).detach().cpu().numpy()
    if mode == "argmax":
        return ID9_TO_BITS[prob.argmax(axis=1)].astype(np.uint8)
    return (prob[:, :8] >= 0.5).astype(np.uint8)


@torch.no_grad()
def collect(model, loader, criterion, decode_mode):
    """Returns (pred_bits, true_bits, mean loss)."""
    model.eval()
    preds, trues, total, n = [], [], 0.0, 0
    for img, tgt9, bits in loader:
        out = model(img.to(device))
        total += criterion(out, tgt9.to(device)).item(); n += 1
        preds.append(decode_bits(out, decode_mode))
        trues.append(bits.numpy().astype(np.uint8))
    return np.concatenate(preds), np.concatenate(trues), total / max(n, 1)


def build_loaders(args, wafer_maps, bits, splits):
    tr, va, te = splits
    train_ds = CNNWaferDataset(wafer_maps, bits, tr, augment=not args.no_augment)
    val_ds = CNNWaferDataset(wafer_maps, bits, va)
    test_ds = CNNWaferDataset(wafer_maps, bits, te)

    sampler, desc = build_train_sampler(bits[tr], args.sampler, args.samples_per_epoch)
    print(f"[sampler] {desc}")
    if sampler is None:
        sampler = RandomSampler(train_ds, num_samples=args.samples_per_epoch or len(train_ds))
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda",
              persistent_workers=args.num_workers > 0)
    return (DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, **kw),
            DataLoader(val_ds, batch_size=256, shuffle=False, **kw),
            DataLoader(test_ds, batch_size=256, shuffle=False, **kw))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir, args.rebuild_cache)
    splits = make_wm811k_splits(bits, seed=args.seed)
    print(f"\nSplit -- train {len(splits[0])} | val {len(splits[1])} | test {len(splits[2])}")
    np.savez(os.path.join(args.out_dir, "splits.npz"), train=splits[0], val=splits[1], test=splits[2])
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, val_loader, test_loader = build_loaders(args, wafer_maps, bits, splits)
    model, criterion, optimizer = buildModel(dropout=args.dropout, learning_rate=args.lr)
    ckpt = os.path.join(args.out_dir, "best.pt")

    best_f1, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); t0, run, nb = time.time(), 0.0, 0
        for img, tgt9, _ in train_loader:
            out = model(img.to(device))
            loss = criterion(out, tgt9.to(device))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            run += loss.item(); nb += 1

        vp, vt, vloss = collect(model, val_loader, criterion, args.decode)
        vm = wafer_metrics(vp, vt, CLASS_NAMES)
        history.append({"epoch": epoch, "train_loss": run / nb, "val_loss": vloss,
                        "val_macro_f1_9": vm["macro_f1_9"], "val_accuracy": vm["accuracy"],
                        "val_balanced_acc": vm["balanced_accuracy"]})
        print(f"Epoch [{epoch:>3}/{args.epochs}] train loss={run/nb:.4f} | val loss={vloss:.4f} "
              f"acc={100*vm['accuracy']:.2f} bal-acc={100*vm['balanced_accuracy']:.2f} "
              f"macroF1(9)={100*vm['macro_f1_9']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if vm["macro_f1_9"] > best_f1:
            best_f1 = vm["macro_f1_9"]
            torch.save(model.state_dict(), ckpt)
            print(f"   checkpoint saved (val macro-F1 {100*best_f1:.2f})")
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

    print("\nTraining complete. Evaluating best checkpoint on the held-out TEST split...")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    tp, tt, _ = collect(model, test_loader, criterion, args.decode)
    tm = wafer_metrics(tp, tt, CLASS_NAMES)
    print(format_report(tm, f"5-layer CNN on WM-811K -- TEST (decode={args.decode})"))
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(tm, f, indent=1)


if __name__ == "__main__":
    main()
