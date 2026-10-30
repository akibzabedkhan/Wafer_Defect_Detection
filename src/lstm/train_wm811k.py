"""
Train the LSTM baseline on WM-811K (single-defect + None), report wafer-level
F1/accuracy in the same format as lightwmnet/train_wm811k.py.

Run from src/ :
    python -m lstm.train_wm811k
    python -m lstm.train_wm811k --epochs 50 --img-size 52
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from lstm.data.wm811k import (
    CLASS_NAMES, DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR,
    load_wm811k_arrays, make_wm811k_splits, build_train_sampler, WM811KClassificationDataset,
)
from lstm.metrics_wm811k import wafer_metrics, format_report
from lstm.model import LSTMClassifier


@torch.no_grad()
def collect_predictions(model, loader, criterion, device, threshold):
    model.eval()
    preds, targets, total, n = [], [], 0.0, 0
    for img, label in loader:
        img, label = img.to(device), label.to(device)
        logits = model(img)
        total += criterion(logits, label).item()
        n += 1
        preds.append((torch.sigmoid(logits) >= threshold).cpu().numpy().astype(np.uint8))
        targets.append(label.cpu().numpy().astype(np.uint8))
    return np.concatenate(preds), np.concatenate(targets), total / max(n, 1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH),
                   help="reuse the same cache another package already built, or let this build its own")
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--img-size", type=int, default=52, help="native resolution; no conv-stride constraint")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42, help="42 matches the other WM811K packages' test split")
    p.add_argument("--sampler", choices=["legacy", "sqrt", "balanced", "none"], default="legacy")
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir, args.rebuild_cache)
    tr_idx, va_idx, te_idx = make_wm811k_splits(bits, seed=args.seed)
    print(f"\nSplit -- train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)}")
    np.savez(os.path.join(args.out_dir, "splits.npz"), train=tr_idx, val=va_idx, test=te_idx)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = WM811KClassificationDataset(wafer_maps, bits, tr_idx, img_size=args.img_size)
    val_ds = WM811KClassificationDataset(wafer_maps, bits, va_idx, img_size=args.img_size)
    test_ds = WM811KClassificationDataset(wafer_maps, bits, te_idx, img_size=args.img_size)

    sampler, desc = build_train_sampler(bits[tr_idx], args.sampler, args.samples_per_epoch)
    print(f"[sampler] {desc}")
    if sampler is None:
        sampler = RandomSampler(train_ds, num_samples=args.samples_per_epoch or len(train_ds))

    kw = dict(num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kw)

    model = LSTMClassifier(img_size=args.img_size, hidden_size=args.hidden_size,
                           num_layers=args.num_layers, num_classes=8).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"LSTM params: {n_params / 1e6:.2f}M | device={device}")

    best_f1, history = -1.0, []
    best_path = os.path.join(args.out_dir, "best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            loss = criterion(model(img), label)
            loss.backward()
            optimizer.step()
            running += loss.item()

        train_loss = running / len(train_loader)
        vp, vt, val_loss = collect_predictions(model, val_loader, criterion, device, args.cls_threshold)
        scheduler.step(val_loss)
        vm = wafer_metrics(vp, vt, CLASS_NAMES)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_macro_f1_9": vm["macro_f1_9"], "val_accuracy": vm["accuracy"],
                        "val_balanced_acc": vm["balanced_accuracy"]})
        print(f"[lstm epoch {epoch:3d}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"| acc={100 * vm['accuracy']:.2f} bal-acc={100 * vm['balanced_accuracy']:.2f} "
              f"macroF1(9)={100 * vm['macro_f1_9']:.2f} ({time.time() - t0:.1f}s)")

        if vm["macro_f1_9"] > best_f1:
            best_f1 = vm["macro_f1_9"]
            torch.save(model.state_dict(), best_path)
            print(f"   checkpoint saved (val macro-F1 {100 * best_f1:.2f})")
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

    print("\nTraining complete. Evaluating best checkpoint on the held-out TEST split...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    tp, tt, _ = collect_predictions(model, test_loader, criterion, device, args.cls_threshold)
    tm = wafer_metrics(tp, tt, CLASS_NAMES)
    print(format_report(tm, "LSTM on WM-811K -- TEST"))
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(tm, f, indent=1)


if __name__ == "__main__":
    main()
