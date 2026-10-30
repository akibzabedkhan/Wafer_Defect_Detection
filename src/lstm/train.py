"""
Training script for the LSTM classification baseline (Table 9).

Fully standalone -- does not import anything from the lightwmnet or gru
packages. Classification-only (BCE loss on the 8-bit multi-label vector).

Uses the SAME `make_splits(seed=42)` logic as lightwmnet/gru, so this
automatically gets the identical train/val/test split as those runs --
important for a fair, apples-to-apples comparison.

Usage:
    python -m lstm.train
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lstm.data.dataset import WM38KClassificationDataset, make_splits
from lstm.model import LSTMClassifier
from lstm.paths import DEFAULT_NPZ_PATH, DEFAULT_OUT_DIR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH),
                    help=f"Default: {DEFAULT_NPZ_PATH} (your datasets/MixedWM38.npz)")
    p.add_argument("--img-size", type=int, default=52,
                    help="Native WM38K resolution by default -- no conv striding "
                         "constraints here, so no need to upsample.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50,
                    help="No architectural spec given in the paper for this baseline; "
                         "50 is a reasonable default, tune based on val loss.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR),
                    help=f"Default: {DEFAULT_OUT_DIR} (your checkpoints/lstm)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.npz_path):
        raise FileNotFoundError(
            f"Couldn't find the dataset at: {args.npz_path}\n"
            "Pass --npz-path explicitly, e.g.:\n"
            "  python -m lstm.train --npz-path ../../datasets/MixedWM38.npz"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_idx, val_idx, test_idx = make_splits(args.npz_path, seed=args.seed)
    np.save(os.path.join(args.out_dir, "test_idx.npy"), test_idx)
    np.save(os.path.join(args.out_dir, "val_idx.npy"), val_idx)

    train_ds = WM38KClassificationDataset(args.npz_path, indices=train_idx, img_size=args.img_size)
    val_ds = WM38KClassificationDataset(args.npz_path, indices=val_idx, img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = LSTMClassifier(img_size=args.img_size, hidden_size=args.hidden_size,
                            num_layers=args.num_layers).to(args.device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        for img, label in train_loader:
            img, label = img.to(args.device), label.to(args.device)
            optimizer.zero_grad()
            logits = model(img)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            running += loss.item()

        train_loss = running / len(train_loader)
        val_loss = evaluate_loss(model, val_loader, criterion, args.device)
        scheduler.step(val_loss)
        dt = time.time() - t0
        print(f"[lstm epoch {epoch+1}/{args.epochs}] "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} ({dt:.1f}s)")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    for img, label in loader:
        img, label = img.to(device), label.to(device)
        logits = model(img)
        loss = criterion(logits, label)
        total += loss.item()
        n += 1
    return total / max(n, 1)


if __name__ == "__main__":
    main()
