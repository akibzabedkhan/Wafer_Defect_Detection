"""
Training script. Default hyperparameters follow Table 3 of the paper:
batch size 128, SGD, 100 epochs, Poly LR schedule, lr 0.01, momentum 0.9,
weight decay 0.0005.

Usage:
    python -m lightwmnet.train --npz-path /path/to/Wafer_Map_Datasets.npz \
        --img-size 256 --epochs 100 --batch-size 128 --out-dir runs/exp1

Note: batch_size=128 at img_size=256 is heavy on GPU memory; reduce
--batch-size if you hit OOM (the paper's own hardware was an RTX 4080Ti).
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lightwmnet.data.dataset import WM38KDataset, make_splits
from lightwmnet.models.lightwmnet import LightWMNet
from lightwmnet.losses import LightWMNetLoss
from lightwmnet.paths import DEFAULT_NPZ_PATH, DEFAULT_MASK_CACHE_PATH, DEFAULT_OUT_DIR


def poly_lr(optimizer, base_lr, iter_idx, max_iter, power=0.9):
    lr = base_lr * (1 - iter_idx / max_iter) ** power
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH),
                    help=f"Default: {DEFAULT_NPZ_PATH} (your datasets/MixedWM38.npz)")
    p.add_argument("--mask-cache-path", type=str, default=None,
                    help="Optional precomputed masks .npy from data/preprocess.py "
                         f"(e.g. {DEFAULT_MASK_CACHE_PATH})")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR),
                    help=f"Default: {DEFAULT_OUT_DIR} (your checkpoints/lightwmnet)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--min-area", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.npz_path):
        raise FileNotFoundError(
            f"Couldn't find the dataset at: {args.npz_path}\n"
            "Pass --npz-path explicitly, e.g.:\n"
            "  python -m lightwmnet.train --npz-path ../../datasets/MixedWM38.npz"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_idx, val_idx, test_idx = make_splits(args.npz_path, seed=args.seed)
    np.save(os.path.join(args.out_dir, "test_idx.npy"), test_idx)
    np.save(os.path.join(args.out_dir, "val_idx.npy"), val_idx)

    train_ds = WM38KDataset(args.npz_path, indices=train_idx, img_size=args.img_size,
                             mask_cache_path=args.mask_cache_path, min_area=args.min_area)
    val_ds = WM38KDataset(args.npz_path, indices=val_idx, img_size=args.img_size,
                           mask_cache_path=args.mask_cache_path, min_area=args.min_area)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = LightWMNet(num_defect_types=8, num_seg_classes=train_ds.num_seg_classes).to(args.device)
    criterion = LightWMNetLoss(num_seg_classes=train_ds.num_seg_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                 weight_decay=args.weight_decay)
    amp_enabled = args.amp and args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    max_iter = args.epochs * len(train_loader)
    it = 0
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = {"dice": 0.0, "cross": 0.0, "total": 0.0}
        for img, mask, label in train_loader:
            img, mask, label = img.to(args.device), mask.to(args.device), label.to(args.device)
            seg_target = torch.nn.functional.interpolate(
                mask.unsqueeze(1).float(), scale_factor=0.25, mode="nearest"
            ).squeeze(1).long()

            lr = poly_lr(optimizer, args.lr, it, max_iter)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                seg_logits, cls_logits = model(img)
                loss, parts = criterion(seg_logits, cls_logits, seg_target, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            for k in running:
                running[k] += parts[k]
            it += 1

        n_batches = len(train_loader)
        dt = time.time() - t0
        print(f"[epoch {epoch+1}/{args.epochs}] lr={lr:.5f} "
              f"dice={running['dice']/n_batches:.4f} cross={running['cross']/n_batches:.4f} "
              f"total={running['total']/n_batches:.4f} ({dt:.1f}s)")

        val_loss = evaluate_loss(model, val_loader, criterion, args.device, args.amp)
        print(f"  val_total={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device, amp):
    model.eval()
    total, n = 0.0, 0
    for img, mask, label in loader:
        img, mask, label = img.to(device), mask.to(device), label.to(device)
        seg_target = torch.nn.functional.interpolate(
            mask.unsqueeze(1).float(), scale_factor=0.25, mode="nearest"
        ).squeeze(1).long()
        with torch.amp.autocast("cuda", enabled=amp and device == "cuda"):
            seg_logits, cls_logits = model(img)
            loss, _ = criterion(seg_logits, cls_logits, seg_target, label)
        total += loss.item()
        n += 1
    return total / max(n, 1)


if __name__ == "__main__":
    main()
