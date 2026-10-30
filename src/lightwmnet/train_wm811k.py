"""
Train LightWMNet on WM-811K (single-defect + None), report wafer-level F1/accuracy.

Run from src/ (same as the WM38K scripts):
    python -m lightwmnet.train_wm811k
    python -m lightwmnet.train_wm811k --img-size 128 --epochs 30 --batch-size 128

Defaults follow Table 3 (SGD, poly LR, lr 0.01, momentum 0.9, wd 5e-4, 100 epochs,
batch 128, 256x256 input). Differences you should be aware of are flagged in
the argparse help.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from lightwmnet.data.preprocess import CLASS_NAMES, NUM_SEG_CLASSES
from lightwmnet.data.wm811k import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR,
    load_wm811k_arrays, make_wm811k_splits, build_train_sampler, WaferArrayDataset,
)
from lightwmnet.losses import LightWMNetLoss
from lightwmnet.metrics_wm811k import wafer_metrics, format_report
from lightwmnet.models.lightwmnet import LightWMNet


def poly_lr(optimizer, base_lr, it, max_iter, power=0.9):
    lr = base_lr * (1 - it / max_iter) ** power
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def prep_batch(img, mask, img_size, device):
    """Move to device, nearest-upsample native 52x52 -> img_size on the GPU, and
    build the 1/4-resolution segmentation target (same two-step nearest resize
    as train.py)."""
    img = img.to(device, non_blocking=True)
    mask = mask.to(device, non_blocking=True).float().unsqueeze(1)
    if img.shape[-1] != img_size:
        img = F.interpolate(img, size=(img_size, img_size), mode="nearest")
        mask = F.interpolate(mask, size=(img_size, img_size), mode="nearest")
    seg_target = F.interpolate(mask, size=(img_size // 4, img_size // 4), mode="nearest")
    return img, seg_target.squeeze(1).long()


@torch.no_grad()
def collect_predictions(model, loader, criterion, device, img_size, amp, threshold):
    model.eval()
    preds, targets, total, n = [], [], 0.0, 0
    for img, mask, bits in loader:
        img, seg_t = prep_batch(img, mask, img_size, device)
        bits_d = bits.to(device)
        with torch.amp.autocast(device.type, enabled=amp):
            seg_logits, cls_logits = model(img)
            loss, _ = criterion(seg_logits, cls_logits, seg_t, bits_d)
        total += loss.item()
        n += 1
        preds.append((torch.sigmoid(cls_logits.float()) >= threshold).cpu().numpy().astype(np.uint8))
        targets.append(bits.numpy().astype(np.uint8))
    return np.concatenate(preds), np.concatenate(targets), total / max(n, 1)


def build_loaders(args, wafer_maps, bits, splits):
    tr_idx, va_idx, te_idx = splits
    train_ds = WaferArrayDataset(wafer_maps, bits, tr_idx, augment=not args.no_augment, min_area=args.min_area)
    val_ds = WaferArrayDataset(wafer_maps, bits, va_idx, augment=False, min_area=args.min_area)
    test_ds = WaferArrayDataset(wafer_maps, bits, te_idx, augment=False, min_area=args.min_area)

    sampler, desc = build_train_sampler(bits[tr_idx], args.sampler, args.samples_per_epoch)
    print(f"[sampler] {desc}")
    if sampler is None:
        sampler = RandomSampler(train_ds, num_samples=args.samples_per_epoch or len(train_ds))

    kw = dict(num_workers=args.num_workers, pin_memory=True,
              persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR),
                   help="folder with SpatialWm811K.py / SpatialConfig.py (only needed to build the cache)")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--img-size", type=int, default=256,
                   help="paper uses 256. Use whatever you used for your WM38K LightWMNet run. "
                        "256 is ~24x the compute of native 52x52; 64/128 are far cheaper.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--num-workers", type=int, default=4,
                   help="mask generation runs in the workers; use 0 if Windows spawn is problematic")
    p.add_argument("--seed", type=int, default=42, help="42 matches getWM811KSegmentationLoaders' test split")
    p.add_argument("--sampler", choices=["legacy", "sqrt", "balanced", "none"], default="legacy",
                   help="legacy = same weights as your make_weighted_sampler (default, for parity "
                        "with your U-Net runs; ~66%% None per epoch)")
    p.add_argument("--samples-per-epoch", type=int, default=None,
                   help="default = len(train). Weighted sampling makes 'epoch' arbitrary, so lower "
                        "this (e.g. 30000) to cut wall-clock")
    p.add_argument("--dice-weight", type=float, default=1.0,
                   help="1.0 = paper's L = Dice + Cross. 0 = classification-only training")
    p.add_argument("--no-augment", action="store_true",
                   help="augmentation (flip/rot90) is ON by default to match your U-Net loaders; "
                        "the paper's WM38K setup doesn't describe any")
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--min-area", type=int, default=3)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    wafer_maps, bits = load_wm811k_arrays(args.cache_path, args.spatial_dir, args.rebuild_cache)
    splits = make_wm811k_splits(bits, seed=args.seed)
    print(f"\nSplit -- train {len(splits[0])} | val {len(splits[1])} | test {len(splits[2])}")
    np.savez(os.path.join(args.out_dir, "splits.npz"), train=splits[0], val=splits[1], test=splits[2])
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, val_loader, test_loader = build_loaders(args, wafer_maps, bits, splits)

    model = LightWMNet(num_defect_types=8, num_seg_classes=NUM_SEG_CLASSES).to(device)
    criterion = LightWMNetLoss(num_seg_classes=NUM_SEG_CLASSES, dice_weight=args.dice_weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | device={device} | amp={amp}")

    max_iter = args.epochs * len(train_loader)
    it, best_f1, history = 0, -1.0, []
    best_path = os.path.join(args.out_dir, "best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), {"dice": 0.0, "cross": 0.0, "total": 0.0}
        for img, mask, bits_b in train_loader:
            img, seg_t = prep_batch(img, mask, args.img_size, device)
            bits_d = bits_b.to(device, non_blocking=True)
            lr = poly_lr(optimizer, args.lr, it, max_iter)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp):
                seg_logits, cls_logits = model(img)
                loss, parts = criterion(seg_logits, cls_logits, seg_t, bits_d)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            for k in run:
                run[k] += parts[k]
            it += 1

        nb = len(train_loader)
        vp, vt, vloss = collect_predictions(model, val_loader, criterion, device,
                                            args.img_size, amp, args.cls_threshold)
        vm = wafer_metrics(vp, vt, CLASS_NAMES)
        history.append({"epoch": epoch, "lr": lr, "train": {k: v / nb for k, v in run.items()},
                        "val_loss": vloss, "val_macro_f1_9": vm["macro_f1_9"],
                        "val_accuracy": vm["accuracy"], "val_balanced_acc": vm["balanced_accuracy"]})
        print(f"[{epoch:3d}/{args.epochs}] lr={lr:.5f} dice={run['dice'] / nb:.4f} cross={run['cross'] / nb:.4f} "
              f"| val loss={vloss:.4f} acc={100 * vm['accuracy']:.2f} bal-acc={100 * vm['balanced_accuracy']:.2f} "
              f"macroF1(9)={100 * vm['macro_f1_9']:.2f} ({time.time() - t0:.0f}s)")

        if vm["macro_f1_9"] > best_f1:
            best_f1 = vm["macro_f1_9"]
            torch.save(model.state_dict(), best_path)
            print(f"   checkpoint saved (val macro-F1 {100 * best_f1:.2f})")
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

    print("\nTraining complete. Evaluating best checkpoint on the held-out TEST split...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    tp, tt, _ = collect_predictions(model, test_loader, criterion, device,
                                    args.img_size, amp, args.cls_threshold)
    tm = wafer_metrics(tp, tt, CLASS_NAMES)
    print(format_report(tm, "LightWMNet on WM-811K -- TEST"))
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(tm, f, indent=1)


if __name__ == "__main__":
    main()
