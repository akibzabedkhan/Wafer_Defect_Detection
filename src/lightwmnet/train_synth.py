"""
Train LightWMNet on the same data as the Spatial U-Net: WM38K + WM-811K
single-defect wafers, WM38K none wafers, and the synthetic two-defect wafers
from SpatialBenchmark.build_training_synthetic_pairs (see data/mixed_synth.py).

Run from src/ (same as the other LightWMNet scripts):
    python -m lightwmnet.train_synth
    python -m lightwmnet.train_synth --epochs 5        # quick sanity run

Defaults: Table 3 optimiser (SGD, poly LR, lr 0.01, momentum 0.9, wd 5e-4,
100 epochs, batch 128) at the 128x128 input of your WM-811K LightWMNet run.
No Stage 0 none-wafer pretraining -- that's part of the Spatial method, not
the paper's. Best checkpoint = lowest val loss, like SpatialTrain.

The final singles TEST evaluation prints two reports: the WM-811K-style
wafer report (test_metrics.json) and the same pixel + wafer report
SpatialTrain prints, same formulas and print_metrics (test_metrics_spatial.json).

Afterwards run evaluate_synth for the holdout / synthetic / real-mixed reports.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from lightwmnet.data.preprocess import CLASS_NAMES, NUM_SEG_CLASSES
from lightwmnet.data.wm811k import DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR
from lightwmnet.data.mixed_synth import DEFAULT_OUT_DIR, build_mixed_pools, MixedPoolDataset, spatial_context
from lightwmnet.evaluate_synth import spatial_test_metrics, print_metrics
from lightwmnet.losses import LightWMNetLoss
from lightwmnet.metrics_wm811k import wafer_metrics, format_report
from lightwmnet.models.lightwmnet import LightWMNet
from lightwmnet.paths import DEFAULT_NPZ_PATH
from lightwmnet.train_wm811k import poly_lr, prep_batch, collect_predictions


def legacy_sampler(train_bits, num_samples=None):
    """Same weights as SpatialDataload.weighted_sampler (and wm811k's "legacy"
    mode): each wafer gets 1/count of its rarest active class, none wafers get
    the smallest class weight. build_train_sampler can't be reused because its
    epoch-mix printout assumes one class per wafer."""
    cw = 1.0 / train_bits.sum(axis=0).clip(min=1)
    active = train_bits.astype(bool)
    w = np.where(active.any(axis=1), (active * cw).max(axis=1), cw.min())
    n_active = active.sum(axis=1)
    print(f"[sampler] legacy: expected epoch mix -> none={100 * w[n_active == 0].sum() / w.sum():.1f}% "
          f"single={100 * w[n_active == 1].sum() / w.sum():.1f}% "
          f"synthetic mixed={100 * w[n_active >= 2].sum() / w.sum():.1f}%")
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                 num_samples=num_samples or len(w), replacement=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", default=str(DEFAULT_NPZ_PATH))
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR),
                   help="folder with the Spatial*.py files")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--img-size", type=int, default=128,
                   help="128 matches your WM-811K LightWMNet run; the paper uses 256")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42, help="42 matches getWM38KLoaders' split")
    p.add_argument("--pairs-per-combo", type=int, default=100,
                   help="100 matches getWM38KLoaders (15 combos -> 1,500 synthetic wafers)")
    p.add_argument("--synth-from-train-only", action="store_true",
                   help="build synthetic wafers from the train slice only (Spatial uses all "
                        "non-holdout WM38K singles, which overlaps val/test)")
    p.add_argument("--samples-per-epoch", type=int, default=None,
                   help="default = len(train), like SpatialDataload.weighted_sampler")
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--min-area", type=int, default=3)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    pools = build_mixed_pools(args.npz_path, args.cache_path, args.spatial_dir, seed=args.seed,
                              pairs_per_combo=args.pairs_per_combo,
                              synth_from_train_only=args.synth_from_train_only)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = MixedPoolDataset(*pools["train"], augment=not args.no_augment, min_area=args.min_area)
    val_ds = MixedPoolDataset(*pools["val"], min_area=args.min_area)
    test_ds = MixedPoolDataset(*pools["test"], min_area=args.min_area)

    sampler = legacy_sampler(pools["train"][1], args.samples_per_epoch)
    kw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kw)

    model = LightWMNet(num_defect_types=8, num_seg_classes=NUM_SEG_CLASSES).to(device)
    criterion = LightWMNetLoss(num_seg_classes=NUM_SEG_CLASSES, dice_weight=args.dice_weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | device={device} | amp={amp}")

    max_iter = args.epochs * len(train_loader)
    it, best_val, history = 0, float("inf"), []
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
                        "val_loss": vloss, "val_macro_f1_bitwise8": vm["macro_f1_bitwise8"],
                        "val_accuracy": vm["accuracy"]})
        print(f"[{epoch:3d}/{args.epochs}] lr={lr:.5f} dice={run['dice'] / nb:.4f} cross={run['cross'] / nb:.4f} "
              f"| val loss={vloss:.4f} acc={100 * vm['accuracy']:.2f} "
              f"macroF1(8)={100 * vm['macro_f1_bitwise8']:.2f} ({time.time() - t0:.0f}s)")

        if vloss < best_val:
            best_val = vloss
            torch.save(model.state_dict(), best_path)
            print(f"   checkpoint saved (val loss {best_val:.4f})")
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

    print("\nTraining complete. Evaluating best checkpoint on the combined singles TEST split...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    tp, tt, _ = collect_predictions(model, test_loader, criterion, device,
                                    args.img_size, amp, args.cls_threshold)
    tm = wafer_metrics(tp, tt, CLASS_NAMES)
    print(format_report(tm, "LightWMNet (synthetic-mixed training) -- singles TEST"))
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(tm, f, indent=1)

    # Same pixel + wafer report SpatialTrain prints for its final test evaluation
    with spatial_context(args.spatial_dir):
        sm = spatial_test_metrics(model, *pools["test"], args, device, amp)
        print_metrics(sm, split_name="Test")
    with open(os.path.join(args.out_dir, "test_metrics_spatial.json"), "w") as f:
        json.dump(sm, f, indent=1, default=float)
    print("\nNext: python -m lightwmnet.evaluate_synth")


if __name__ == "__main__":
    main()
