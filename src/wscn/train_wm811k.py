"""
Train WaferSegClassNet on WM-811K (single-defect + None), 9-way softmax,
and report wafer-level metrics with the SAME wafer_metrics() as LightWMNet.

Run from src/:
    python -m wscn.train_wm811k
    python -m wscn.train_wm811k --samples-per-epoch 30000 --pretrain-epochs 30 --finetune-epochs 15

Two-stage recipe identical to wscn.train (N-pair contrastive pretrain of the
encoder, then frozen-encoder fine-tuning with BCE-Dice + categorical CE), with
the WM-811K protocol of your LightWMNet run:
  * same cached arrays, same stratified split (test wafers identical),
    val carved from train only; checkpoint = best val macro-F1 (9 classes);
  * same sampler policies (default "legacy" = your make_weighted_sampler);
  * flip / rot90 augmentation on by default (--no-augment to disable).
The original WSCN uses plain shuffling and no augmentation; use
--sampler none --no-augment for that.

Compute note: ~170k wafers at 224x224 for 150 total epochs is a lot even for a
0.5 MB network. --samples-per-epoch and --img-size are the levers.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from wscn.data.wm811k import (
    DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, DEFAULT_OUT_DIR, NUM_CLASSES9, ID9_TO_BITS,
    load_wm811k_arrays, make_wm811k_splits, build_train_sampler, WSCNWaferArrayDataset,
)
from wscn.data.dataset import CLASS_NAMES
from wscn.losses import npairs_contrastive_loss, WSCNLoss
from wscn.metrics_wm811k import wafer_metrics, format_report
from wscn.model import ContrastiveModel, WSCN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--stage", choices=["all", "pretrain", "finetune"], default="all")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--resize", choices=["area", "nearest"], default="area")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pretrain-epochs", type=int, default=100)
    p.add_argument("--finetune-epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--plateau-patience", type=int, default=20)
    p.add_argument("--use-best-pretrain", action="store_true")
    p.add_argument("--sampler", choices=["legacy", "sqrt", "balanced", "none"], default="legacy")
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_loaders(args, wafer_maps, bits, splits):
    tr, va, te = splits
    mk = lambda idx, aug: WSCNWaferArrayDataset(wafer_maps, bits, idx, args.img_size, aug, args.resize)
    train_ds, val_ds, test_ds = mk(tr, not args.no_augment), mk(va, False), mk(te, False)

    sampler, desc = build_train_sampler(bits[tr], args.sampler, args.samples_per_epoch)
    print(f"[sampler] {desc}")
    if sampler is None:
        sampler = RandomSampler(train_ds, num_samples=args.samples_per_epoch or len(train_ds))
    kw = dict(num_workers=args.num_workers, pin_memory=args.device == "cuda",
              persistent_workers=args.num_workers > 0)
    return (DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw),
            DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw),
            DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kw))


def make_opt(params, args):
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.1, patience=args.plateau_patience, min_lr=1e-5)
    return opt, sched


@torch.no_grad()
def collect_predictions(model, loader, crit, device):
    """Returns (pred_bits, true_bits, mean total loss). Argmax of the 9-way
    output is mapped to the 8-bit vector (class 8 = None = all zeros)."""
    model.eval()
    preds, targets, total, n = [], [], 0.0, 0
    for img, mask, cid, bits in loader:
        img, mask, cid = img.to(device), mask.to(device), cid.to(device)
        seg, cls = model(img)
        loss, _ = crit(seg, cls, mask, cid)
        total += loss.item(); n += 1
        preds.append(ID9_TO_BITS[cls.argmax(1).cpu().numpy()].astype(np.uint8))
        targets.append(bits.numpy().astype(np.uint8))
    return np.concatenate(preds), np.concatenate(targets), total / max(n, 1)


def pretrain(args, train_loader, val_loader):
    model = ContrastiveModel().to(args.device)
    opt, sched = make_opt(model.parameters(), args)
    best = float("inf")
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train(); t0, run, nb = time.time(), 0.0, 0
        for img, _, cid, _ in train_loader:
            img, cid = img.to(args.device), cid.to(args.device)
            loss = npairs_contrastive_loss(model(img), cid, args.temperature)
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item(); nb += 1
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for img, _, cid, _ in val_loader:
                if len(cid) < 2:
                    continue
                img, cid = img.to(args.device), cid.to(args.device)
                vl += npairs_contrastive_loss(model(img), cid, args.temperature).item(); vn += 1
        vl /= max(vn, 1)
        sched.step(vl)
        print(f"[pretrain {epoch}/{args.pretrain_epochs}] loss={run/nb:.4f} val={vl:.4f} "
              f"lr={opt.param_groups[0]['lr']:.5f} ({time.time()-t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_contrastive.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last_contrastive.pt"))


def finetune(args, train_loader, val_loader):
    path = os.path.join(args.out_dir, "best_contrastive.pt" if args.use_best_pretrain else "last_contrastive.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run --stage pretrain first.")
    model = WSCN(num_classes=NUM_CLASSES9, freeze_encoder=True).to(args.device)
    model.load_encoder(torch.load(path, map_location=args.device))
    crit = WSCNLoss()
    opt, sched = make_opt([p for p in model.parameters() if p.requires_grad], args)
    best_f1, history = -1.0, []
    for epoch in range(1, args.finetune_epochs + 1):
        model.train(); t0 = time.time()
        run = {"seg": 0.0, "cls": 0.0, "total": 0.0}
        for img, mask, cid, _ in train_loader:
            img, mask, cid = img.to(args.device), mask.to(args.device), cid.to(args.device)
            seg, cls = model(img)
            loss, parts = crit(seg, cls, mask, cid)
            opt.zero_grad(); loss.backward(); opt.step()
            for k in run: run[k] += parts[k]
        nb = len(train_loader)
        vp, vt, vloss = collect_predictions(model, val_loader, crit, args.device)
        vm = wafer_metrics(vp, vt, CLASS_NAMES)
        sched.step(vloss)
        history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"],
                        "train": {k: v / nb for k, v in run.items()}, "val_loss": vloss,
                        "val_macro_f1_9": vm["macro_f1_9"], "val_accuracy": vm["accuracy"],
                        "val_balanced_acc": vm["balanced_accuracy"]})
        print(f"[finetune {epoch}/{args.finetune_epochs}] seg={run['seg']/nb:.4f} cls={run['cls']/nb:.4f} "
              f"| val loss={vloss:.4f} acc={100*vm['accuracy']:.2f} bal-acc={100*vm['balanced_accuracy']:.2f} "
              f"macroF1(9)={100*vm['macro_f1_9']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if vm["macro_f1_9"] > best_f1:
            best_f1 = vm["macro_f1_9"]
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            print(f"   checkpoint saved (val macro-F1 {100*best_f1:.2f})")
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    return model, crit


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

    if args.stage in ("all", "pretrain"):
        pretrain(args, train_loader, val_loader)
    if args.stage in ("all", "finetune"):
        finetune(args, train_loader, val_loader)
        print("\nTraining complete. Evaluating best checkpoint on the held-out TEST split...")
        model = WSCN(num_classes=NUM_CLASSES9).to(args.device)
        model.load_state_dict(torch.load(os.path.join(args.out_dir, "best.pt"), map_location=args.device))
        tp, tt, _ = collect_predictions(model, test_loader, WSCNLoss(), args.device)
        tm = wafer_metrics(tp, tt, CLASS_NAMES)
        print(format_report(tm, "WSCN on WM-811K -- TEST"))
        with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
            json.dump(tm, f, indent=1)


if __name__ == "__main__":
    main()
