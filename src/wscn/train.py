"""
Two-stage WSCN training, following the official train_model.py:

  Stage 1 (pretrain): N-pair contrastive loss (T=0.05) on the encoder +
      projection head, Adam 1e-3, 100 epochs.
  Stage 2 (finetune): encoder FROZEN, decoder + classifier trained with
      BCE-Dice (segmentation) + categorical cross-entropy (38-way), Adam 1e-3,
      EPOCHS//2 = 50 epochs.
  ReduceLROnPlateau(monitor=val_loss, factor=0.1, patience=20, min_lr=1e-5)
  in both stages. Batch size 32, 224x224 input, drop_last (as Keras Sequence).

Differences from the original: seed-42 8:1:1 split shared with the other
baselines; the best checkpoint is picked on the VAL split (original used the
test split for validation). By default stage 2 starts from the encoder as it
was at the END of pretraining (the original keeps training the in-memory
encoder, not the best checkpoint); pass --use-best-pretrain to load the best
contrastive checkpoint instead.

Usage:
    python -m wscn.train --npz-path ../../datasets/MixedWM38.npz
    python -m wscn.train --stage finetune        # reuse existing pretrain
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from wscn.data.dataset import WSCNDataset, make_splits
from wscn.model import ContrastiveModel, WSCN
from wscn.losses import npairs_contrastive_loss, WSCNLoss
from wscn.paths import DEFAULT_NPZ_PATH, DEFAULT_OUT_DIR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--stage", choices=["all", "pretrain", "finetune"], default="all")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--resize", choices=["area", "nearest"], default="area",
                   help="area = cv2.INTER_AREA like the original make_dataset.py")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pretrain-epochs", type=int, default=100)
    p.add_argument("--finetune-epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--plateau-patience", type=int, default=20)
    p.add_argument("--use-best-pretrain", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def make_loaders(args):
    tr, va, te = make_splits(args.npz_path, seed=args.seed)
    np.save(os.path.join(args.out_dir, "test_idx.npy"), te)
    np.save(os.path.join(args.out_dir, "val_idx.npy"), va)
    mk = lambda idx: WSCNDataset(args.npz_path, indices=idx, img_size=args.img_size, resize=args.resize)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
              pin_memory=args.device == "cuda", persistent_workers=args.num_workers > 0)
    return (DataLoader(mk(tr), shuffle=True, drop_last=True, **kw),
            DataLoader(mk(va), shuffle=False, drop_last=True, **kw))


def make_opt(params, args):
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.1, patience=args.plateau_patience, min_lr=1e-5)
    return opt, sched


def pretrain(args, train_loader, val_loader):
    model = ContrastiveModel().to(args.device)
    opt, sched = make_opt(model.parameters(), args)
    best = float("inf")
    for epoch in range(args.pretrain_epochs):
        model.train(); t0 = time.time(); run = 0.0
        for img, _, cid, _ in train_loader:
            img, cid = img.to(args.device), cid.to(args.device)
            loss = npairs_contrastive_loss(model(img), cid, args.temperature)
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item()
        model.eval(); vl = 0.0
        with torch.no_grad():
            for img, _, cid, _ in val_loader:
                img, cid = img.to(args.device), cid.to(args.device)
                vl += npairs_contrastive_loss(model(img), cid, args.temperature).item()
        vl /= max(len(val_loader), 1)
        sched.step(vl)
        print(f"[pretrain {epoch+1}/{args.pretrain_epochs}] loss={run/len(train_loader):.4f} "
              f"val={vl:.4f} lr={opt.param_groups[0]['lr']:.5f} ({time.time()-t0:.1f}s)", flush=True)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_contrastive.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last_contrastive.pt"))


def finetune(args, train_loader, val_loader):
    name = "best_contrastive.pt" if args.use_best_pretrain else "last_contrastive.pt"
    path = os.path.join(args.out_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run --stage pretrain first.")
    model = WSCN(freeze_encoder=True).to(args.device)
    model.load_encoder(torch.load(path, map_location=args.device))
    crit = WSCNLoss()
    opt, sched = make_opt([p for p in model.parameters() if p.requires_grad], args)
    best = float("inf")
    for epoch in range(args.finetune_epochs):
        model.train(); t0 = time.time()
        run = {"seg": 0.0, "cls": 0.0, "total": 0.0}
        for img, mask, cid, _ in train_loader:
            img, mask, cid = img.to(args.device), mask.to(args.device), cid.to(args.device)
            seg, cls = model(img)
            loss, parts = crit(seg, cls, mask, cid)
            opt.zero_grad(); loss.backward(); opt.step()
            for k in run: run[k] += parts[k]
        model.eval(); vl, acc, n = 0.0, 0, 0
        with torch.no_grad():
            for img, mask, cid, _ in val_loader:
                img, mask, cid = img.to(args.device), mask.to(args.device), cid.to(args.device)
                seg, cls = model(img)
                loss, _ = crit(seg, cls, mask, cid)
                vl += loss.item(); acc += (cls.argmax(1) == cid).sum().item(); n += len(cid)
        vl /= max(len(val_loader), 1)
        sched.step(vl)
        nb = len(train_loader)
        print(f"[finetune {epoch+1}/{args.finetune_epochs}] seg={run['seg']/nb:.4f} cls={run['cls']/nb:.4f} "
              f"val_total={vl:.4f} val_cls_acc={acc/max(n,1):.4f} lr={opt.param_groups[0]['lr']:.5f} "
              f"({time.time()-t0:.1f}s)", flush=True)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))


def main():
    args = parse_args()
    if not os.path.exists(args.npz_path):
        raise FileNotFoundError(f"Couldn't find the dataset at: {args.npz_path}\n"
                                "Pass --npz-path explicitly.")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    train_loader, val_loader = make_loaders(args)
    if args.stage in ("all", "pretrain"):
        pretrain(args, train_loader, val_loader)
    if args.stage in ("all", "finetune"):
        finetune(args, train_loader, val_loader)


if __name__ == "__main__":
    main()
