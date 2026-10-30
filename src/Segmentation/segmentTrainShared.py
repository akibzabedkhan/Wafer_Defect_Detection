"""
Train + evaluate the 38K segmentation U-Net on the SHARED 8:1:1 split.

Run from the PROJECT ROOT (so datasets/MixedWM38.npz resolves), e.g.
    python <folder>/segmentTrainShared.py
    python <folder>/segmentTrainShared.py --epochs 3          # quick test
    python <folder>/segmentTrainShared.py --eval-only         # re-score saved checkpoint

What changes vs segmentTrain.trainSegModel (model, loss, optimiser, LR schedule,
mixed precision, augmentation and weighted sampler are all unchanged):
  * data: seed-42 8:1:1 split identical to LightWMNet/WSCN/LSTM/GRU;
  * the best checkpoint, ReduceLROnPlateau and early stopping are driven by the
    VAL split's loss; the TEST split is touched exactly once, at the end;
  * saves to checkpoints/segment_shared/ (does NOT overwrite best_seg_model.pt);
  * report adds per-combination accuracy and the Normal-included Avg-WDP1.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from segmentConfig import (SEG_LEARNING_RATE, SEG_EPOCHS, PATIENCE, MIXED_PRECISION,
                           CHECKPOINT_DIR, WM38_CLASS_NAMES, Dropout_amount, device)
from segmentModel import buildSegModel
from segmentTrain import train_one_epoch, evaluate, masked_bce_loss
from segmentDataloadShared import getSharedSegmentationLoaders
from segmentMetricsShared import per_combination_metrics, format_combo_report

OUT_DIR = os.path.join(CHECKPOINT_DIR, "segment_shared")
DEFAULT_REFERENCE_TEST_IDX = os.path.join(CHECKPOINT_DIR, "lightwmnet", "test_idx.npy")


@torch.no_grad()
def collect(model, loader, criterion):
    """Val/test pass: mean masked-BCE loss + wafer-level predictions.
    Wafer rule is identical to segmentTrain.evaluate: positive for class c if any
    pixel's sigmoid > 0.5."""
    model.eval()
    total, preds_all, targets_all = 0.0, [], []
    for images, masks, labels in loader:
        images = images.to(device)
        logits = model(images)
        total += masked_bce_loss(criterion, logits, masks).item()
        preds = (torch.sigmoid(logits) > 0.5).float()
        preds_all.append((preds.amax(dim=(2, 3)) > 0.5).cpu().numpy())
        targets_all.append(labels[:, :8].numpy())
    return total / len(loader), np.vstack(preds_all).astype(int), np.vstack(targets_all).astype(int)


def wafer_summary(preds, targets):
    return {
        "exact_match": float((preds == targets).all(axis=1).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=SEG_EPOCHS)
    p.add_argument("--lr", type=float, default=SEG_LEARNING_RATE)
    p.add_argument("--dropout", type=float, default=Dropout_amount)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--reference-test-idx", default=DEFAULT_REFERENCE_TEST_IDX,
                   help="another model's test_idx.npy to verify the split against")
    p.add_argument("--eval-only", action="store_true", help="skip training, score <out-dir>/best.pt")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    train_loader, val_loader, test_loader, i_tr, i_va, i_te = getSharedSegmentationLoaders(
        seed=args.seed, reference_test_idx=args.reference_test_idx)
    np.savez(os.path.join(args.out_dir, "splits.npz"), train=i_tr, val=i_va, test=i_te)
    np.save(os.path.join(args.out_dir, "test_idx.npy"), i_te)

    model, criterion, optimizer = buildSegModel(lr=args.lr, dropout=args.dropout)
    ckpt = os.path.join(args.out_dir, "best.pt")

    if not args.eval_only:
        scaler = torch.amp.GradScaler("cuda", enabled=MIXED_PRECISION)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        best_val, patience_count, history = float("inf"), 0, []

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
            val_loss, vp, vt = collect(model, val_loader, criterion)
            scheduler.step(val_loss)
            ws = wafer_summary(vp, vt)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **ws,
                            "lr": optimizer.param_groups[0]["lr"]})
            print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Val Exact Match: {ws['exact_match']:.4f} | Val Macro F1: {ws['macro_f1']:.4f} | "
                  f"lr {optimizer.param_groups[0]['lr']:.2e} | {time.time()-t0:.0f}s", flush=True)

            if val_loss < best_val:
                best_val, patience_count = val_loss, 0
                torch.save(model.state_dict(), ckpt)
                print(f"  ✓ Checkpoint saved (val_loss={best_val:.4f})")
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f"Early stopping at epoch {epoch}.")
                    break
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=1)
        print("\nTraining complete.")

    # ── Final: best checkpoint, scored ONCE on the held-out TEST split ───────
    model.load_state_dict(torch.load(ckpt, map_location=device))
    print("\n================ TEST (held-out, shared split) ================")
    # Original pixel-level + wafer-level report (unchanged code path).
    _, pix = evaluate(model, test_loader, criterion)

    _, tp_, tt_ = collect(model, test_loader, criterion)
    combo_metrics, group_avg = per_combination_metrics(tp_, tt_, WM38_CLASS_NAMES[:8])
    print(format_combo_report(combo_metrics, group_avg,
                              f"Segmentation U-Net on MixedWM38 -- TEST (n={len(tt_)})"))

    out = {
        "n_test": int(len(tt_)), "wafer": wafer_summary(tp_, tt_),
        "pixel": {"mIoU_unweighted": pix["unweighted_miou"], "mIoU_weighted": pix["weighted_miou"],
                  "pixel_acc": pix["pixel_acc"]},
        "group_avg": group_avg, "combo_metrics": combo_metrics,
    }
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    import csv
    with open(os.path.join(args.out_dir, "test_per_combination.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["combination", "support", "accuracy", "precision", "recall", "f1"])
        for k, m in combo_metrics.items():
            w.writerow([k, m["support"], m["accuracy"] * 100, m["precision"] * 100,
                        m["recall"] * 100, m["f1"] * 100])
    print(f"\nSaved results to {args.out_dir}")


if __name__ == "__main__":
    main()
