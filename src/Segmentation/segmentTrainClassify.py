import torch
import os
import sys
import numpy as np
from sklearn.metrics import f1_score, classification_report
from torch.amp import autocast

sys.path.append(os.path.dirname(__file__))

from segmentConfig import (
    SEG_LEARNING_RATE,
    device,
    SEG_EPOCHS,
    SEG_LOSS_IGNORE_IDX,
    PATIENCE,
    MIXED_PRECISION,
    CHECKPOINT_DIR,
    WM38_CLASS_NAMES,
    Dropout_amount,
)
from segmentModelClassify import buildSegClassModel
from segmentDataload import getSegmentationLoaders

# Reuse as-is from segmentTrain.py — NOTE: FIXED_COMBOS currently has an
# index bug (uses 5 for Scratch instead of 6, colliding with Near-full).
# That's a separate fix; not touched here since it lives in segmentTrain.py.
from segmentTrain import FIXED_COMBOS, masked_bce_loss, compute_per_combination_metrics


# ─────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, seg_criterion, class_criterion, optimizer, scaler, class_loss_weight=1.0):
    model.train()
    total_loss = 0.0

    for images, masks, labels in loader:
        images = images.to(device)
        labels8 = labels[:, :8].to(device)

        optimizer.zero_grad()

        if MIXED_PRECISION:
            with autocast(device_type='cuda'):
                seg_logits, class_logits = model(images)
                seg_loss = masked_bce_loss(seg_criterion, seg_logits, masks)
                class_loss = class_criterion(class_logits, labels8)
                loss = seg_loss + class_loss_weight * class_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            seg_logits, class_logits = model(images)
            seg_loss = masked_bce_loss(seg_criterion, seg_logits, masks)
            class_loss = class_criterion(class_logits, labels8)
            loss = seg_loss + class_loss_weight * class_loss
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, seg_criterion, class_criterion, class_loss_weight=1.0):
    """
    Pixel-level metrics: unchanged, still computed from the segmentation head.
    Wafer-level combo metrics: now read directly from the classification
    head's own sigmoid output, not reconstructed from per-pixel predictions.
    """
    model.eval()
    total_loss = 0.0

    all_iou = {name: [] for name in WM38_CLASS_NAMES[:8]}
    all_tp = np.zeros(8)
    all_fp = np.zeros(8)
    all_fn = np.zeros(8)
    all_correct = 0
    all_valid = 0

    wafer_preds = []
    wafer_targets = []

    with torch.no_grad():
        for images, masks, labels in loader:
            images = images.to(device)
            labels8 = labels[:, :8].to(device)

            seg_logits, class_logits = model(images)

            seg_loss = masked_bce_loss(seg_criterion, seg_logits, masks)
            class_loss = class_criterion(class_logits, labels8)
            loss = seg_loss + class_loss_weight * class_loss
            total_loss += loss.item()

            # ── Pixel-level metrics (segmentation head, unchanged) ──
            targets = masks.permute(0, 3, 1, 2).to(device)
            valid = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True).expand_as(targets)
            targets = targets.clamp(0.0, 1.0)
            preds = (torch.sigmoid(seg_logits) > 0.5).float()

            for c, name in enumerate(WM38_CLASS_NAMES[:8]):
                p = preds[:, c][valid[:, c]]
                t = targets[:, c][valid[:, c]]
                intersection = (p * t).sum().item()
                union = (p + t).clamp(0, 1).sum().item()
                if union > 0:
                    all_iou[name].append(intersection / union)
                all_tp[c] += (p * t).sum().item()
                all_fp[c] += (p * (1 - t)).sum().item()
                all_fn[c] += ((1 - p) * t).sum().item()

            valid_mask = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1)
            pred_any = (preds == targets).all(dim=1)
            all_correct += (pred_any & valid_mask).sum().item()
            all_valid += valid_mask.sum().item()

            # ── Wafer-level combo prediction — from classification head ──
            wafer_pred = (torch.sigmoid(class_logits) > 0.5).cpu().numpy()   # [B, 8]
            wafer_target = labels[:, :8].numpy()                             # [B, 8]
            wafer_preds.append(wafer_pred)
            wafer_targets.append(wafer_target)

    # ── Aggregate pixel metrics ──────────────────────────────────
    mean_iou = {name: float(np.mean(vals)) if vals else float('nan') for name, vals in all_iou.items()}
    precision = all_tp / (all_tp + all_fp).clip(min=1e-6)
    recall = all_tp / (all_tp + all_fn).clip(min=1e-6)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-6)
    pixel_acc = all_correct / max(all_valid, 1)

    instance_counts = all_tp + all_fn
    iou_per_class = all_tp / (all_tp + all_fp + all_fn).clip(min=1e-6)
    unweighted_miou = float(np.nanmean(iou_per_class))
    vmask = instance_counts > 0
    weighted_miou = float((iou_per_class[vmask] * instance_counts[vmask]).sum() / instance_counts[vmask].sum())

    # ── Aggregate wafer-level metrics ────────────────────────────
    wafer_preds = np.vstack(wafer_preds)
    wafer_targets = np.vstack(wafer_targets)

    combo_metrics, wdp_group_avg = compute_per_combination_metrics(
        wafer_preds, wafer_targets, WM38_CLASS_NAMES[:8]
    )

    exact_match = (wafer_preds == wafer_targets).all(axis=1).mean()
    macro_f1 = f1_score(wafer_targets, wafer_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(wafer_targets, wafer_preds, average='micro', zero_division=0)
    report = classification_report(
        wafer_targets, wafer_preds, target_names=WM38_CLASS_NAMES[:8], zero_division=0
    )

    print("\nWafer-Level Metrics (from classification head):")
    print(f"  Exact Match Accuracy : {exact_match:.4f}")
    print(f"  Macro F1             : {macro_f1:.4f}")
    print(f"  Micro F1             : {micro_f1:.4f}")
    print("\nPer Class Report:")
    print(report)

    metrics = {
        'iou': mean_iou,
        'precision': {WM38_CLASS_NAMES[c]: precision[c] for c in range(8)},
        'recall': {WM38_CLASS_NAMES[c]: recall[c] for c in range(8)},
        'f1': {WM38_CLASS_NAMES[c]: f1[c] for c in range(8)},
        'pixel_acc': pixel_acc,
        'exact_match': exact_match,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'report': report,
        'unweighted_miou': unweighted_miou,
        'weighted_miou': weighted_miou,
        'combo_metrics': combo_metrics,
        'wdp_group_avg': wdp_group_avg,
    }

    return total_loss / len(loader), metrics


# ─────────────────────────────────────────────────────────────────
# Main training entry point
# ─────────────────────────────────────────────────────────────────
def trainSegClassModel(lr=SEG_LEARNING_RATE, dropout_rate=Dropout_amount, epochs=SEG_EPOCHS,
                        seed=42, class_loss_weight=1.0):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_loader, test_loader, _, _ = getSegmentationLoaders(random_state=seed)
    model, seg_criterion, class_criterion, optimizer = buildSegClassModel(lr=lr, dropout=dropout_rate)

    scaler = torch.amp.GradScaler('cuda', enabled=MIXED_PRECISION)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    patience_count = 0
    best_metrics = None

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, seg_criterion, class_criterion, optimizer, scaler, class_loss_weight
        )
        val_loss, val_metrics = evaluate(
            model, test_loader, seg_criterion, class_criterion, class_loss_weight
        )

        scheduler.step(val_loss)

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"mIoU (weighted): {val_metrics['weighted_miou']:.4f} | "
              f"Pixel Acc: {val_metrics['pixel_acc']:.4f} | "
              f"Exact Match: {val_metrics['exact_match']:.4f} | "
              f"Macro F1: {val_metrics['macro_f1']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = val_metrics
            patience_count = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "best_segclass_model.pt"))
            print(f"  ✓ Checkpoint saved (val_loss={best_val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch}.")
                break

    print("\nTraining complete.")
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "best_segclass_model.pt")))
    return best_metrics
