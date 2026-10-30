import torch
import os
import sys
import numpy as np
from sklearn.metrics import f1_score, classification_report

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
from segmentDataloadWM811K import getWM811KSegmentationLoaders
from segmentTrain import masked_bce_loss
from segmentTrainClassify import train_one_epoch
from segmentMetrics import wafer_metrics_9

WM811K_SEGCLASS_CHECKPOINT_NAME = "best_segclass_model_wm811k.pt"


def evaluate_wm811k(model, loader, seg_criterion, class_criterion, class_loss_weight=1.0):
    """
    WM811K-only counterpart to segmentTrainClassify.evaluate. Combo/WDP2-4
    metrics are dropped for the same reason as segmentTrainWM811K.evaluate_wm811k:
    WM811K has no real mixed-defect wafers, so those rows would only ever
    show zero support. Wafer-level predictions still come from the
    classification head (not reconstructed from pixels), same as the
    original evaluate.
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

            wafer_pred = (torch.sigmoid(class_logits) > 0.5).cpu().numpy()
            wafer_target = labels[:, :9].numpy()   # keep None column
            wafer_preds.append(wafer_pred)
            wafer_targets.append(wafer_target)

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

    wafer_preds = np.vstack(wafer_preds)
    wafer_targets = np.vstack(wafer_targets)

    # Wafer-level metrics over all 9 classes (8 defects + derived None)
    wafer_preds, wafer_targets, per_class, avg_wdp1, class_accuracy = wafer_metrics_9(
        wafer_preds, wafer_targets
    )

    exact_match = (wafer_preds == wafer_targets).all(axis=1).mean()
    macro_f1 = f1_score(wafer_targets, wafer_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(wafer_targets, wafer_preds, average='micro', zero_division=0)
    report = classification_report(wafer_targets, wafer_preds, target_names=WM38_CLASS_NAMES, zero_division=0)

    # class_accuracy (per-class wafer label accuracy, incl. None) now comes
    # from wafer_metrics_9 above.

    print("\nWafer-Level Metrics (classification head, single-defect only):")
    print(f"  Exact Match Accuracy : {exact_match:.4f}")
    print(f"  Macro F1              : {macro_f1:.4f}")
    print(f"  Micro F1              : {micro_f1:.4f}")
    print(f"\n  Avg-WDP1 (9 rows incl. None)  Precision: {avg_wdp1['precision']:.4f}  "
          f"Recall: {avg_wdp1['recall']:.4f}  F1: {avg_wdp1['f1']:.4f}")
    print("\nPer Class Report:")
    print(report)

    print("\nPer-Class Wafer Accuracy:")
    print(f"  {'Class':<12} {'Accuracy':>10}")
    print(f"  {'-'*24}")
    for name in WM38_CLASS_NAMES:
        print(f"  {name:<12} {class_accuracy[name]:>10.4f}")

    metrics = {
        'iou': mean_iou,
        'precision': {WM38_CLASS_NAMES[c]: precision[c] for c in range(8)},
        'recall': {WM38_CLASS_NAMES[c]: recall[c] for c in range(8)},
        'f1': {WM38_CLASS_NAMES[c]: f1[c] for c in range(8)},
        'accuracy': class_accuracy,
        'wafer_per_class': per_class,
        'pixel_acc': pixel_acc,
        'exact_match': exact_match,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'report': report,
        'unweighted_miou': unweighted_miou,
        'weighted_miou': weighted_miou,
        'avg_wdp1': avg_wdp1,
    }

    return total_loss / len(loader), metrics


def compute_overall_accuracy_wm811k(model, test_loader, seg_criterion, class_criterion, class_loss_weight=1.0):
    """
    IoU-weighted overall accuracy on the best checkpoint — same definition
    as segmentTrainWM811K.compute_overall_accuracy_wm811k. Instance
    counting is model-architecture agnostic (it only reads masks), so this
    works identically for the seg+classify model.
    """
    _, metrics = evaluate_wm811k(model, test_loader, seg_criterion, class_criterion, class_loss_weight)

    iou_values = np.array([metrics['iou'][name] for name in WM38_CLASS_NAMES[:8]])
    instance_counts = np.zeros(8)

    model.eval()
    with torch.no_grad():
        for images, masks, _ in test_loader:
            targets = masks.permute(0, 3, 1, 2).to(device)
            valid = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True).expand_as(targets)
            targets = targets.clamp(0.0, 1.0)
            for c in range(8):
                instance_counts[c] += targets[:, c][valid[:, c]].sum().item()

    valid_mask = ~np.isnan(iou_values) & (instance_counts > 0)
    weighted_sum = (iou_values[valid_mask] * instance_counts[valid_mask]).sum()
    total = instance_counts[valid_mask].sum()
    overall_acc = weighted_sum / total

    print("\nOverall Weighted Accuracy (IoU-based, WM811K single-defect, seg+classify):")
    print(f"{'Class':<12} {'IoU':>8} {'Instances':>12} {'Weighted':>10}")
    print("-" * 45)
    for c, name in enumerate(WM38_CLASS_NAMES[:8]):
        if valid_mask[c]:
            print(f"{name:<12} {iou_values[c]:>8.4f} {int(instance_counts[c]):>12} "
                  f"{iou_values[c]*instance_counts[c]:>10.1f}")
    print("-" * 45)
    print(f"{'Overall':<12} {overall_acc:>8.4f}")

    return overall_acc


def trainSegClassModelWM811K(lr=SEG_LEARNING_RATE, dropout_rate=Dropout_amount, epochs=SEG_EPOCHS,
                              seed=42, class_loss_weight=1.0):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_loader, test_loader, _, _ = getWM811KSegmentationLoaders(random_state=seed)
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
        val_loss, val_metrics = evaluate_wm811k(
            model, test_loader, seg_criterion, class_criterion, class_loss_weight
        )

        scheduler.step(val_loss)

        print(f"[WM811K] Epoch {epoch:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"mIoU (weighted): {val_metrics['weighted_miou']:.4f} | "
              f"Pixel Acc: {val_metrics['pixel_acc']:.4f} | "
              f"Exact Match: {val_metrics['exact_match']:.4f} | "
              f"Macro F1: {val_metrics['macro_f1']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = val_metrics
            patience_count = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, WM811K_SEGCLASS_CHECKPOINT_NAME))
            print(f"  Checkpoint saved (val_loss={best_val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch}.")
                break

    print("\n[WM811K] Training complete.")
    print("\n[WM811K] Final evaluation on best checkpoint:")
    print("=" * 60)
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, WM811K_SEGCLASS_CHECKPOINT_NAME)))
    overall_acc = compute_overall_accuracy_wm811k(model, test_loader, seg_criterion, class_criterion, class_loss_weight)
    return best_metrics, overall_acc


if __name__ == "__main__":
    trainSegClassModelWM811K()
