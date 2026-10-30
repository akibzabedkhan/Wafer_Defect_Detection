

import torch
import os
import sys
import numpy as np
from sklearn.metrics import f1_score, classification_report
from torch.amp import autocast
from YieldSegTest import compute_yield_loss, batch_yield_summary, print_batch_summary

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
    Dropout_amount
)
from segmentModel import buildSegModel
from segmentDataload import getSegmentationLoaders


# ─────────────────────────────────────────────────────────────────
# Fixed set of all 38 valid WDP combinations (MixedWM38 structure)
# Random(6) and Near-full(7) never mix with anything — singles only.
# Mixed defects only ever combine {Center, Donut, Edge-Loc, Edge-Ring, Loc, Scratch}
# C+D and EL+ER never co-occur in the real dataset.
# ─────────────────────────────────────────────────────────────────
_MIXABLE = [0, 1, 2, 3, 4, 6]  # Center, Donut, Edge-Loc, Edge-Ring, Loc, Scratch

FIXED_COMBOS = [()]  # Normal (no defect)
FIXED_COMBOS += [(i,) for i in range(8)]  # 8 singles, incl. Random(6), Near-full(7)

FIXED_COMBOS += [  # 13 WDP2
    (0,2),(0,3),(0,4),(0,6),(1,2),(1,3),(1,4),(1,6),
    (2,4),(2,6),(3,4),(3,6),(4,6)
]
FIXED_COMBOS += [  # 12 WDP3
    (0,2,4),(0,2,6),(0,3,4),(0,3,6),(0,4,6),
    (1,2,4),(1,2,6),(1,3,4),(1,3,6),(1,4,6),
    (2,4,6),(3,4,6)
]
FIXED_COMBOS += [  # 4 WDP4
    (0,2,4,6),(0,3,4,6),(1,2,4,6),(1,3,4,6)
]


# ─────────────────────────────────────────────────────────────────
# Loss helper
# ─────────────────────────────────────────────────────────────────
def masked_bce_loss(criterion, logits, masks):
    """
    logits : [B, 8, H, W]
    masks  : [B, H, W, 8]  — -1=background, 0=good die, >0=defect label
    """
    targets = masks.permute(0, 3, 1, 2).to(device)          # [B, 8, H, W]

    # Valid = any channel is not background, excludes all the -1 valued pixels
    valid = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True)
    valid = valid.expand_as(targets)                          # [B, 8, H, W]
    #Clamp just ensures that we dont have any values below 0 or above 1
    targets_clamped = targets.clamp(0.0, 1.0)
    #computes loss only on pixels that arent background
    loss_map = criterion(logits, targets_clamped)            # [B, 8, H, W]
    loss_map = loss_map * valid.float()                      # zero background

    return loss_map.sum() / valid.float().sum().clamp(min=1)


# ─────────────────────────────────────────────────────────────────
# Per-class pixel IoU
# ─────────────────────────────────────────────────────────────────
def compute_iou(logits, masks):
    """
    Returns dict {class_name: iou_float} over valid (non-background) pixels.
    """
    #Logits: [B, 8, H, W], Masks: [B, H, W, 8] Keeps batch then H of image switches with classdimension
    targets = masks.permute(0, 3, 1, 2).to(device)          # [B, 8, H, W]
    valid   = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True).expand_as(targets)
    #Uses sigmoid to make the predictions of each class
    preds   = (torch.sigmoid(logits) > 0.5).float()
    targets = targets.clamp(0.0, 1.0)

    #Loops through each class and computes IoU only on valid pixels for that class, returning a dict of results.
    iou_dict = {}
    for c, name in enumerate(WM38_CLASS_NAMES[:8]):
        p = preds[:, c][valid[:, c]]
        t = targets[:, c][valid[:, c]]
        intersection = (p * t).sum().item()
        union        = (p + t).clamp(0, 1).sum().item()
        iou_dict[name] = intersection / union if union > 0 else float('nan')

    return iou_dict

#For correct metrics
def compute_per_combination_metrics(wafer_preds, wafer_targets, class_names):
    """
    Wafer-level, exact-combination classification metrics.
    Always reports all 38 fixed MixedWM38 combinations, regardless of
    whether a combo has support in this particular split/run.
    """
    def combo_name_from_indices(idx_tuple):
        return "+".join(class_names[i] for i in idx_tuple) if idx_tuple else "None"

    def combo_name_from_row(row):
        idx = tuple(i for i in range(8) if row[i] == 1)
        return combo_name_from_indices(idx)

    true_combo = [combo_name_from_row(row) for row in wafer_targets]
    pred_combo = [combo_name_from_row(row) for row in wafer_preds]

    fixed_names = [combo_name_from_indices(idx) for idx in FIXED_COMBOS]
    combo_metrics = {}

    for combo in fixed_names:
        tp = sum(1 for t, p in zip(true_combo, pred_combo) if t == combo and p == combo)
        fp = sum(1 for t, p in zip(true_combo, pred_combo) if t != combo and p == combo)
        fn = sum(1 for t, p in zip(true_combo, pred_combo) if t == combo and p != combo)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support   = sum(1 for t in true_combo if t == combo)

        combo_metrics[combo] = {
            'precision': precision, 'recall': recall, 'f1': f1, 'support': support
        }

    wdp_groups = {'WDP1': [], 'WDP2': [], 'WDP3': [], 'WDP4': []}
    for idx, combo in zip(FIXED_COMBOS, fixed_names):
        if len(idx) == 0:
            continue  # Normal excluded from WDP1-4 grouping, matches paper
        key = f'WDP{len(idx)}'
        wdp_groups[key].append(combo_metrics[combo])

    wdp_group_avg = {}
    for key, metrics_list in wdp_groups.items():
        wdp_group_avg[key] = {
            'precision': float(np.mean([m['precision'] for m in metrics_list])),
            'recall':    float(np.mean([m['recall']    for m in metrics_list])),
            'f1':        float(np.mean([m['f1']         for m in metrics_list])),
            'n_combos':  len(metrics_list),
        }

    return combo_metrics, wdp_group_avg


# ─────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss = 0.0
    #trains the model for one epoch, iterating over the training data loader.
    for images, masks, _ in loader:
        images = images.to(device)

        optimizer.zero_grad()

        #deals with 16  bit precision for faster training
        if MIXED_PRECISION:
            with autocast(device_type = 'cuda'):
                logits = model(images)
                loss   = masked_bce_loss(criterion, logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss   = masked_bce_loss(criterion, logits, masks)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, criterion):
    """
    Deals with pixel level metrics for the model
    """
    model.eval()
    total_loss  = 0.0
    all_iou = {name: [] for name in WM38_CLASS_NAMES[:8]}
    all_tp = np.zeros(8)
    all_fp = np.zeros(8)
    all_fn = np.zeros(8)
    all_correct = 0
    all_valid = 0
    confusion = np.zeros((8, 8), dtype=np.int64)
    all_yield_results = []

    # Wafer-level accumulators (to match CNN metrics)
    wafer_preds   = []
    wafer_targets = []

    with torch.no_grad():
        for images, masks, labels in loader:
            images  = images.to(device)
            wafer_maps = (images.squeeze(1) * 2).round().long()
            logits  = model(images)
            loss    = masked_bce_loss(criterion, logits, masks)
            total_loss += loss.item()

            targets = masks.permute(0, 3, 1, 2).to(device)       # [B, 8, H, W]
            valid   = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True).expand_as(targets)
            targets = targets.clamp(0.0, 1.0)
            preds   = (torch.sigmoid(logits) > 0.5).float()

            # IoU, TP, FP, FN per class
            for c, name in enumerate(WM38_CLASS_NAMES[:8]):
                p = preds[:, c][valid[:, c]]
                t = targets[:, c][valid[:, c]]

                #IoU of correctly predicted defects of class c over all pixels predicted as class c or actually class c
                intersection = (p * t).sum().item()
                union        = (p + t).clamp(0, 1).sum().item()
                if union > 0:
                    all_iou[name].append(intersection / union)
                #True positives, false positives, and false negatives for class c across the batch
                all_tp[c] += (p * t).sum().item()
                all_fp[c] += (p * (1 - t)).sum().item()
                all_fn[c] += ((1 - p) * t).sum().item()

            # Pixel accuracy
            valid_mask   = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1)
            pred_any     = (preds == targets).all(dim=1)
            all_correct += (pred_any & valid_mask).sum().item()
            all_valid   += valid_mask.sum().item()

            # Confusion matrix
            pred_cls = preds.argmax(dim=1).cpu().numpy().flatten()
            true_cls = targets.argmax(dim=1).cpu().numpy().flatten()
            vm       = valid_mask.cpu().numpy().flatten()
            np.add.at(confusion, (true_cls[vm], pred_cls[vm]), 1)

            # ── Wafer-level aggregation (match CNN metrics) ──────
            # If any pixel predicts class c, wafer is positive for c
            wafer_pred   = (preds.amax(dim=(2, 3)) > 0.5).cpu().numpy()   # [B, 8]
            wafer_target = labels[:, :8].numpy()                           # [B, 8]
            wafer_preds.append(wafer_pred)
            wafer_targets.append(wafer_target)

            yield_results = compute_yield_loss(logits, wafer_maps)
            all_yield_results.extend(yield_results)
    summary = batch_yield_summary(all_yield_results)
    print_batch_summary(summary)

    # ── Aggregate pixel metrics ──────────────────────────────────
    mean_iou  = {
        name: float(np.mean(vals)) if vals else float('nan')
        for name, vals in all_iou.items()
    }
    precision = all_tp / (all_tp + all_fp).clip(min=1e-6)
    recall    = all_tp / (all_tp + all_fn).clip(min=1e-6)
    f1        = 2 * precision * recall / (precision + recall).clip(min=1e-6)
    dice      = f1
    pixel_acc = all_correct / max(all_valid, 1)
    instance_counts = all_tp + all_fn
    iou_per_class = all_tp / (all_tp + all_fp + all_fn).clip(min=1e-6)
    unweighted_miou = float(np.nanmean(iou_per_class))
    valid_mask      = instance_counts > 0
    weighted_miou   = float(
    (iou_per_class[valid_mask] * instance_counts[valid_mask]).sum() / instance_counts[valid_mask].sum())

    # ── Wafer-level metrics (CNN-equivalent) ─────────────────────
    wafer_preds   = np.vstack(wafer_preds)    # [N, 8]
    wafer_targets = np.vstack(wafer_targets)  # [N, 8]

    combo_metrics, wdp_group_avg = compute_per_combination_metrics(
        wafer_preds, wafer_targets, WM38_CLASS_NAMES[:8]
    )

    exact_match = (wafer_preds == wafer_targets).all(axis=1).mean()
    macro_f1    = f1_score(wafer_targets, wafer_preds, average='macro',  zero_division=0)
    micro_f1    = f1_score(wafer_targets, wafer_preds, average='micro',  zero_division=0)
    report      = classification_report(
                      wafer_targets, wafer_preds,
                      target_names=WM38_CLASS_NAMES[:8],
                      zero_division=0
                  )

    print("\nWafer-Level Metrics (CNN-equivalent):")
    print(f"  Exact Match Accuracy : {exact_match:.4f}")
    print(f"  Macro F1             : {macro_f1:.4f}")
    print(f"  Micro F1             : {micro_f1:.4f}")
    print("\nPer Class Report:")
    print(report)

    metrics = {
        'iou':         mean_iou,
        'precision':   {WM38_CLASS_NAMES[c]: precision[c] for c in range(8)},
        'recall':      {WM38_CLASS_NAMES[c]: recall[c]    for c in range(8)},
        'f1':          {WM38_CLASS_NAMES[c]: f1[c]        for c in range(8)},
        'dice':        {WM38_CLASS_NAMES[c]: dice[c]      for c in range(8)},
        'pixel_acc':   pixel_acc,
        'confusion':   confusion,
        'exact_match': exact_match,
        'macro_f1':    macro_f1,
        'micro_f1':    micro_f1,
        'report':      report,
        'yield_summary': summary,
        #attempted adding weighted metrics
        'unweighted_miou': unweighted_miou,
        'weighted_miou': weighted_miou,
        'combo_metrics':  combo_metrics,
        'wdp_group_avg':  wdp_group_avg,
    }

    return total_loss / len(loader), metrics

#Overall accuracy
def compute_overall_accuracy(model, test_loader, criterion):
    """
    Overall accuracy = weighted average of per-class IoU
    Weight = number of ground truth positive pixels per class (instances)
    """
    _, metrics = evaluate(model, test_loader, criterion)
    
    iou_values = np.array([
        metrics['iou'][name] for name in WM38_CLASS_NAMES[:8]
    ])

    # Count ground truth positive pixels per class across test set
    instance_counts = np.zeros(8)

    model.eval()
    with torch.no_grad():
        for images, masks, _ in test_loader:
            targets = masks.permute(0, 3, 1, 2).to(device)   # [B, 8, H, W]
            valid   = (targets != SEG_LOSS_IGNORE_IDX).any(dim=1, keepdim=True).expand_as(targets)
            targets = targets.clamp(0.0, 1.0)

            for c in range(8):
                instance_counts[c] += targets[:, c][valid[:, c]].sum().item()

    # Weighted average: sum(IoU_c * N_c) / sum(N_c)
    valid_mask   = ~np.isnan(iou_values) & (instance_counts > 0)
    weighted_sum = (iou_values[valid_mask] * instance_counts[valid_mask]).sum()
    total        = instance_counts[valid_mask].sum()
    overall_acc  = weighted_sum / total

    print("\nOverall Weighted Accuracy (IoU-based):")
    print(f"{'Class':<12} {'IoU':>8} {'Instances':>12} {'Weighted':>10}")
    print("-" * 45)
    for c, name in enumerate(WM38_CLASS_NAMES[:8]):
        if valid_mask[c]:
            print(f"{name:<12} {iou_values[c]:>8.4f} {int(instance_counts[c]):>12} {iou_values[c]*instance_counts[c]:>10.1f}")
    print("-" * 45)
    print(f"{'Overall':<12} {overall_acc:>8.4f}")

    return overall_acc


# ─────────────────────────────────────────────────────────────────
# Main training entry point
# ─────────────────────────────────────────────────────────────────
def trainSegModel(lr = SEG_LEARNING_RATE, dropout_rate = Dropout_amount, epochs = SEG_EPOCHS, seed = 42):
    os.makedirs(CHECKPOINT_DIR, exist_ok = True)

    train_loader, test_loader, _, _ = getSegmentationLoaders(random_state = seed)
    model, criterion, optimizer     = buildSegModel(lr = lr,  dropout = dropout_rate)


    scaler = torch.amp.GradScaler('cuda', enabled=MIXED_PRECISION)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss  = float('inf')
    patience_count = 0
    best_metrics   = None

    for epoch in range(1, epochs + 1):
        train_loss           = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_metrics = evaluate(model, test_loader, criterion)

        scheduler.step(val_loss)

        #mean_iou = float(np.nanmean(list(val_metrics['iou'].values())))
        print(f"Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"mIoU (unweighted): {val_metrics['unweighted_miou']:.4f} | "
            f"mIoU (weighted): {val_metrics['weighted_miou']:.4f} | "
            f"Pixel Acc: {val_metrics['pixel_acc']:.4f} | "
            f"Exact Match: {val_metrics['exact_match']:.4f} | "
            f"Macro F1: {val_metrics['macro_f1']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_metrics   = val_metrics
            patience_count = 0
            torch.save(
                model.state_dict(),
                os.path.join(CHECKPOINT_DIR, "best_seg_model.pt")
            )
            print(f"  ✓ Checkpoint saved (val_loss={best_val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch}.")
                break

    print("\nTraining complete.")
    # Load best model and compute final accuracy
    # after
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "best_seg_model.pt")))
    result = compute_overall_accuracy(model, test_loader, criterion)
    print(type(result), result)
    overall_acc = result
    return best_metrics, overall_acc