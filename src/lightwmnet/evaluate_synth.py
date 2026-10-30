"""
Evaluate a train_synth LightWMNet checkpoint on the same benchmarks, with the
same metric functions, as the Spatial U-Net:

  1. Synthetic mixed benchmark (as SpatialEvalPseudo): 15 two-defect combos
     fused from the holdout singles -- noisy input, clean masks.
  2. Holdout singles (as SpatialHoldoutEvalCompare): the 2,000 held-out WM38K
     singles against denoised ground-truth masks.
  3. Real WM38K mixed wafers: classification only (there are no pixel labels),
     Table 9 style via metrics.ClassificationMeter.

Segmentation output (9-way argmax, upsampled to 52x52) is turned into the
same (N, 8, H, W) {-1, 0, 1} pseudo-masks make_pseudo_labels produces, and by
default cleaned with the same clean_predictions (--no-clean to skip).

Wafer-level results are reported two ways:
  mask -- a class counts as present if any die is predicted as it
          (how the Spatial evals score the U-Net)
  cls  -- LightWMNet's classification head, thresholded (its native output)

Run from src/:
    python -m lightwmnet.evaluate_synth
    python -m lightwmnet.evaluate_synth --ckpt ../checkpoints/lightwmnet_synth/last.pt
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from lightwmnet.data.preprocess import CLASS_NAMES, NUM_SEG_CLASSES
from lightwmnet.data.mixed_synth import DEFAULT_OUT_DIR, NUM_DEFECT, spatial_context
from lightwmnet.data.wm811k import DEFAULT_SPATIAL_DIR
from lightwmnet.metrics import ClassificationMeter
from lightwmnet.models.lightwmnet import LightWMNet
from lightwmnet.paths import DEFAULT_NPZ_PATH
from lightwmnet.train_wm811k import prep_batch

WDP_GROUP_NAMES = {0: "Normal", 1: "WDP1 (single)", 2: "WDP2 (two mixed)",
                   3: "WDP3 (three mixed)", 4: "WDP4 (four mixed)"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", default=str(DEFAULT_NPZ_PATH))
    p.add_argument("--spatial-dir", default=str(DEFAULT_SPATIAL_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/best.pt")
    p.add_argument("--img-size", type=int, default=128, help="must match training")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--no-clean", action="store_true",
                   help="skip SpatialDataload.clean_predictions on the predicted masks")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def predict(model, wafer_maps, args, device, amp, clean_fn=None):
    """Returns pseudo_masks (N, 8, H, W) in {-1, 0, 1} -- the format of
    SpatialDataload.make_pseudo_labels -- and classification bits (N, 8)."""
    model.eval()
    n, h, w = wafer_maps.shape
    masks = np.zeros((n, NUM_DEFECT, h, w), dtype=np.float32)
    bits = np.zeros((n, NUM_DEFECT), dtype=np.uint8)
    classes = np.arange(1, NUM_DEFECT + 1)[None, :, None, None]

    for s in range(0, n, args.batch_size):
        batch = wafer_maps[s:s + args.batch_size]
        wm = torch.from_numpy(batch.astype(np.int64))
        img = torch.stack([wm == 0, wm == 1, wm == 2], dim=1).float()
        img, _ = prep_batch(img, torch.zeros_like(wm), args.img_size, device)
        with torch.amp.autocast(device.type, enabled=amp):
            seg_logits, cls_logits = model(img)

        seg = F.interpolate(seg_logits.float(), size=(h, w), mode="bilinear",
                            align_corners=False).argmax(dim=1).cpu().numpy()
        pred = (seg[:, None] == classes).astype(np.float32)
        if clean_fn is not None:
            pred = clean_fn(pred)
        valid = (batch != 0)[:, None]
        masks[s:s + len(batch)] = np.where(valid, pred, -1.0)
        bits[s:s + len(batch)] = (torch.sigmoid(cls_logits.float()) >= args.cls_threshold).cpu().numpy()
    return masks, bits


def spatial_test_metrics(model, wafer_maps, true_bits, args, device, amp, chunk=1024):
    """Pixel + wafer metrics computed the same way as SpatialTrain.evaluate:
    ground truth from SpatialData.build_spatial_masks (raw wafer, not denoised),
    no prediction cleaning, classification head thresholded. Returns the same
    keys, so print_metrics below prints it. Call inside spatial_context."""
    from sklearn.metrics import f1_score, classification_report
    from SpatialData import build_spatial_masks

    all_tp = np.zeros(NUM_DEFECT)
    all_fp = np.zeros(NUM_DEFECT)
    all_fn = np.zeros(NUM_DEFECT)
    wafer_preds_class = []

    for s in range(0, len(wafer_maps), chunk):
        maps, lab = wafer_maps[s:s + chunk], true_bits[s:s + chunk]
        pred, bits = predict(model, maps, args, device, amp)
        gt = np.stack([build_spatial_masks(m, l) for m, l in zip(maps, lab)])

        valid = (gt != -1).any(axis=1)
        targets = gt.clip(0.0, 1.0)
        preds = pred.clip(0.0, 1.0)
        for c in range(NUM_DEFECT):
            p = preds[:, c][valid]
            t = targets[:, c][valid]
            all_tp[c] += (p * t).sum()
            all_fp[c] += (p * (1 - t)).sum()
            all_fn[c] += ((1 - p) * t).sum()
        wafer_preds_class.append(bits)

    iou_per_class = all_tp / (all_tp + all_fp + all_fn).clip(min=1e-6)
    precision_pixel = all_tp / (all_tp + all_fp).clip(min=1e-6)
    recall_pixel = all_tp / (all_tp + all_fn).clip(min=1e-6)
    f1_pixel = 2 * precision_pixel * recall_pixel / (precision_pixel + recall_pixel).clip(min=1e-6)
    instance_counts = all_tp + all_fn

    unweighted_miou = float(np.nanmean(iou_per_class))
    valid_cls = instance_counts > 0
    weighted_miou = float(
        (iou_per_class[valid_cls] * instance_counts[valid_cls]).sum()
        / instance_counts[valid_cls].sum().clip(min=1e-6)
    )

    wafer_preds_class = np.vstack(wafer_preds_class)
    wafer_targets = true_bits[:, :NUM_DEFECT].astype(np.uint8)

    return {
        'iou_per_class': {CLASS_NAMES[c]: iou_per_class[c] for c in range(NUM_DEFECT)},
        'precision_pixel': {CLASS_NAMES[c]: precision_pixel[c] for c in range(NUM_DEFECT)},
        'recall_pixel': {CLASS_NAMES[c]: recall_pixel[c] for c in range(NUM_DEFECT)},
        'f1_pixel': {CLASS_NAMES[c]: f1_pixel[c] for c in range(NUM_DEFECT)},
        'unweighted_miou': unweighted_miou,
        'weighted_miou': weighted_miou,
        'exact_match_class': float((wafer_preds_class == wafer_targets).all(axis=1).mean()),
        'macro_f1_class': f1_score(wafer_targets, wafer_preds_class, average='macro', zero_division=0),
        'micro_f1_class': f1_score(wafer_targets, wafer_preds_class, average='micro', zero_division=0),
        'report_class': classification_report(wafer_targets, wafer_preds_class,
                                              target_names=CLASS_NAMES, zero_division=0),
    }


def print_metrics(metrics, split_name="Val"):
    """Verbatim copy of SpatialTrain.print_metrics (SpatialTrain itself can't be
    imported here: it needs SpatialYield.compute_yield_loss, which is missing)."""
    print(f"\n{split_name} Metrics:")

    print(f"\n  [Pixel-level Segmentation]")
    print(f"  mIoU (unweighted) : {metrics['unweighted_miou']:.4f}")
    print(f"  mIoU (weighted)   : {metrics['weighted_miou']:.4f}")
    print(f"\n  {'Class':<12} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"  {'-'*50}")
    for name in CLASS_NAMES[:NUM_DEFECT]:
        print(f"  {name:<12} "
              f"{metrics['iou_per_class'][name]:>8.4f} "
              f"{metrics['precision_pixel'][name]:>10.4f} "
              f"{metrics['recall_pixel'][name]:>8.4f} "
              f"{metrics['f1_pixel'][name]:>8.4f}")

    print(f"\n  [Wafer-level — cls_head (trained classifier)]")
    print(f"  Exact Match : {metrics['exact_match_class']:.4f}")
    print(f"  Macro F1    : {metrics['macro_f1_class']:.4f}")
    print(f"  Micro F1    : {metrics['micro_f1_class']:.4f}")
    print(f"\n{metrics['report_class']}")


def cls_wafer_accuracy(pred_bits, true_bits, active_class_idx):
    """Same output as SpatialEvalPseudo.compute_wafer_accuracy, but from the
    classification head's bits instead of predicted masks."""
    p = pred_bits[:, active_class_idx].astype(bool)
    t = true_bits[:, active_class_idx] > 0.5
    exact = (p == t).all(axis=1)
    return {
        "wafer_accuracy": float(exact.mean()),
        "per_class_presence_accuracy": {CLASS_NAMES[c]: float((p[:, i] == t[:, i]).mean())
                                        for i, c in enumerate(active_class_idx)},
        "exact_match_mask": exact,
    }


def print_seg(title, metrics, class_idx):
    print(f"\n=== {title} ===")
    for c in class_idx:
        name = CLASS_NAMES[c]
        print(f"  {name:<12} IoU: {metrics['iou_per_class'][name]:.4f}  "
              f"Prec: {metrics['precision_per_class'][name]:.4f}  "
              f"Recall: {metrics['recall_per_class'][name]:.4f}  "
              f"F1: {metrics['f1_per_class'][name]:.4f}")
    miou = float(np.mean([metrics['iou_per_class'][CLASS_NAMES[c]] for c in class_idx]))
    print(f"  Unweighted mIoU: {miou:.4f}")
    print(f"  Weighted mIoU:   {metrics['weighted_miou']:.4f}")
    return miou


def print_wafer(mask_acc, cls_acc, class_idx):
    print(f"\n  Wafer-level exact-match accuracy:  mask {mask_acc['wafer_accuracy']:.4f}  "
          f"|  cls {cls_acc['wafer_accuracy']:.4f}")
    print(f"  Per-class presence accuracy:  {'mask':>8} {'cls':>8}")
    for c in class_idx:
        name = CLASS_NAMES[c]
        print(f"    {name:<12} {mask_acc['per_class_presence_accuracy'][name]:>16.4f} "
              f"{cls_acc['per_class_presence_accuracy'][name]:>8.4f}")


def summary(miou, seg, mask_acc, cls_acc):
    return {
        "unweighted_miou": miou, "weighted_miou": seg["weighted_miou"],
        "iou_per_class": {k: float(v) for k, v in seg["iou_per_class"].items()},
        "f1_per_class": {k: float(v) for k, v in seg["f1_per_class"].items()},
        "wafer_accuracy_mask": mask_acc["wafer_accuracy"],
        "wafer_accuracy_cls": cls_acc["wafer_accuracy"],
        "presence_accuracy_mask": mask_acc["per_class_presence_accuracy"],
        "presence_accuracy_cls": cls_acc["per_class_presence_accuracy"],
    }


def main():
    args = parse_args()
    args.out_dir = os.path.abspath(args.out_dir)
    ckpt = os.path.abspath(args.ckpt or os.path.join(args.out_dir, "best.pt"))
    npz_path = os.path.abspath(args.npz_path)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    model = LightWMNet(num_defect_types=8, num_seg_classes=NUM_SEG_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    print(f"Loaded checkpoint: {ckpt}")

    data = np.load(npz_path)
    raw_images, raw_labels = data["arr_0"], data["arr_1"]
    results = {"ckpt": ckpt, "img_size": args.img_size, "cls_threshold": args.cls_threshold,
               "clean": not args.no_clean}

    with spatial_context(args.spatial_dir):
        from SpatialDataload import Holdout_classes, get_holdout_classes, clean_predictions
        from SpatialBenchmark import load_clean_vs_noisy_benchmark
        from SpatialEvalPseudo import compute_synthetic_metrics, compute_wafer_accuracy, \
            compute_per_combo_metrics
        from SpatialHoldoutEvalCompare import build_gt_masks
        clean_fn = None if args.no_clean else clean_predictions

        # ---- 1. Synthetic mixed benchmark ----------------------------------
        noisy_maps, _, _, clean_masks, labels, combo_labels = load_clean_vs_noisy_benchmark()
        active = [CLASS_NAMES.index(n) for n in Holdout_classes]
        pseudo, bits = predict(model, noisy_maps, args, device, amp, clean_fn)
        seg = compute_synthetic_metrics(pseudo, clean_masks)
        miou = print_seg(f"Synthetic mixed benchmark ({len(noisy_maps)} wafers)", seg, active)
        mask_acc = compute_wafer_accuracy(pseudo, labels, active)
        cls_acc = cls_wafer_accuracy(bits, labels, active)
        print_wafer(mask_acc, cls_acc, active)
        results["synthetic"] = summary(miou, seg, mask_acc, cls_acc)

        per_combo = compute_per_combo_metrics(pseudo, clean_masks, combo_labels)
        print(f"\n  {'Combo':<25} {'mIoU':>7} {'exact(mask)':>12} {'exact(cls)':>11}")
        results["synthetic"]["per_combo"] = {}
        for combo, m in sorted(per_combo.items(), key=lambda x: x[1]["combo_miou"]):
            idx = combo_labels == combo
            em, ec = mask_acc["exact_match_mask"][idx].mean(), cls_acc["exact_match_mask"][idx].mean()
            print(f"  {combo:<25} {m['combo_miou']:>7.4f} {em:>12.4f} {ec:>11.4f}")
            results["synthetic"]["per_combo"][combo] = {
                "miou": m["combo_miou"], "exact_mask": float(em), "exact_cls": float(ec)}

        # ---- 2. Holdout singles ---------------------------------------------
        _, holdout_idx = get_holdout_classes(seed=42)
        images = raw_images[holdout_idx]
        lab8 = raw_labels[holdout_idx, :NUM_DEFECT]
        gt = build_gt_masks(images, lab8)
        pseudo, bits = predict(model, images, args, device, amp, clean_fn)
        seg = compute_synthetic_metrics(pseudo, gt)
        active = [c for c in range(NUM_DEFECT) if lab8[:, c].any()]
        miou = print_seg(f"WM38K holdout singles ({len(images)} wafers)", seg, active)
        mask_acc = compute_wafer_accuracy(pseudo, lab8, active)
        cls_acc = cls_wafer_accuracy(bits, lab8, active)
        print_wafer(mask_acc, cls_acc, active)
        results["holdout_singles"] = summary(miou, seg, mask_acc, cls_acc)

    # ---- 3. Real WM38K mixed wafers (classification only) ------------------
    mixed = raw_labels.sum(axis=1) >= 2
    maps, lab8 = raw_images[mixed], raw_labels[mixed, :NUM_DEFECT].astype(np.int64)
    pseudo, bits = predict(model, maps, args, device, amp, clean_fn)
    mask_bits = (pseudo == 1).any(axis=(2, 3)).astype(np.int64)
    print(f"\n=== Real WM38K mixed wafers ({len(maps)} wafers, classification only) ===")
    results["real_mixed"] = {}
    for src, pred in (("cls", bits.astype(np.int64)), ("mask", mask_bits)):
        meter = ClassificationMeter(class_names=CLASS_NAMES)
        meter.update(pred, lab8)
        overall = meter.macro()
        exact = meter.exact_match_accuracy()
        print(f"\n  [{src}] exact-match-acc={exact:.2f} macro-P={overall['precision']:.2f} "
              f"macro-R={overall['recall']:.2f} macro-F1={overall['f1']:.2f}")
        groups = {}
        for n_def, idx in sorted(meter.group_by_num_defects().items()):
            g_exact = meter.exact_match_accuracy(indices=idx)
            g_f1 = meter.macro(indices=idx)["f1"]
            groups[WDP_GROUP_NAMES.get(n_def, str(n_def))] = {"n": len(idx), "exact": g_exact, "macro_f1": g_f1}
            print(f"    {WDP_GROUP_NAMES.get(n_def, n_def):20s} n={len(idx):5d} "
                  f"exact-match-acc={g_exact:.2f} macro-F1={g_f1:.2f}")
        combos = meter.per_combination()
        if src == "cls":
            print(f"\n    {'Combo':<14} {'n':>5} {'recall':>7} {'f1':>7}")
            for name, m in sorted(combos.items(), key=lambda kv: (kv[1]["n_defects"], kv[0])):
                print(f"    {name:<14} {m['n']:>5} {m['recall']:>7.2f} {m['f1']:>7.2f}")
        results["real_mixed"][src] = {"exact_match": exact, "macro": overall, "by_wdp": groups,
                                      "per_combo": combos}

    out = os.path.join(args.out_dir, "eval_synth.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1, default=float)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
