"""
Evaluation script: reproduces the reporting structure of Table 4
(segmentation) and Tables 9/10 (classification, broken down by WDP1-4
group, matching "single defect / two mixed / three mixed / four mixed").

Usage:
    python -m lightwmnet.evaluate --npz-path /path/to/data.npz \
        --ckpt runs/lightwmnet/best.pt --test-idx runs/lightwmnet/test_idx.npy
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

import os

from lightwmnet.data.dataset import WM38KDataset
from lightwmnet.models.lightwmnet import LightWMNet
from lightwmnet.metrics import SegmentationMeter, ClassificationMeter
from lightwmnet.paths import DEFAULT_NPZ_PATH, DEFAULT_OUT_DIR

WDP_GROUP_NAMES = {0: "Normal", 1: "WDP1 (single)", 2: "WDP2 (two mixed)",
                    3: "WDP3 (three mixed)", 4: "WDP4 (four mixed)"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH),
                    help=f"Default: {DEFAULT_NPZ_PATH} (your datasets/MixedWM38.npz)")
    p.add_argument("--mask-cache-path", type=str, default=None)
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_OUT_DIR / "best.pt"))
    p.add_argument("--test-idx", type=str, default=str(DEFAULT_OUT_DIR / "test_idx.npy"),
                    help=".npy file of test indices, saved by train.py")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    for p, label in [(args.npz_path, "dataset"), (args.ckpt, "checkpoint"),
                      (args.test_idx, "test-idx file")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Couldn't find the {label} at: {p}")
    test_idx = np.load(args.test_idx)
    ds = WM38KDataset(args.npz_path, indices=test_idx, img_size=args.img_size,
                       mask_cache_path=args.mask_cache_path)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    model = LightWMNet(num_defect_types=8, num_seg_classes=ds.num_seg_classes).to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    seg_meter = SegmentationMeter(num_classes=ds.num_seg_classes)
    cls_meter = ClassificationMeter(class_names=ds.class_names)

    for img, mask, label in loader:
        img = img.to(args.device)
        seg_target = torch.nn.functional.interpolate(
            mask.unsqueeze(1).float(), scale_factor=0.25, mode="nearest"
        ).squeeze(1).long().numpy()

        seg_logits, cls_logits = model(img)
        seg_pred = seg_logits.argmax(dim=1).cpu().numpy()
        seg_meter.update(seg_pred, seg_target)

        cls_prob = torch.sigmoid(cls_logits).cpu().numpy()
        cls_pred = (cls_prob >= args.cls_threshold).astype(np.int64)
        cls_meter.update(cls_pred, label.numpy().astype(np.int64))

    # ---- Segmentation report (Table 4 style) ----
    seg_results = seg_meter.compute()
    print("\n=== Segmentation (Table 4 style) ===")
    print(f"PA:   {seg_results['PA']:.2f}")
    print(f"mPA:  {seg_results['mPA']:.2f}")
    print(f"mIoU: {seg_results['mIoU']:.2f}")
    print(f"mDice:{seg_results['mDice']:.2f}")

    # ---- Classification report (Table 9/10 style) ----
    print("\n=== Classification, per defect-type (macro over samples) ===")
    for name, m in cls_meter.per_class().items():
        print(f"  {name:12s} acc={m['accuracy']:.2f} prec={m['precision']:.2f} "
              f"rec={m['recall']:.2f} f1={m['f1']:.2f}")

    print("\n=== Classification, by WDP group (macro over per-bit metrics) ===")
    groups = cls_meter.group_by_num_defects()
    for n_defects in sorted(groups):
        idx = groups[n_defects]
        m = cls_meter.macro(indices=idx)
        exact = cls_meter.exact_match_accuracy(indices=idx)
        name = WDP_GROUP_NAMES.get(n_defects, f"{n_defects} defects")
        print(f"  {name:20s} n={len(idx):5d} exact-match-acc={exact:.2f} "
              f"macro-P={m['precision']:.2f} macro-R={m['recall']:.2f} macro-F1={m['f1']:.2f}")

    overall = cls_meter.macro()
    overall_exact = cls_meter.exact_match_accuracy()
    print(f"\n  {'Overall':20s} exact-match-acc={overall_exact:.2f} "
          f"macro-P={overall['precision']:.2f} macro-R={overall['recall']:.2f} "
          f"macro-F1={overall['f1']:.2f}")

    # ---- Full per-combination report, matching every row of Table 9 ----
    print("\n=== Classification, per exact defect combination (Table 9 style) ===")
    combos = cls_meter.per_combination()
    # sort: Normal first, then by WDP group (n_defects), then name
    ordered = sorted(combos.items(), key=lambda kv: (kv[1]["n_defects"], kv[0]))
    by_group = {}
    for name, m in ordered:
        by_group.setdefault(m["n_defects"], []).append((name, m))

    all_f1 = []
    for n_defects in sorted(by_group):
        group_name = WDP_GROUP_NAMES.get(n_defects, f"{n_defects} defects")
        print(f"\n  -- {group_name} --")
        group_f1, group_acc = [], []
        for name, m in by_group[n_defects]:
            print(f"  {name:16s} n={m['n']:5d} accuracy={m['accuracy']:6.2f} "
                  f"precision={m['precision']:6.2f} recall={m['recall']:6.2f} f1={m['f1']:6.2f}")
            group_f1.append(m["f1"])
            group_acc.append(m["accuracy"])
            all_f1.append(m["f1"])
        print(f"  {'Avg-' + group_name:16s} accuracy={sum(group_acc)/len(group_acc):6.2f} "
              f"f1={sum(group_f1)/len(group_f1):6.2f}")

    print(f"\n  Average F1 across all {len(combos)} categories: {sum(all_f1)/len(all_f1):.2f}")


if __name__ == "__main__":
    main()
