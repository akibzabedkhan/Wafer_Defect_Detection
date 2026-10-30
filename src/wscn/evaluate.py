"""
Evaluation for WSCN. Produces the same Table 9 style report as
lightwmnet.evaluate / lstm.evaluate / gru.evaluate (per defect type,
per exact combination with accuracy / precision / recall / F1, Avg-WDPn rows),
using the identical ClassificationMeter.

WSCN predicts a 38-way softmax over label combinations; the argmax is mapped
back to the 8-bit label vector so the per-bit and per-combination metrics are
computed exactly as for the multi-label models.

Also prints WSCN's native metrics (binary segmentation mean-IoU / Dice, and a
38-class sklearn classification report) and optionally writes a CSV of the
per-combination rows for building the cross-model table.

Usage:
    python -m wscn.evaluate --npz-path ../../datasets/MixedWM38.npz --csv wscn_table9.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from wscn.data.dataset import WSCNDataset, ID_TO_BITS, CLASS_COMBOS
from wscn.model import WSCN
from wscn.metrics import ClassificationMeter
from wscn.paths import DEFAULT_NPZ_PATH, DEFAULT_OUT_DIR

WDP_GROUP_NAMES = {0: "Normal", 1: "WDP1 (single)", 2: "WDP2 (two mixed)",
                    3: "WDP3 (three mixed)", 4: "WDP4 (four mixed)"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH))
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_OUT_DIR / "best.pt"))
    p.add_argument("--test-idx", type=str, default=str(DEFAULT_OUT_DIR / "test_idx.npy"))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--resize", choices=["area", "nearest"], default="area")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--csv", type=str, default=None, help="optional per-combination CSV output")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seg_scores(gt, pr):
    """Per-image binary mean-IoU (classes with empty union ignored, like
    tf.keras.metrics.MeanIoU) and Dice. gt, pr: (B,H,W) bool."""
    ious, dices = [], []
    for g, p in zip(gt, pr):
        vals = []
        for c in (True, False):
            gi, pi = (g == c), (p == c)
            u = np.logical_or(gi, pi).sum()
            if u > 0:
                vals.append(np.logical_and(gi, pi).sum() / u)
        ious.append(np.mean(vals))
        s = g.sum() + p.sum()
        dices.append(1.0 if s == 0 else 2 * np.logical_and(g, p).sum() / s)
    return ious, dices


@torch.no_grad()
def main():
    args = parse_args()
    for p, label in [(args.npz_path, "dataset"), (args.ckpt, "checkpoint"),
                     (args.test_idx, "test-idx file")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Couldn't find the {label} at: {p}")

    test_idx = np.load(args.test_idx)
    ds = WSCNDataset(args.npz_path, indices=test_idx, img_size=args.img_size, resize=args.resize)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = WSCN().to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    cls_meter = ClassificationMeter(class_names=ds.class_names)
    y_true, y_pred, ious, dices = [], [], [], []
    for img, mask, cid, label8 in loader:
        seg_logits, cls_logits = model(img.to(args.device))
        pred_id = cls_logits.argmax(1).cpu().numpy()
        cls_meter.update(ID_TO_BITS[pred_id], label8.numpy().astype(np.int64))
        y_true.append(cid.numpy()); y_pred.append(pred_id)
        gt = mask[:, 0].numpy() > 0.5
        pr = (torch.sigmoid(seg_logits)[:, 0].cpu().numpy() > 0.5)
        i, d = seg_scores(gt, pr); ious += i; dices += d

    print("\n=== WSCN -- Segmentation (binary defect mask, WSCN-native) ===")
    print(f"  mean IoU: {np.mean(ious)*100:.2f}   Dice: {np.mean(dices)*100:.2f}")

    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    print(f"\n=== WSCN -- 38-way top-1 accuracy: {(y_true == y_pred).mean()*100:.2f} ===")

    print("\n=== WSCN -- Classification, per defect-type ===")
    for name, m in cls_meter.per_class().items():
        print(f"  {name:12s} acc={m['accuracy']:.2f} prec={m['precision']:.2f} "
              f"rec={m['recall']:.2f} f1={m['f1']:.2f}")

    print("\n=== WSCN -- per exact defect combination (Table 9 style) ===")
    combos = cls_meter.per_combination()
    ordered = sorted(combos.items(), key=lambda kv: (kv[1]["n_defects"], kv[0]))
    by_group = {}
    for name, m in ordered:
        by_group.setdefault(m["n_defects"], []).append((name, m))

    rows, all_f1 = [], []
    for n_defects in sorted(by_group):
        group_name = WDP_GROUP_NAMES.get(n_defects, f"{n_defects} defects")
        print(f"\n  -- {group_name} --")
        group_f1, group_acc = [], []
        for name, m in by_group[n_defects]:
            print(f"  {name:16s} n={m['n']:5d} accuracy={m['accuracy']:6.2f} "
                  f"precision={m['precision']:6.2f} recall={m['recall']:6.2f} f1={m['f1']:6.2f}")
            group_f1.append(m["f1"]); group_acc.append(m["accuracy"]); all_f1.append(m["f1"])
            rows.append([group_name, name, m["n"], m["accuracy"], m["precision"], m["recall"], m["f1"]])
        print(f"  {'Avg-' + group_name:16s} accuracy={sum(group_acc)/len(group_acc):6.2f} "
              f"f1={sum(group_f1)/len(group_f1):6.2f}")
        rows.append([group_name, "Avg", "", sum(group_acc) / len(group_acc), "", "",
                     sum(group_f1) / len(group_f1)])

    print(f"\n  WSCN average F1 across all {len(combos)} categories: {sum(all_f1)/len(all_f1):.2f}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "combination", "n", "accuracy", "precision", "recall", "f1"])
            w.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
