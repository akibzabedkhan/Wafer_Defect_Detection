"""
Evaluation script for the GRU baseline. Fully standalone -- does not
import anything from the lightwmnet package, but produces the same
Table 9 style report so results are directly comparable side by side.

Usage:
    python -m gru.evaluate
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from gru.data.dataset import WM38KClassificationDataset
from gru.model import GRUClassifier
from gru.metrics import ClassificationMeter
from gru.paths import DEFAULT_NPZ_PATH, DEFAULT_OUT_DIR

WDP_GROUP_NAMES = {0: "Normal", 1: "WDP1 (single)", 2: "WDP2 (two mixed)",
                    3: "WDP3 (three mixed)", 4: "WDP4 (four mixed)"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-path", type=str, default=str(DEFAULT_NPZ_PATH),
                    help=f"Default: {DEFAULT_NPZ_PATH} (your datasets/MixedWM38.npz)")
    p.add_argument("--img-size", type=int, default=52)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_OUT_DIR / "best.pt"))
    p.add_argument("--test-idx", type=str, default=str(DEFAULT_OUT_DIR / "test_idx.npy"))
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
    ds = WM38KClassificationDataset(args.npz_path, indices=test_idx, img_size=args.img_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    model = GRUClassifier(img_size=args.img_size, hidden_size=args.hidden_size,
                           num_layers=args.num_layers).to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    cls_meter = ClassificationMeter(class_names=ds.class_names)
    for img, label in loader:
        img = img.to(args.device)
        logits = model(img)
        prob = torch.sigmoid(logits).cpu().numpy()
        pred = (prob >= args.cls_threshold).astype(np.int64)
        cls_meter.update(pred, label.numpy().astype(np.int64))

    print("\n=== GRU -- Classification, per defect-type ===")
    for name, m in cls_meter.per_class().items():
        print(f"  {name:12s} acc={m['accuracy']:.2f} prec={m['precision']:.2f} "
              f"rec={m['recall']:.2f} f1={m['f1']:.2f}")

    print("\n=== GRU -- per exact defect combination (Table 9 style) ===")
    combos = cls_meter.per_combination()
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

    print(f"\n  GRU average F1 across all {len(combos)} categories: "
          f"{sum(all_f1)/len(all_f1):.2f}")


if __name__ == "__main__":
    main()
