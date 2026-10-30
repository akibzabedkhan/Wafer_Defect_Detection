"""
src/eval_cnn_shared.py
Evaluates the CNN trained by train_cnn_shared.py on the SHARED 8:1:1 test split
(3,802 wafers), producing the same Table 9 style report as eval_table9.py.
WDP1 excludes Normal, matching the gru / lstm / lightwmnet / wscn reports.

Usage (from the project root):
    python -m src.cnn.eval_cnn_shared
Outputs in checkpoints/cnn_shared/: test_metrics.json, test_per_combination.csv
"""
import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cnn.config import device, CLASS_NAMES
from src.cnn.dataLoad import loadWM38
from src.cnn.model import buildModel
from src.cnn.table9_metrics import ClassificationMeter

OUT_DIR = "checkpoints/cnn_shared"
CKPT_PATH = os.path.join(OUT_DIR, "best.pt")
TEST_IDX = os.path.join(OUT_DIR, "test_idx.npy")
WDP_GROUP_NAMES = {0: "Normal", 1: "WDP1 (single)", 2: "WDP2 (two mixed)",
                   3: "WDP3 (three mixed)", 4: "WDP4 (four mixed)"}


@torch.no_grad()
def main():
    images, labels = loadWM38()
    test_idx = np.load(TEST_IDX)
    ds = TensorDataset(torch.tensor(images[test_idx]), torch.tensor(labels[test_idx]).float())
    test_loader = DataLoader(ds, batch_size=128, shuffle=False)

    model, _, _ = buildModel()
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    # 8 defect classes only -- drop the 9th 'none' column for combo matching
    meter = ClassificationMeter(class_names=CLASS_NAMES[:8])
    for images_batch, labels_batch in test_loader:
        prob = torch.sigmoid(model(images_batch.to(device))).cpu().numpy()
        pred = (prob >= 0.5).astype(np.int64)
        meter.update(pred[:, :8], labels_batch.numpy().astype(np.int64)[:, :8])

    pred_all, target_all = meter._concat()
    exact = float((pred_all == target_all).all(axis=1).mean()) * 100

    combos = meter.per_combination()
    ordered = sorted(combos.items(), key=lambda kv: (kv[1]["n_defects"], kv[0]))
    by_group = {}
    for name, m in ordered:
        by_group.setdefault(m["n_defects"], []).append((name, m))

    print(f"\n=== CNN (shared split) -- per exact defect combination, n={len(test_idx)} ===")
    group_avg = {}
    for n_defects in sorted(by_group):
        group_name = WDP_GROUP_NAMES.get(n_defects, f"{n_defects} defects")
        print(f"\n  -- {group_name} --")
        for name, m in by_group[n_defects]:
            print(f"  {name:16s} n={m['n']:5d} acc={m['accuracy']:6.2f} "
                  f"precision={m['precision']:6.2f} recall={m['recall']:6.2f} f1={m['f1']:6.2f}")
        rows = [m for _, m in by_group[n_defects]]
        group_avg[group_name] = {"accuracy": float(np.mean([m["accuracy"] for m in rows])),
                                 "f1": float(np.mean([m["f1"] for m in rows]))}
        print(f"  {'Avg-' + group_name:16s} acc={group_avg[group_name]['accuracy']:6.2f} "
              f"f1={group_avg[group_name]['f1']:6.2f}")

    group_avg["All38"] = {"accuracy": float(np.mean([m["accuracy"] for m in combos.values()])),
                          "f1": float(np.mean([m["f1"] for m in combos.values()]))}
    print(f"\n  Average across all {len(combos)} categories: "
          f"acc={group_avg['All38']['accuracy']:.2f} f1={group_avg['All38']['f1']:.2f}")
    print(f"  Exact-match accuracy: {exact:.2f}")

    with open(os.path.join(OUT_DIR, "test_metrics.json"), "w") as f:
        json.dump({"n_test": int(len(test_idx)), "exact_match": exact,
                   "group_avg": group_avg, "combo_metrics": combos}, f, indent=1)
    with open(os.path.join(OUT_DIR, "test_per_combination.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["combination", "n_defects", "support", "accuracy", "precision", "recall", "f1"])
        for name, m in ordered:
            w.writerow([name, m["n_defects"], m["n"], m["accuracy"], m["precision"], m["recall"], m["f1"]])
    print(f"\nSaved results to {OUT_DIR} (test_metrics.json, test_per_combination.csv)")


if __name__ == "__main__":
    main()
