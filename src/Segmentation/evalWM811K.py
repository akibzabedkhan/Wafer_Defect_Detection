"""
Evaluate saved WM811K checkpoints (no retraining) and print a Table 9-style
summary: per-class wafer F1 for all 9 rows (Normal/None + 8 singles) + Avg-WDP1.

Usage (from the same folder you trained in, so checkpoints/ resolves):
    python evalWM811K.py            # both models
    python evalWM811K.py seg        # seg-only U-Net
    python evalWM811K.py segclass   # seg + classification head
"""
import os
import sys
import torch

sys.path.append(os.path.dirname(__file__))
from segmentConfig import CHECKPOINT_DIR, WM38_CLASS_NAMES, device
from segmentDataloadWM811K import getWM811KSegmentationLoaders

SEED = 42  # must match the seed used in training so the test split is identical


def print_table9(title, metrics):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(f"{'Defect type':<12} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Support':>8}")
    print("-" * 46)
    for name in WM38_CLASS_NAMES:
        m = metrics['wafer_per_class'][name]
        label = "Normal" if name == "None" else name
        print(f"{label:<12} {m['precision']*100:>7.2f} {m['recall']*100:>7.2f} "
              f"{m['f1']*100:>7.2f} {m['support']:>8d}")
    a = metrics['avg_wdp1']
    print("-" * 46)
    print(f"{'Avg-WDP1':<12} {a['precision']*100:>7.2f} {a['recall']*100:>7.2f} "
          f"{a['f1']*100:>7.2f}")


def run_seg(test_loader):
    from segmentModel import buildSegModel
    from segmentTrainWM811K import evaluate_wm811k, WM811K_SEG_CHECKPOINT_NAME

    model, criterion, _ = buildSegModel()
    path = os.path.join(CHECKPOINT_DIR, WM811K_SEG_CHECKPOINT_NAME)
    model.load_state_dict(torch.load(path, map_location=device))
    _, metrics = evaluate_wm811k(model, test_loader, criterion)
    print_table9("WM811K — seg-only U-Net", metrics)


def run_segclass(test_loader):
    from segmentModelClassify import buildSegClassModel
    from segmentTrainClassifyWM811K import evaluate_wm811k, WM811K_SEGCLASS_CHECKPOINT_NAME

    model, seg_crit, class_crit, _ = buildSegClassModel()
    path = os.path.join(CHECKPOINT_DIR, WM811K_SEGCLASS_CHECKPOINT_NAME)
    model.load_state_dict(torch.load(path, map_location=device))
    _, metrics = evaluate_wm811k(model, test_loader, seg_crit, class_crit)
    print_table9("WM811K — seg + classification head", metrics)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    _, test_loader, _, _ = getWM811KSegmentationLoaders(random_state=SEED)
    if which in ("seg", "both"):
        run_seg(test_loader)
    if which in ("segclass", "both"):
        run_segclass(test_loader)
