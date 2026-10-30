"""
Per-combination wafer metrics for the 38K segmentation U-Net (numpy only).

Differences vs segmentTrain.compute_per_combination_metrics:
  * adds one-vs-rest ACCURACY per combination (same definition as the
    LightWMNet / WSCN meter: (TP+TN)/N), plus TP/FP/FN counts;
  * WDP groups are reported BOTH ways: Normal excluded (the old behaviour,
    "WDP1" = 8 singles) and Normal included, which is how the paper's Table 9
    computes Avg-WDP1 (9 rows). WDP2-4 are unaffected.
Precision / recall / F1 use exactly the same definitions as the original.
"""
import numpy as np

# Verbatim copy of segmentTrain.FIXED_COMBOS (kept here so this file needs no torch).
FIXED_COMBOS = [()]
FIXED_COMBOS += [(i,) for i in range(8)]
FIXED_COMBOS += [
    (0,2),(0,3),(0,4),(0,6),(1,2),(1,3),(1,4),(1,6),
    (2,4),(2,6),(3,4),(3,6),(4,6)
]
FIXED_COMBOS += [
    (0,2,4),(0,2,6),(0,3,4),(0,3,6),(0,4,6),
    (1,2,4),(1,2,6),(1,3,4),(1,3,6),(1,4,6),
    (2,4,6),(3,4,6)
]
FIXED_COMBOS += [
    (0,2,4,6),(0,3,4,6),(1,2,4,6),(1,3,4,6)
]


def combo_name(idx_tuple, class_names):
    return "+".join(class_names[i] for i in idx_tuple) if idx_tuple else "None"


def per_combination_metrics(wafer_preds, wafer_targets, class_names):
    """wafer_preds / wafer_targets: (N, 8) 0/1 arrays.
    Returns (combo_metrics, group_avg). combo_metrics: {name: dict}, in FIXED_COMBOS order."""
    wafer_preds = np.asarray(wafer_preds).astype(int)
    wafer_targets = np.asarray(wafer_targets).astype(int)
    N = len(wafer_targets)

    # Encode each wafer's 8-bit vector as an integer for fast exact-combination matching.
    weights = 1 << np.arange(8)
    true_code = (wafer_targets * weights).sum(axis=1)
    pred_code = (wafer_preds * weights).sum(axis=1)

    combo_metrics, order = {}, []
    for idx in FIXED_COMBOS:
        code = int(sum(1 << i for i in idx))
        t, p = true_code == code, pred_code == code
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        tn = N - tp - fp - fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        name = combo_name(idx, class_names)
        combo_metrics[name] = {
            "n_defects": len(idx), "support": int(t.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / max(N, 1),
        }
        order.append(name)

    def avg(names):
        ms = [combo_metrics[n] for n in names]
        return {k: float(np.mean([m[k] for m in ms])) for k in ("precision", "recall", "f1", "accuracy")} \
               | {"n_combos": len(ms)}

    group_avg = {}
    for k in (1, 2, 3, 4):
        group_avg[f"WDP{k}"] = avg([n for n in order if combo_metrics[n]["n_defects"] == k])
    group_avg["WDP1+Normal"] = avg([n for n in order if combo_metrics[n]["n_defects"] <= 1])
    group_avg["All38"] = avg(order)
    return combo_metrics, group_avg


def format_combo_report(combo_metrics, group_avg, title):
    lines = [f"\n=== {title} ==="]
    lines.append("\nWDP group averages (Normal excluded from WDP1, as in the original script;")
    lines.append("'WDP1+Normal' is the paper's Table 9 definition of Avg-WDP1):")
    lines.append(f"{'Group':<13}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Accuracy':>10}{'#Combos':>9}")
    lines.append("-" * 62)
    for key in ("WDP1", "WDP1+Normal", "WDP2", "WDP3", "WDP4", "All38"):
        g = group_avg[key]
        lines.append(f"{key:<13}{g['precision']:>10.4f}{g['recall']:>10.4f}{g['f1']:>10.4f}"
                     f"{g['accuracy']:>10.4f}{g['n_combos']:>9d}")
    lines.append("\nPer-combination metrics (Table 9 style):")
    lines.append(f"{'Combo':<30}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Accuracy':>10}{'Support':>9}")
    lines.append("-" * 79)
    for name, m in combo_metrics.items():
        lines.append(f"{name:<30}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}"
                     f"{m['accuracy']:>10.4f}{m['support']:>9d}")
    return "\n".join(lines)
