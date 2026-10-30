import numpy as np
from sklearn.metrics import precision_recall_fscore_support

import os, sys
sys.path.append(os.path.dirname(__file__))
from segmentConfig import WM38_CLASS_NAMES


def wafer_metrics_9(wafer_preds8, labels9):
    """
    Wafer-level metrics over all 9 classes (8 defects + None).

    wafer_preds8 : [N, 8] 0/1 predictions for the 8 defect classes
    labels9      : [N, 9] ground truth, None in column 8

    None is *derived* for the prediction side: a wafer is predicted None
    when none of the 8 defect outputs fired. The ground-truth None column
    already comes from the loader.

    Avg-WDP1 averages all 9 rows (Normal + 8 singles), which is how the
    paper's Table 9 Avg-WDP1 is computed (e.g. DCNet 91.95 = mean of 9 rows).
    """
    wafer_preds8 = np.asarray(wafer_preds8).astype(int)
    labels9 = np.asarray(labels9).astype(int)

    pred_none = (wafer_preds8.sum(axis=1, keepdims=True) == 0).astype(int)
    preds9 = np.hstack([wafer_preds8, pred_none])

    p, r, f, sup = precision_recall_fscore_support(
        labels9, preds9, average=None, zero_division=0
    )
    per_class = {
        name: {'precision': float(p[i]), 'recall': float(r[i]),
               'f1': float(f[i]), 'support': int(sup[i])}
        for i, name in enumerate(WM38_CLASS_NAMES)
    }
    avg_wdp1 = {'precision': float(p.mean()), 'recall': float(r.mean()),
                'f1': float(f.mean())}
    class_accuracy = {
        name: float((preds9[:, i] == labels9[:, i]).mean())
        for i, name in enumerate(WM38_CLASS_NAMES)
    }
    return preds9, labels9, per_class, avg_wdp1, class_accuracy
