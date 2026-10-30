"""
src/table9_metrics.py
Classification metrics for the 5-layer CNN, matching gru/metrics.py's
ClassificationMeter so Table 9 output is directly comparable across models.
Adds per-combination accuracy (missing in the GRU version).
"""
import numpy as np


class ClassificationMeter:
    def __init__(self, class_names):
        self.class_names = list(class_names)  # 8 defect classes, no 'none'
        self.num_classes = len(class_names)
        self.preds = []
        self.targets = []

    def update(self, pred_binary, target_binary):
        self.preds.append(pred_binary)
        self.targets.append(target_binary)

    def _concat(self):
        return np.concatenate(self.preds, axis=0), np.concatenate(self.targets, axis=0)

    @staticmethod
    def _prf1(pred, target):
        tp = np.logical_and(pred == 1, target == 1).sum()
        fp = np.logical_and(pred == 1, target == 0).sum()
        fn = np.logical_and(pred == 0, target == 1).sum()
        tn = np.logical_and(pred == 0, target == 0).sum()
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        acc = (tp + tn) / (tp + fp + fn + tn + 1e-12)
        return acc, precision, recall, f1

    def per_class(self):
        pred, target = self._concat()
        out = {}
        for i, name in enumerate(self.class_names):
            acc, p, r, f1 = self._prf1(pred[:, i], target[:, i])
            out[name] = {"accuracy": acc * 100, "precision": p * 100,
                          "recall": r * 100, "f1": f1 * 100}
        return out

    def per_combination(self, short_names=None):
        if short_names is None:
            short_names = {
                "Center": "C", "Donut": "D", "Edge-Loc": "EL", "Edge-Ring": "ER",
                "Loc": "L", "Near-full": "NF", "Scratch": "S", "Random": "R",
            }
        pred, target = self._concat()

        combos = {}
        for i in range(len(target)):
            key = tuple(int(v) for v in target[i])
            combos.setdefault(key, []).append(i)

        results = {}
        for key, idxs in combos.items():
            active = [j for j, v in enumerate(key) if v == 1]
            name = "Normal" if not active else "+".join(
                short_names.get(self.class_names[j], self.class_names[j]) for j in active
            )
            key_arr = np.array(key)
            pred_is_combo = np.all(pred == key_arr, axis=1)
            target_is_combo = np.all(target == key_arr, axis=1)

            tp = int(np.logical_and(pred_is_combo, target_is_combo).sum())
            fp = int(np.logical_and(pred_is_combo, ~target_is_combo).sum())
            fn = int(np.logical_and(~pred_is_combo, target_is_combo).sum())
            tn = int(np.logical_and(~pred_is_combo, ~target_is_combo).sum())

            precision = tp / (tp + fp + 1e-12)
            recall = tp / (tp + fn + 1e-12)
            f1 = 2 * precision * recall / (precision + recall + 1e-12)
            accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-12)

            results[name] = {
                "n": len(idxs), "n_defects": sum(key),
                "accuracy": accuracy * 100,
                "precision": precision * 100, "recall": recall * 100, "f1": f1 * 100,
            }
        return results