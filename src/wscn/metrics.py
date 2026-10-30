"""
Classification metrics -- copied verbatim from the (patched, per-combination
accuracy) lightwmnet/metrics.py so WSCN reports are computed by *exactly* the
same code as LightWMNet / LSTM / GRU. Standalone: imports nothing from the
other packages.
"""
import numpy as np


class ClassificationMeter:
    def __init__(self, class_names, wdp_groups=None):
        """class_names: list of 8 defect-type names (bit order of labels).
        wdp_groups: optional dict name -> list[int] mapping WDP1..4 group
            names to sample indices, filled in after all updates via
            `finalize_groups`. If not provided, only overall / per-class
            metrics are computed.
        """
        self.class_names = list(class_names)
        self.num_classes = len(class_names)
        self.preds = []   # list of (N, C) binary arrays
        self.targets = []

    def update(self, pred_binary, target_binary):
        """pred_binary, target_binary: (N, C) 0/1 numpy arrays."""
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

    def macro(self, indices=None):
        """Macro-averaged metrics, optionally restricted to a subset of
        sample indices (e.g. one WDP group)."""
        pred, target = self._concat()
        if indices is not None:
            pred, target = pred[indices], target[indices]
        accs, precs, recs, f1s = [], [], [], []
        for i in range(self.num_classes):
            acc, p, r, f1 = self._prf1(pred[:, i], target[:, i])
            accs.append(acc); precs.append(p); recs.append(r); f1s.append(f1)
        return {
            "accuracy": float(np.mean(accs)) * 100,
            "precision": float(np.mean(precs)) * 100,
            "recall": float(np.mean(recs)) * 100,
            "f1": float(np.mean(f1s)) * 100,
        }

    def exact_match_accuracy(self, indices=None):
        pred, target = self._concat()
        if indices is not None:
            pred, target = pred[indices], target[indices]
        return float((pred == target).all(axis=1).mean()) * 100

    def group_by_num_defects(self):
        """Returns {n_defects (int) -> sample indices} using the *target*
        label cardinality, matching the WDP1/2/3/4 split used in Table 9."""
        _, target = self._concat()
        n_active = target.sum(axis=1)
        groups = {}
        for n in np.unique(n_active):
            groups[int(n)] = np.where(n_active == n)[0]
        return groups

    def per_combination(self, short_names=None):
        """Per-exact-label-combination precision/recall/F1, matching each
        individual row of Table 9 (e.g. 'C+EL', 'D+ER+L+S'), not just
        per-bit or per-WDP-group.

        A "combination" is treated as its own class: TP = predicted vector
        exactly equals this combination AND target does too; FP = predicted
        equals it but target doesn't; FN = target equals it but predicted
        doesn't. This is the standard one-vs-rest multiclass F1 applied to
        each unique label pattern actually present in your data.

        short_names: optional dict mapping full class_names -> abbreviation
            (defaults to Center->C, Donut->D, Edge-Loc->EL, Edge-Ring->ER,
            Loc->L, Near-full->NF, Scratch->S, Random->R, matching the
            paper's D/EL/ER/L/S style naming).
        """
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
            tn = len(pred) - tp - fp - fn
            precision = tp / (tp + fp + 1e-12)
            recall = tp / (tp + fn + 1e-12)
            f1 = 2 * precision * recall / (precision + recall + 1e-12)
            # One-vs-rest accuracy: correct on this combo's presence/absence
            # over ALL test wafers, not just the ones where it's the true
            # label. With ~38 combos this is dominated by the (tp+tn) wafers
            # that correctly do NOT match, so it stays high (>95%) even for
            # combos the model gets wrong on their own support -- read it
            # alongside precision/recall/F1, not as a substitute for them.
            accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-12)
            results[name] = {
                "n": len(idxs), "n_defects": sum(key),
                "accuracy": accuracy * 100,
                "precision": precision * 100, "recall": recall * 100, "f1": f1 * 100,
            }
        return results
