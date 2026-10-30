"""
Wafer-level metrics for WM-811K (single-defect + None), numpy only.

Predictions are the model's thresholded 8-bit multi-label output. A wafer is
decoded as:
    no bit set   -> "None"
    one bit set  -> that defect class
    2+ bits set  -> "multi" (counts as wrong for every class; never correct)

Two F1 conventions are reported so you can line them up with either source:

  F1 (exact)   one-vs-rest F1 over the 9 exact label vectors (8 singles + None).
               This is how Table 9 defines per-row F1, and the mean over the 9
               rows is the paper's "Avg-WDP1" (checked: for DenseNet the nine
               WDP1 rows incl. Normal average to 98.54, the paper's Avg-WDP1).
  F1 (bitwise) per-bit F1 like sklearn.classification_report on the 8 bits
               (what your evaluate_wm811k prints). None has no bit, so its
               bitwise F1 is the same as its exact F1.

Headline numbers:
  macro_f1_9        mean exact F1 over 9 classes  -> compare to Table 9 Avg-WDP1
  macro_f1_bitwise8 mean bitwise F1 over 8 bits   -> compare to your other WM811K runs
  accuracy          exact-match wafer accuracy (= 9-class accuracy)
  balanced_accuracy mean per-class recall (robust to the ~85% None majority)
"""
import numpy as np

SHORT = {"Center": "C", "Donut": "D", "Edge-Loc": "EL", "Edge-Ring": "ER", "Loc": "L",
         "Near-full": "NF", "Scratch": "S", "Random": "R", "None": "None"}


def _decode(bits):
    k = bits.shape[1]
    s = bits.sum(axis=1)
    return np.where(s == 0, k, np.where(s == 1, bits.argmax(axis=1), -1))


def wafer_metrics(pred_bits, true_bits, class_names):
    pred_bits = np.asarray(pred_bits).astype(bool)
    true_bits = np.asarray(true_bits).astype(bool)
    names = list(class_names) + ["None"]
    c = len(names)

    p, t = _decode(pred_bits), _decode(true_bits)
    ok = t >= 0
    p, t, pb, tb = p[ok], t[ok], pred_bits[ok], true_bits[ok]

    conf = np.zeros((c, c + 1), dtype=np.int64)          # rows: true, cols: pred (+ "multi")
    np.add.at(conf, (t, np.where(p < 0, c, p)), 1)

    tp = np.diag(conf[:, :c]).astype(np.float64)
    support = conf.sum(axis=1).astype(np.float64)
    pred_cnt = conf[:, :c].sum(axis=0).astype(np.float64)
    prec = tp / np.maximum(pred_cnt, 1)
    rec = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(2 * tp + (pred_cnt - tp) + (support - tp), 1)

    btp = (pb & tb).sum(axis=0).astype(np.float64)
    bfp = (pb & ~tb).sum(axis=0).astype(np.float64)
    bfn = (~pb & tb).sum(axis=0).astype(np.float64)
    bit_f1 = 2 * btp / np.maximum(2 * btp + bfp + bfn, 1)
    micro = 2 * btp.sum() / max(2 * btp.sum() + bfp.sum() + bfn.sum(), 1)

    has = support > 0
    return {
        "names": names,
        "support": support.astype(int).tolist(),
        "precision": prec.tolist(), "recall": rec.tolist(),
        "f1_exact": f1.tolist(),
        "f1_bitwise": np.concatenate([bit_f1, f1[-1:]]).tolist(),
        "macro_f1_9": float(f1[has].mean()),
        "macro_f1_bitwise8": float(bit_f1.mean()),
        "micro_f1_bitwise8": float(micro),
        "accuracy": float((p == t).mean()),
        "balanced_accuracy": float(rec[has].mean()),
        "n_multi_pred": int((p < 0).sum()),
        "n": int(len(t)),
        "confusion": conf.tolist(),
    }


def format_report(m, title="Wafer-level metrics"):
    names = m["names"]
    lines = [f"\n=== {title} (n={m['n']}) ===",
             f"{'Class':<11}{'Support':>8}{'Prec':>8}{'Rec':>8}{'F1(exact)':>11}{'F1(bit)':>9}",
             "-" * 55]
    for i, nme in enumerate(names):
        lines.append(f"{nme:<11}{m['support'][i]:>8}{100 * m['precision'][i]:>8.2f}"
                     f"{100 * m['recall'][i]:>8.2f}{100 * m['f1_exact'][i]:>11.2f}"
                     f"{100 * m['f1_bitwise'][i]:>9.2f}")
    lines += ["-" * 55,
              f"Accuracy (exact-match, 9-class) : {100 * m['accuracy']:.2f}",
              f"Balanced accuracy (mean recall) : {100 * m['balanced_accuracy']:.2f}",
              f"Macro F1, 9 classes incl. None  : {100 * m['macro_f1_9']:.2f}   <- Table 9 'Avg-WDP1' analogue",
              f"Macro F1, 8 defect bits         : {100 * m['macro_f1_bitwise8']:.2f}   <- matches evaluate_wm811k",
              f"Micro F1, 8 defect bits         : {100 * m['micro_f1_bitwise8']:.2f}",
              f"Wafers predicted multi-defect   : {m['n_multi_pred']} ({100 * m['n_multi_pred'] / max(m['n'], 1):.2f}%)"]

    short = [SHORT[n] for n in names] + ["multi"]
    lines.append("\nConfusion matrix (rows = true, cols = predicted):")
    lines.append(f"{'':<7}" + "".join(f"{s:>7}" for s in short))
    for i, row in enumerate(m["confusion"]):
        lines.append(f"{short[i]:<7}" + "".join(f"{v:>7}" for v in row))
    return "\n".join(lines)
