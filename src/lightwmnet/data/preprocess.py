"""
Data preprocessing, Section 3.1.

WM38K (a.k.a. MixedWM38, https://github.com/Junliangwangdhu/WaferMap)
ships as a single .npz with:
  arr_0: (N, 52, 52) uint8, 0 = blank, 1 = normal die, 2 = failed/defect die
  arr_1: (N, 8) one-hot multi-label, bit order:
         [Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random]
It does NOT ship pixel-level masks. This module reproduces the paper's
connected-domain-analysis preprocessing (Sec. 3.1) to generate approximate
pixel masks:
  - 8-connectivity (+opening) for Edge-Loc, Edge-Ring, Scratch, Near-full,
    Donut (linear / ring / large patterns).
  - 4-connectivity for Center, Loc, Random (compact / speckled patterns).
  - a minimum connected-component area filter to drop noise pixels.

KNOWN LIMITATION: the raw wafer map only tells us *which* pixels are
defective, not which defect *type* each pixel belongs to. For samples with
a single active label this is unambiguous. For MIXED-defect samples, the
paper doesn't specify how it disambiguates overlapping defect regions
either. As a practical approximation, this implementation assigns the
entire filtered defect region to the *first* active class (by bit order).
This means the generated segmentation targets for mixed samples collapse
multiple defect types onto one pixel-class -- it will under-perform the
paper's true segmentation numbers on mixed defects. It does NOT affect
classification (Table 9/10), which is trained directly against the true
`arr_1` multi-label vector.

If you need faithful multi-class mixed-defect masks, you'll need to add
shape-based heuristics per class (e.g. ring detection near the wafer
border for Edge-Ring, elongated-component detection for Scratch, etc.)
-- happy to help build that next if it matters for your comparison.
"""
from typing import List

import cv2
import numpy as np

CLASS_NAMES: List[str] = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full",
    "Scratch", "Random",
]
EIGHT_CONN_CLASSES = {"Donut", "Edge-Loc", "Edge-Ring", "Near-full", "Scratch"}
FOUR_CONN_CLASSES = {"Center", "Loc", "Random"}

NUM_SEG_CLASSES = len(CLASS_NAMES) + 1  # +1 background


def generate_pixel_mask(wafer_map: np.ndarray, label_bits: np.ndarray,
                         min_area: int = 3) -> np.ndarray:
    """wafer_map: (H, W) with values in {0, 1, 2}.
    label_bits: (8,) 0/1 array, bit order == CLASS_NAMES.
    Returns: (H, W) int64 mask, 0 = background, k = CLASS_NAMES[k-1].
    """
    h, w = wafer_map.shape
    mask = np.zeros((h, w), dtype=np.int64)
    active = np.where(label_bits == 1)[0]
    if len(active) == 0:
        return mask  # normal wafer

    defect = (wafer_map == 2).astype(np.uint8)
    if defect.sum() == 0:
        return mask

    use_eight = any(CLASS_NAMES[i] in EIGHT_CONN_CLASSES for i in active)
    connectivity = 8 if use_eight else 4

    num, labels, stats, _ = cv2.connectedComponentsWithStats(defect, connectivity=connectivity)
    filtered = np.zeros_like(defect)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == lbl] = 1

    if use_eight:
        kernel = np.ones((2, 2), np.uint8)
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, kernel)

    # Approximation for mixed defects: see module docstring.
    mask[filtered == 1] = int(active[0]) + 1
    return mask


def precompute_masks(arr_0: np.ndarray, arr_1: np.ndarray, min_area: int = 3) -> np.ndarray:
    """Vectorised-ish batch wrapper. Returns (N, H, W) int64 array.
    For large N, prefer generating masks lazily per-sample in the Dataset
    (see dataset.py) to avoid holding everything in memory at once.
    """
    n = arr_0.shape[0]
    out = np.zeros_like(arr_0, dtype=np.int64)
    for i in range(n):
        out[i] = generate_pixel_mask(arr_0[i], arr_1[i], min_area=min_area)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Precompute and cache pixel masks for WM38K.")
    parser.add_argument("npz_path", type=str, help="Path to the WM38K .npz file")
    parser.add_argument("out_path", type=str, help="Where to save the cached masks (.npy)")
    parser.add_argument("--min-area", type=int, default=3)
    args = parser.parse_args()

    data = np.load(args.npz_path)
    arr_0, arr_1 = data["arr_0"], data["arr_1"]
    masks = precompute_masks(arr_0, arr_1, min_area=args.min_area)
    np.save(args.out_path, masks)
    print(f"Saved {masks.shape} masks to {args.out_path}")
