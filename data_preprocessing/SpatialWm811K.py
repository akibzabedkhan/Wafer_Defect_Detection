"""
SpatialWM811K.py
Loads and normalizes WM811K.pkl into the same format as WM38K:
images [N, 52, 52] with values {0,1,2}, and one-hot labels matching WM38K_classes order.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM811K_data, WM38K_classes, image_size

num_defect_classes = len(WM38K_classes) - 1  # 8


def extract_failure_type(cell):
    """
    WM811K failureType cells are nested arrays from the MATLAB conversion:
    unlabeled -> [] (empty), labeled -> [['Center']] etc.
    Returns the string label, or None if unlabeled.
    """
    arr = np.array(cell)
    flat = arr.flatten()
    if flat.size == 0:
        return None
    return str(flat[0])


def resize_wafer_map(wafer_map, size=image_size):
    """
    Nearest-neighbor resize to preserve categorical values {0,1,2}.
    order=0 avoids interpolating between categories.
    """
    h, w = wafer_map.shape
    resized = zoom(wafer_map, (size / h, size / w), order=0)
    return np.clip(np.round(resized), 0, 2).astype(np.int8)


def load_wm811k_singles():
    """
    Returns:
        defect_images  : [N, 52, 52]
        defect_labels  : [N, 8] one-hot, matches WM38K_classes[:8] order
        none_images    : [M, 52, 52]
        none_labels    : [M, 8] all-zero (no defect present)
    """
    print("Loading WM811K...")
    df = pd.read_pickle(WM811K_data)

    defect_images, defect_labels = [], []
    none_images, none_labels = [], []

    class_to_idx = {name: i for i, name in enumerate(WM38K_classes[:num_defect_classes])}

    skipped_unlabeled = 0
    skipped_bad_shape = 0

    for _, row in df.iterrows():
        label = extract_failure_type(row['failureType'])
        if label is None:
            skipped_unlabeled += 1
            continue

        wafer_map = row['waferMap']
        if wafer_map.ndim != 2 or wafer_map.shape[0] < 2 or wafer_map.shape[1] < 2:
            skipped_bad_shape += 1
            continue

        resized = resize_wafer_map(wafer_map)

        if label == 'none':
            none_images.append(resized)
            none_labels.append(np.zeros(num_defect_classes, dtype=np.float32))
        elif label in class_to_idx:
            vec = np.zeros(num_defect_classes, dtype=np.float32)
            vec[class_to_idx[label]] = 1.0
            defect_images.append(resized)
            defect_labels.append(vec)
        # else: unexpected label string, silently skip

    print(f"WM811K: {len(defect_images)} single-defect wafers, "
          f"{len(none_images)} none wafers "
          f"(skipped {skipped_unlabeled} unlabeled, {skipped_bad_shape} bad-shape)")

    return (
        np.stack(defect_images) if defect_images else np.empty((0, image_size, image_size), dtype=np.int8),
        np.stack(defect_labels) if defect_labels else np.empty((0, num_defect_classes), dtype=np.float32),
        np.stack(none_images) if none_images else np.empty((0, image_size, image_size), dtype=np.int8),
        np.stack(none_labels) if none_labels else np.empty((0, num_defect_classes), dtype=np.float32),
    )