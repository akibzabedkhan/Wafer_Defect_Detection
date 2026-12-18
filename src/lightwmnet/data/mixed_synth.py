"""
WM38K + WM-811K singles with synthetic mixed-defect wafers for LightWMNet
(additive -- does not modify dataset.py or wm811k.py).

What this does
--------------
* Mirrors SpatialDataload.getWM38KLoaders so LightWMNet trains on the same
  data as the Spatial U-Net. Your Spatial functions are called directly
  (get_holdout_classes, build_training_synthetic_pairs) rather than copied,
  so the 2,000 holdout wafers, the 70/15/15 split and the synthetic training
  wafers are identical.
* WM-811K singles come from the wm811k_singles_52.npz cache, which is built by
  SpatialWm811K.load_wm811k_singles (defect wafers first, then none), so the
  defect rows are in the same order getWM38KLoaders sees -> same split.
* Like getWM38KLoaders, the synthetic wafers are built from ALL non-holdout
  WM38K singles, not only the train slice. Pass synth_from_train_only=True
  (--synth-from-train-only) to restrict them to the train slice.

Masks
-----
The synthetic masks are 8 independent channels (a die can belong to two
defects), but LightWMNet's segmentation head is a 9-way softmax (one class
per die). synth_index_masks() collapses them: where two defects overlap, the
die goes to the class with the smaller region on that wafer, so a small
defect isn't swallowed by a large one. Real wafers keep generate_pixel_mask.
The classification head always gets the true multi-label vector.
"""
import contextlib
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from lightwmnet.paths import PROJECT_ROOT, CHECKPOINTS_DIR, DEFAULT_NPZ_PATH
from lightwmnet.data.preprocess import generate_pixel_mask
from lightwmnet.data.wm811k import DEFAULT_CACHE_PATH, DEFAULT_SPATIAL_DIR, load_wm811k_arrays

DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "lightwmnet_synth"
NUM_DEFECT = 8


@contextlib.contextmanager
def spatial_context(spatial_dir=DEFAULT_SPATIAL_DIR):
    """Makes the Spatial modules importable and runs from the project root,
    since SpatialConfig uses relative paths ('datasets/MixedWM38.npz')."""
    spatial_dir = str(spatial_dir)
    if spatial_dir not in sys.path:
        sys.path.append(spatial_dir)
    prev = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        yield
    finally:
        os.chdir(prev)


def synth_index_masks(masks8):
    """(N, 8, H, W) in {-1, 0, 1} -> (N, H, W) uint8, 0 = background / good die,
    k = CLASS_NAMES[k-1]. Overlapping dies go to the smaller region."""
    pos = masks8 == 1
    area = pos.sum(axis=(2, 3))
    out = np.zeros((len(masks8),) + masks8.shape[2:], dtype=np.uint8)
    for i in range(len(masks8)):
        for c in np.argsort(-area[i], kind="stable"):   # largest first, smallest written last
            if area[i, c]:
                out[i][pos[i, c]] = c + 1
    return out


def build_mixed_pools(npz_path=DEFAULT_NPZ_PATH, cache_path=DEFAULT_CACHE_PATH,
                      spatial_dir=DEFAULT_SPATIAL_DIR, seed=42, pairs_per_combo=100,
                      synth_from_train_only=False):
    """Returns a dict of (wafer_maps int8 (N,52,52), bits uint8 (N,8)) arrays:
        train  -> (maps, bits, index_masks, has_mask)  singles + none + synthetic
        val    -> (maps, bits)                         combined singles
        test   -> (maps, bits)                         combined singles
        mixed  -> (maps, bits)                         real WM38K mixed wafers
    """
    data = np.load(npz_path)
    raw_images, raw_labels = data["arr_0"], data["arr_1"]
    defect_count = raw_labels.sum(axis=1)
    single = np.where(defect_count == 1)[0]
    mixed = np.where(defect_count >= 2)[0]
    none = np.where(defect_count == 0)[0]

    with spatial_context(spatial_dir):
        from SpatialDataload import get_holdout_classes
        _, holdout_idx = get_holdout_classes(seed=42)   # getWM38KLoaders hard-codes 42 too
        wm811k_maps, wm811k_bits = load_wm811k_arrays(cache_path, spatial_dir)
    single = np.setdiff1d(single, holdout_idx)
    print(f"Excluded {len(holdout_idx)} holdout wafers -- single pool now {len(single)}")

    is_defect = wm811k_bits.sum(axis=1) == 1
    wm811k_maps, wm811k_bits = wm811k_maps[is_defect], wm811k_bits[is_defect]

    images = np.concatenate([raw_images[single], wm811k_maps]).astype(np.int8)
    bits = np.concatenate([raw_labels[single], wm811k_bits]).astype(np.uint8)
    print(f"Combined single pool: {len(images)} (WM38K: {len(single)}, WM811K: {len(wm811k_maps)})")

    # Same two stratified splits as getWM38KLoaders
    dominant = np.argmax(bits, axis=1)
    train_idx, temp_idx = train_test_split(
        np.arange(len(images)), test_size=0.30, random_state=seed, stratify=dominant)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=dominant[temp_idx])
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    synth_src = single[train_idx[train_idx < len(single)]] if synth_from_train_only else single
    with spatial_context(spatial_dir):
        from SpatialBenchmark import build_training_synthetic_pairs
        s_maps, s_masks8, s_bits, _ = build_training_synthetic_pairs(
            raw_images[synth_src], raw_labels[synth_src, :NUM_DEFECT].astype(np.float32),
            pairs_per_combo=pairs_per_combo)

    train_maps = np.concatenate([images[train_idx], raw_images[none], s_maps]).astype(np.int8)
    train_bits = np.concatenate([bits[train_idx], raw_labels[none], s_bits]).astype(np.uint8)
    train_masks = np.zeros(train_maps.shape, dtype=np.uint8)
    has_mask = np.zeros(len(train_maps), dtype=bool)
    n_real = len(train_idx) + len(none)
    train_masks[n_real:] = synth_index_masks(s_masks8)
    has_mask[n_real:] = True
    print(f"Final train set: {n_real} real + {len(s_maps)} synthetic = {len(train_maps)}")

    return {
        "train": (train_maps, train_bits, train_masks, has_mask),
        "val": (images[val_idx], bits[val_idx]),
        "test": (images[test_idx], bits[test_idx]),
        "mixed": (raw_images[mixed].astype(np.int8), raw_labels[mixed].astype(np.uint8)),
    }


def _augment(a, flip_h, flip_v, k):
    if flip_h:
        a = a[:, ::-1]
    if flip_v:
        a = a[::-1, :]
    if k:
        a = np.rot90(a, k)
    return np.ascontiguousarray(a)


class MixedPoolDataset(Dataset):
    """Same outputs as WaferArrayDataset: (img (3,H,W) float32 one-hot
    [background, normal, defect], mask (H,W) uint8, bits (8,) float32).

    Rows with has_mask=True (synthetic wafers) use their precomputed index
    mask, flipped/rotated together with the wafer map; the rest derive the
    mask with generate_pixel_mask after augmentation, like WaferArrayDataset."""

    def __init__(self, wafer_maps, bits, masks=None, has_mask=None,
                 augment: bool = False, min_area: int = 3):
        self.wafer_maps, self.bits = wafer_maps, bits
        self.masks, self.has_mask = masks, has_mask
        self.augment, self.min_area = augment, min_area

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, i):
        wm = self.wafer_maps[i].astype(np.int64)
        bits = self.bits[i].astype(np.float32)
        mask = self.masks[i] if self.has_mask is not None and self.has_mask[i] else None

        if self.augment:
            flip_h = torch.rand(1).item() > 0.5
            flip_v = torch.rand(1).item() > 0.5
            k = int(torch.randint(0, 4, (1,)).item())
            wm = _augment(wm, flip_h, flip_v, k)
            if mask is not None:
                mask = _augment(mask, flip_h, flip_v, k)

        if mask is None:
            mask = generate_pixel_mask(wm, bits, min_area=self.min_area)
        img = np.stack([wm == 0, wm == 1, wm == 2], axis=0).astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(mask.astype(np.uint8)), torch.from_numpy(bits)
