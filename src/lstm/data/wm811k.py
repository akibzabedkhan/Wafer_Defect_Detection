"""
WM-811K data layer for the LSTM baseline. Standalone -- no import from
lightwmnet, gru, or the segment* U-Net packages.

Why this exists (rather than reusing dataset.make_splits): this package's
WM38K split is an unstratified random permutation over the whole npz.
WM-811K is ~85% "None", so an unstratified split risks uneven None/defect
ratios between train/val/test, and this package's numbers wouldn't be
comparable to your other WM-811K runs. This module instead reproduces the
SAME stratified 80/20 test split (seed 42, stratified on the 9-way dominant
class) used by segmentDataloadWM811K.getWM811KSegmentationLoaders and by
lightwmnet/data/wm811k.py, so all three are evaluated on identical held-out
test wafers.

Sourcing: identical to lightwmnet/data/wm811k.py -- pulls from your existing
SpatialWm811K.load_wm811k_singles() (52x52, nearest-neighbor resize) and
caches to an .npz so the slow pickle/iterrows pass only happens once. If
you already built the cache via lightwmnet or the segment* scripts, point
--cache-path at that same file to skip rebuilding it here.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from lstm.paths import SRC_DIR, DATASETS_DIR, CHECKPOINTS_DIR

CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
NAMES9 = CLASS_NAMES + ["None"]

DEFAULT_SPATIAL_DIR = SRC_DIR / "SpatialSegment"
DEFAULT_CACHE_PATH = DATASETS_DIR / "wm811k_singles_52.npz"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "lstm_wm811k"

EXPECTED_COUNTS = {
    "Center": 4294, "Donut": 555, "Edge-Loc": 5189, "Edge-Ring": 9680,
    "Loc": 3593, "Near-full": 149, "Scratch": 1193, "Random": 866,
    "None": 147431,
}


def class_index(bits: np.ndarray) -> np.ndarray:
    s = bits.sum(axis=1)
    return np.where(s == 0, bits.shape[1], np.where(s == 1, bits.argmax(axis=1), -1))


def load_wm811k_arrays(cache_path=DEFAULT_CACHE_PATH, spatial_dir=DEFAULT_SPATIAL_DIR, rebuild=False):
    """Returns wafer_maps (N,52,52) int8 in {0,1,2}, bits (N,8) uint8."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        d = np.load(cache_path)
        wafer_maps, bits = d["images"], d["labels"]
        print(f"[lstm/wm811k] loaded cache {cache_path}  ({len(wafer_maps)} wafers)")
    else:
        if str(spatial_dir) not in sys.path:
            sys.path.append(str(spatial_dir))
        try:
            from SpatialWm811K import load_wm811k_singles
        except ImportError as e:
            raise ImportError(
                f"Couldn't import SpatialWm811K from {spatial_dir}.\n"
                "Pass --spatial-dir <folder with SpatialWm811K.py / SpatialConfig.py>, "
                "or --cache-path pointing at an .npz already built by another package."
            ) from e
        di, dl, ni, nl = load_wm811k_singles()
        wafer_maps = np.concatenate([di, ni], axis=0).astype(np.int8)
        bits = np.concatenate([dl, nl], axis=0).astype(np.uint8)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, images=wafer_maps, labels=bits)
        print(f"[lstm/wm811k] built and cached -> {cache_path}")

    assert wafer_maps.ndim == 3 and bits.shape == (len(wafer_maps), 8), \
        f"unexpected shapes {wafer_maps.shape} / {bits.shape}"
    _check_class_counts(bits)
    return wafer_maps, bits


def _check_class_counts(bits: np.ndarray):
    cls = class_index(bits)
    counts = np.bincount(cls[cls >= 0], minlength=9)
    mismatch = [n for k, n in enumerate(NAMES9) if counts[k] != EXPECTED_COUNTS[n]]
    print(f"\n{'Class':<10}{'count':>9}{'expected':>10}")
    for k, name in enumerate(NAMES9):
        flag = "  <-- differs" if name in mismatch else ""
        print(f"{name:<10}{counts[k]:>9}{EXPECTED_COUNTS[name]:>10}{flag}")
    if mismatch:
        print(f"\n[lstm/wm811k] WARNING: counts differ from published WM-811K for {mismatch}. "
              "Check SpatialConfig's WM38K_classes strings/order if a class is near 0.\n")


def make_wm811k_splits(bits: np.ndarray, seed: int = 42, test_split: float = 0.2,
                       val_frac_of_train: float = 0.125):
    """Same stratified test split as segmentDataloadWM811K / lightwmnet's
    wm811k.py. Returns (train_idx, val_idx, test_idx)."""
    cls = class_index(bits)
    idx = np.arange(len(bits))
    idx_trainval, idx_test = train_test_split(idx, test_size=test_split, random_state=seed, stratify=cls)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=val_frac_of_train,
                                          random_state=seed, stratify=cls[idx_trainval])
    return idx_train, idx_val, idx_test


def build_train_sampler(train_bits: np.ndarray, mode: str = "legacy", num_samples: int = None):
    """Same three policies as lightwmnet/data/wm811k.py. mode="legacy"
    reproduces make_weighted_sampler from segmentDataload.py (None wafers
    get min(class_weights) -> ~66% None per epoch on WM-811K). "none"
    returns None (caller shuffles normally)."""
    n = len(train_bits)
    num_samples = num_samples or n
    if mode == "none":
        return None, "shuffle"
    if mode == "legacy":
        cw = 1.0 / train_bits.sum(axis=0).clip(min=1)
        active = train_bits.astype(bool)
        w = np.where(active.any(axis=1), (active * cw).max(axis=1), cw.min())
    else:
        cls = class_index(train_bits)
        counts = np.bincount(cls, minlength=9).clip(min=1).astype(np.float64)
        w = (1.0 / counts if mode == "balanced" else 1.0 / np.sqrt(counts))[cls]
    cls = class_index(train_bits)
    frac = np.bincount(cls, weights=w, minlength=9) / w.sum()
    desc = " ".join(f"{NAMES9[k]}={100 * frac[k]:.1f}%" for k in range(9))
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                    num_samples=num_samples, replacement=True)
    return sampler, f"{mode}: expected epoch mix -> {desc}"


class WM811KClassificationDataset(Dataset):
    """Returns (img (3,S,S) float32 one-hot [background, normal, defect],
    label (8,) float32). Native 52x52 upsampled via nearest-neighbor to
    img_size, same encoding as WM38KClassificationDataset so LSTMClassifier
    is unmodified between the two datasets."""

    def __init__(self, wafer_maps, bits, indices, img_size: int = 52):
        self.wafer_maps, self.bits = wafer_maps, bits
        self.indices = np.asarray(indices)
        self.img_size = img_size
        self.class_names = CLASS_NAMES

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = self.wafer_maps[idx].astype(np.int64)
        label = self.bits[idx].astype(np.float32)

        img = np.stack([(wm == 0), (wm == 1), (wm == 2)], axis=0).astype(np.float32)
        img_t = torch.from_numpy(img).unsqueeze(0)
        if self.img_size != img.shape[-1]:
            img_t = torch.nn.functional.interpolate(img_t, size=(self.img_size, self.img_size), mode="nearest")
        img_t = img_t.squeeze(0)

        return img_t, torch.from_numpy(label)
