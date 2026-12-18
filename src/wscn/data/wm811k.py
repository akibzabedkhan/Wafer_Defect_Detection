"""
WM-811K data layer for WSCN (additive). Loader / cache / split / sampler code is copied from
lightwmnet/data/wm811k.py so the cache file, TEST wafers and sampling policies are IDENTICAL
to your LightWMNet WM-811K run. Only the Dataset class at the bottom is WSCN-specific.

What this does
--------------
* Sources the 52x52 single-defect + "none" wafers from your existing
  SpatialWm811K.load_wm811k_singles() (so the resize policy is *identical* to
  the one your U-Net runs use), and caches the result to an .npz so the slow
  pickle + iterrows pass only happens once.
* Reproduces your split protocol: the 80/20 stratified split uses the same
  call as getWM811KSegmentationLoaders (same array order: defect wafers
  first, then none; stratified on the 9-way dominant class; random_state=seed),
  so the TEST set matches your other models. A validation set is then carved
  out of the TRAIN portion only (12.5% of train = 10% of everything, i.e. the
  paper's 8:1:1), so checkpoint selection never touches the test wafers.
* Provides the sampling policies (including a bit-for-bit copy of your
  make_weighted_sampler as mode "legacy").

Label convention (same as the rest of the package and your segmentConfig):
    bits (N, 8) = [Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random]
    "None" == all-zero row.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler, RandomSampler
from sklearn.model_selection import train_test_split

from wscn.paths import SRC_DIR, DATASETS_DIR, CHECKPOINTS_DIR
from wscn.data.dataset import CLASS_NAMES, _IMAGE_COLORS, _nearest, _HAS_CV2

if _HAS_CV2:
    import cv2

# Assumes your layout: src/SpatialSegment/SpatialWm811K.py (inferred from the
# sys.path line in segmentDtaloadWM811K.py). Override with --spatial-dir.
DEFAULT_SPATIAL_DIR = SRC_DIR / "SpatialSegment"
DEFAULT_CACHE_PATH = DATASETS_DIR / "wm811k_singles_52.npz"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "wscn_wm811k"

# Published labeled-set counts for WM-811K. Only used to catch a class-name /
# class-order mismatch in SpatialConfig (the loader silently skips unknown labels).
EXPECTED_COUNTS = {
    "Center": 4294, "Donut": 555, "Edge-Loc": 5189, "Edge-Ring": 9680,
    "Loc": 3593, "Near-full": 149, "Scratch": 1193, "Random": 866,
    "None": 147431,
}
NAMES9 = list(CLASS_NAMES) + ["None"]


def class_index(bits: np.ndarray) -> np.ndarray:
    """(N, 8) bits -> (N,) class id in 0..8 (8 == None). Rows with >1 active
    bit (never in WM-811K) get -1."""
    s = bits.sum(axis=1)
    return np.where(s == 0, bits.shape[1], np.where(s == 1, bits.argmax(axis=1), -1))


# ------------------------------------------------------------------ loading
def load_wm811k_arrays(cache_path=DEFAULT_CACHE_PATH, spatial_dir=DEFAULT_SPATIAL_DIR,
                       rebuild: bool = False):
    """Returns wafer_maps (N,52,52) int8 in {0,1,2}, bits (N,8) uint8."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        d = np.load(cache_path)
        wafer_maps, bits = d["images"], d["labels"]
        print(f"[wm811k] loaded cache {cache_path}  ({len(wafer_maps)} wafers)")
    else:
        if str(spatial_dir) not in sys.path:
            sys.path.append(str(spatial_dir))
        try:
            from SpatialWm811K import load_wm811k_singles
        except ImportError as e:
            raise ImportError(
                f"Couldn't import SpatialWm811K from {spatial_dir}.\n"
                "Pass --spatial-dir <folder containing SpatialWm811K.py and SpatialConfig.py>."
            ) from e
        # NOTE: SpatialConfig.WM811K_data may be a *relative* path, so run this
        # from the same working directory you use for your other WM811K scripts.
        di, dl, ni, nl = load_wm811k_singles()
        wafer_maps = np.concatenate([di, ni], axis=0).astype(np.int8)   # defect first, then none
        bits = np.concatenate([dl, nl], axis=0).astype(np.uint8)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, images=wafer_maps, labels=bits)
        print(f"[wm811k] built and cached -> {cache_path}")

    assert wafer_maps.ndim == 3 and bits.shape == (len(wafer_maps), 8), \
        f"unexpected shapes {wafer_maps.shape} / {bits.shape}"
    check_class_counts(bits)
    return wafer_maps, bits


def check_class_counts(bits: np.ndarray):
    cls = class_index(bits)
    counts = np.bincount(cls[cls >= 0], minlength=9)
    print(f"\n{'Class':<10}{'count':>9}{'expected':>10}")
    mismatch = []
    for k, name in enumerate(NAMES9):
        exp = EXPECTED_COUNTS[name]
        flag = "" if counts[k] == exp else "  <-- differs"
        if counts[k] != exp:
            mismatch.append(name)
        print(f"{name:<10}{counts[k]:>9}{exp:>10}{flag}")
    if mismatch:
        print("\n[wm811k] WARNING: counts differ from the published WM-811K labeled set for "
              f"{mismatch}. Small differences are expected if the loader drops degenerate maps "
              "(<2 px on a side); a class at ~0 (or two classes swapped) means SpatialConfig's "
              "WM38K_classes doesn't match the WM-811K label strings / bit order.\n")


# ------------------------------------------------------------------- splits
def make_wm811k_splits(bits: np.ndarray, seed: int = 42, test_split: float = 0.2,
                       val_frac_of_train: float = 0.125):
    """Same test split as getWM811KSegmentationLoaders(random_state=seed).
    Returns (train_idx, val_idx, test_idx)."""
    cls = class_index(bits)
    idx = np.arange(len(bits))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_split, random_state=seed, stratify=cls)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_frac_of_train, random_state=seed, stratify=cls[idx_trainval])
    return idx_train, idx_val, idx_test


# ----------------------------------------------------------------- samplers
def build_train_sampler(train_bits: np.ndarray, mode: str, num_samples: int = None):
    """mode:
      legacy   -- identical weights to your make_weighted_sampler (None wafers get
                  min(class_weights)); on WM-811K this is ~66% None per epoch.
      balanced -- 1/count over all 9 classes (each class ~11% of an epoch).
      sqrt     -- 1/sqrt(count) over all 9 classes (compromise).
      none     -- plain shuffling (natural ~85% None distribution).
    Returns (sampler, description)."""
    n = len(train_bits)
    num_samples = num_samples or n
    if mode == "none":
        return None, "shuffle"   # caller builds a RandomSampler / shuffle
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


# ------------------------------------------------------------------ dataset
# 9 classes: 0..7 = single defects in bit order, 8 = None. Matches class_index().
NUM_CLASSES9 = 9
ID9_TO_BITS = np.vstack([np.eye(8, dtype=np.int64), np.zeros((1, 8), dtype=np.int64)])


class WSCNWaferArrayDataset(Dataset):
    """WSCN-style sample from the cached 52x52 WM-811K arrays.

    Returns (img (3,S,S) float in [0,1], mask (1,S,S) float, class_id (long, 0..8), bits (8,) float)

    Same preprocessing as the WM-38K WSCN dataset (cv2.INTER_AREA resize to S,
    RGB colour map, binary mask = all defect dies). augment=True applies random
    h-flip / v-flip / rot90 to the 52x52 map BEFORE resizing (same family as
    your LightWMNet WM-811K loader)."""

    def __init__(self, wafer_maps, bits, indices, img_size: int = 224,
                 augment: bool = False, resize: str = "area"):
        self.wafer_maps, self.bits = wafer_maps, bits
        self.indices = np.asarray(indices)
        self.img_size, self.augment = img_size, augment
        if resize == "area" and not _HAS_CV2:
            print("[wscn] WARNING: cv2 not found, falling back to nearest-neighbour resize.")
            resize = "nearest"
        self.resize = resize
        cid = class_index(bits)
        if (cid < 0).any():
            raise ValueError("Found multi-label rows; WM-811K singles should have at most one bit set.")
        self.class_ids = cid.astype(np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = self.wafer_maps[idx].astype(np.uint8)
        if self.augment:
            if torch.rand(1).item() > 0.5:
                wm = wm[:, ::-1]
            if torch.rand(1).item() > 0.5:
                wm = wm[::-1, :]
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                wm = np.rot90(wm, k)
            wm = np.ascontiguousarray(wm)
        s = self.img_size
        wm = (cv2.resize(wm, (s, s), interpolation=cv2.INTER_AREA)
              if self.resize == "area" else _nearest(wm, s))
        wm = np.clip(wm, 0, 2)
        rgb = _IMAGE_COLORS[wm].astype(np.float32) / 255.0
        mask = (wm == 2).astype(np.float32)[None]
        return (torch.from_numpy(rgb.transpose(2, 0, 1).copy()), torch.from_numpy(mask),
                torch.tensor(self.class_ids[idx]), torch.from_numpy(self.bits[idx].astype(np.float32)))
