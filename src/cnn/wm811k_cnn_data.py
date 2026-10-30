"""
WM-811K data layer for the 5-layer SimpleCNN (additive; standalone in src/).

Loader / cache / split / sampler code is copied from lightwmnet/data/wm811k.py,
so the cache file (datasets/wm811k_singles_52.npz), the TEST wafers and the
sampling policies are IDENTICAL to your LightWMNet / WSCN WM-811K runs:

  * stratified 80/20 split (same call as getWM811KSegmentationLoaders), then a
    validation set carved from TRAIN only (12.5% of train = 10% overall);
  * "legacy" weighted sampler = bit-for-bit copy of make_weighted_sampler.

Label convention: bits (N, 8) = [Center, Donut, Edge-Loc, Edge-Ring, Loc,
Near-full, Scratch, Random]; "None" == all-zero row.

The Dataset below keeps what SimpleCNN expects: a (1, 52, 52) float image
scaled by /2.0 (values 0, 0.5, 1.0) and a 9-way one-hot target
[8 defect bits, None] for BCEWithLogitsLoss -- exactly like
dataLoad.preprocessWM811K, so model.py / buildModel are used unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Only used if the cache doesn't exist yet and has to be built.
DEFAULT_SPATIAL_DIR = SRC_DIR / "SpatialSegment"
DEFAULT_CACHE_PATH = DATASETS_DIR / "wm811k_singles_52.npz"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "cnn_wm811k"

CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]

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
ID9_TO_BITS = np.vstack([np.eye(8, dtype=np.int64), np.zeros((1, 8), dtype=np.int64)])


class CNNWaferDataset(Dataset):
    """Returns (img (1,52,52) float in {0,.5,1}, target9 (9,) float one-hot, bits (8,) float).

    augment=True applies random h-flip / v-flip / rot90 to the 52x52 map (same
    augmentation family as the LightWMNet WM-811K loader)."""

    def __init__(self, wafer_maps, bits, indices, augment: bool = False):
        self.wafer_maps, self.bits = wafer_maps, bits
        self.indices = np.asarray(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = self.wafer_maps[idx]
        bits = self.bits[idx].astype(np.float32)
        if self.augment:
            if torch.rand(1).item() > 0.5:
                wm = wm[:, ::-1]
            if torch.rand(1).item() > 0.5:
                wm = wm[::-1, :]
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                wm = np.rot90(wm, k)
        img = np.ascontiguousarray(wm, dtype=np.float32)[None] / 2.0
        target9 = np.concatenate([bits, [1.0 if bits.sum() == 0 else 0.0]]).astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(target9), torch.from_numpy(bits)
