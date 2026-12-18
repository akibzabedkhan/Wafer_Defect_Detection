"""
PyTorch Dataset for WM38K / MixedWM38, Section 3.1 & 4.1.

- Input encoding: each wafer map is {0,1,2}-valued (blank/normal/defect).
  We build a natural H x W x 3 input by one-hot-encoding these 3 states
  into channels [background, normal_die, defect_die], matching the
  "Input H x W x 3 image" statement in Section 3.2.
- Resizing: WMs are resized to img_size x img_size (paper uses 256x256,
  Section 4.1) via nearest-neighbour, preserving the discrete categories.
- Split: random 8:1:1 train/val/test split (Section 4.1), fixed seed for
  reproducibility.
- Segmentation targets: generated lazily via data/preprocess.py (or read
  from a precomputed .npy cache if you pass `mask_cache_path`).
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import generate_pixel_mask, CLASS_NAMES, NUM_SEG_CLASSES


class WM38KDataset(Dataset):
    def __init__(self, npz_path: str, indices=None, img_size: int = 256,
                 mask_cache_path: str = None, min_area: int = 3):
        data = np.load(npz_path)
        self.wafer_maps = data["arr_0"]     # (N, 52, 52)
        self.labels = data["arr_1"].astype(np.float32)  # (N, 8)
        self.img_size = img_size
        self.min_area = min_area
        self.class_names = CLASS_NAMES
        self.num_seg_classes = NUM_SEG_CLASSES

        self.indices = np.arange(len(self.wafer_maps)) if indices is None else np.asarray(indices)

        self.mask_cache = None
        if mask_cache_path is not None:
            self.mask_cache = np.load(mask_cache_path)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = self.wafer_maps[idx].astype(np.int64)   # (52, 52)
        label = self.labels[idx]                      # (8,)

        if self.mask_cache is not None:
            mask = self.mask_cache[idx]
        else:
            mask = generate_pixel_mask(wm, label, min_area=self.min_area)

        img = np.stack([(wm == 0), (wm == 1), (wm == 2)], axis=0).astype(np.float32)  # (3,52,52)

        img_t = torch.from_numpy(img).unsqueeze(0)     # (1,3,52,52)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)  # (1,1,52,52)

        img_t = torch.nn.functional.interpolate(img_t, size=(self.img_size, self.img_size), mode="nearest")
        mask_t = torch.nn.functional.interpolate(mask_t, size=(self.img_size, self.img_size), mode="nearest")

        img_t = img_t.squeeze(0)                        # (3, S, S)
        mask_t = mask_t.squeeze(0).squeeze(0).long()     # (S, S)
        label_t = torch.from_numpy(label)                # (8,)

        return img_t, mask_t, label_t


def make_splits(npz_path: str, seed: int = 42, ratios=(0.8, 0.1, 0.1)):
    """8:1:1 random split (Section 4.1). Returns (train_idx, val_idx, test_idx)."""
    n = np.load(npz_path)["arr_0"].shape[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return train_idx, val_idx, test_idx
