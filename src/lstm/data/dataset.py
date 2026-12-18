"""
Standalone dataset for the LSTM baseline. Classification-only -- no
segmentation masks, no connected-component preprocessing (this package
does not depend on the lightwmnet or gru packages at all).

WM38K / MixedWM38 ships as a .npz with:
  arr_0: (N, 52, 52) uint8, 0 = blank, 1 = normal die, 2 = failed/defect die
  arr_1: (N, 8) one-hot multi-label, bit order:
         [Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random]
"""
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES: List[str] = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full",
    "Scratch", "Random",
]


class WM38KClassificationDataset(Dataset):
    def __init__(self, npz_path: str, indices=None, img_size: int = 52):
        data = np.load(npz_path)
        self.wafer_maps = data["arr_0"]                  # (N, 52, 52)
        self.labels = data["arr_1"].astype(np.float32)   # (N, 8)
        self.img_size = img_size
        self.class_names = CLASS_NAMES

        self.indices = np.arange(len(self.wafer_maps)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = self.wafer_maps[idx].astype(np.int64)   # (52, 52)
        label = self.labels[idx]                      # (8,)

        # One-hot-encode the 3 wafer-map states into channels:
        # [background, normal_die, defect_die]
        img = np.stack([(wm == 0), (wm == 1), (wm == 2)], axis=0).astype(np.float32)  # (3,52,52)
        img_t = torch.from_numpy(img).unsqueeze(0)     # (1,3,52,52)
        img_t = torch.nn.functional.interpolate(img_t, size=(self.img_size, self.img_size), mode="nearest")
        img_t = img_t.squeeze(0)                        # (3, S, S)

        label_t = torch.from_numpy(label)                # (8,)
        return img_t, label_t


def make_splits(npz_path: str, seed: int = 42, ratios=(0.8, 0.1, 0.1)):
    """8:1:1 random split, matching lightwmnet's and gru's default seed
    (42) so this baseline is evaluated on the exact same held-out test
    set as the others."""
    n = np.load(npz_path)["arr_0"].shape[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return train_idx, val_idx, test_idx
