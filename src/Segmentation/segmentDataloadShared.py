"""
Shared-split loaders for the 38K segmentation U-Net (additive; segmentDataload.py is untouched).

Uses EXACTLY the split of LightWMNet / WSCN / LSTM / GRU:
    perm = RandomState(seed).permutation(N); 80% train | 10% val | 10% test
so the TEST wafers are identical to those models (3,802 wafers for N=38,015),
and checkpoint selection can use a real validation set instead of the test set.

Model, dataset (masks, augmentation) and weighted sampler are the original ones.
"""
import os
import sys

import numpy as np
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(__file__))
from segmentConfig import WM38_DATA_PATH, SEG_BATCH_SIZE
from segmentData import WM38SegDataset
from segmentDataload import make_weighted_sampler


def make_splits(npz_path, seed=42, ratios=(0.8, 0.1, 0.1)):
    """Identical to lightwmnet.data.dataset.make_splits (8:1:1 random split)."""
    n = np.load(npz_path)["arr_0"].shape[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def getSharedSegmentationLoaders(batch_size=SEG_BATCH_SIZE, seed=42, reference_test_idx=None):
    """Returns train_loader, val_loader, test_loader, idx_train, idx_val, idx_test.

    reference_test_idx: optional path to another model's saved test_idx.npy
    (e.g. checkpoints/lightwmnet/test_idx.npy). If given and it exists, the
    split is verified against it and a loud warning is printed on mismatch."""
    print("Loading MixedWM38 (shared 8:1:1 split)...")
    data = np.load(WM38_DATA_PATH)
    raw_images, raw_labels = data["arr_0"], data["arr_1"]

    no_defect = (raw_labels.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis=1)         # [N, 9]

    idx_train, idx_val, idx_test = make_splits(WM38_DATA_PATH, seed=seed)
    print(f"Split -- Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

    if reference_test_idx and os.path.exists(reference_test_idx):
        ref = np.load(reference_test_idx)
        same = np.array_equal(np.sort(ref), np.sort(idx_test))
        print(f"Test split identical to {reference_test_idx}: {same}")
        if not same:
            print("!!! WARNING: test wafers DIFFER from the reference run -- results are NOT comparable. !!!")
    elif reference_test_idx:
        print(f"(reference test_idx not found at {reference_test_idx}; skipping split verification)")

    train_dataset = WM38SegDataset(raw_images[idx_train], labels[idx_train], augment=True)
    val_dataset = WM38SegDataset(raw_images[idx_val], labels[idx_val], augment=False)
    test_dataset = WM38SegDataset(raw_images[idx_test], labels[idx_test], augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              sampler=make_weighted_sampler(labels[idx_train]),
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    return train_loader, val_loader, test_loader, idx_train, idx_val, idx_test
