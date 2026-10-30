import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import sys
import os

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SpatialSegment")))
from segmentConfig import SEG_BATCH_SIZE, WM38_CLASS_NAMES
from segmentData import WM38SegDataset
from segmentDataload import make_weighted_sampler
from SpatialWm811K import load_wm811k_singles


def getWM811KSegmentationLoaders(batch_size=SEG_BATCH_SIZE, test_split=0.2, random_state=42):
    """
    WM811K-only counterpart to segmentDataload.getSegmentationLoaders.

    Sources single-defect + none wafers from WM811K via
    SpatialWm811K.load_wm811k_singles, which already resizes WM811K's
    variable native wafer sizes to 52x52 with nearest-neighbor
    interpolation (order=0) — this keeps the {0,1,2} categorical values
    exact instead of blurring background/good-die/defect boundaries the
    way bilinear resizing would.

    WM811K has no real mixed-defect wafers, so this loader only ever
    produces single-defect or none labels. It's the same 80/20 stratified
    split protocol as the WM38K loader, just sourced independently — no
    WM38K wafer of any kind enters this pipeline.
    """
    print("Loading WM811K singles + none wafers...")
    defect_images, defect_labels_8, none_images, none_labels_8 = load_wm811k_singles()

    images = np.concatenate([defect_images, none_images], axis=0)
    labels_8 = np.concatenate([defect_labels_8, none_labels_8], axis=0)
    no_defect = (labels_8.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([labels_8, no_defect], axis=1)  # [N, 9]

    print(f"Total WM811K samples: {len(images)}")
    print("\nClass distribution:")
    for i, name in enumerate(WM38_CLASS_NAMES):
        print(f"  {name:12s}: {int(labels[:, i].sum()):5d} wafers")

    dominant = np.argmax(labels, axis=1)
    idx = np.arange(len(images))

    idx_train, idx_test = train_test_split(
        idx, test_size=test_split, random_state=random_state, stratify=dominant
    )
    print(f"\nSplit — Train: {len(idx_train)} | Test: {len(idx_test)}")

    train_dataset = WM38SegDataset(images[idx_train], labels[idx_train], augment=True)
    test_dataset = WM38SegDataset(images[idx_test], labels[idx_test], augment=False)

    train_sampler = make_weighted_sampler(labels[idx_train])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=0, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    return train_loader, test_loader, idx_train, idx_test
