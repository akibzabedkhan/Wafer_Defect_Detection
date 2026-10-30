"""
train_wm38_singles_vs_wm811k.py

Trains the SimpleCNN classifier on a combined WM38K + WM811K single-defect
pool, giving WM811K the SAME ~70/15/15 train/val/test exposure the Spatial
U-Net got in SpatialDataload.getWM38KLoaders — so the two models are
compared on equal footing (same WM811K wafers trained on, same WM811K
wafers held out).

This deliberately replicates two pieces of Spatial-project logic exactly,
so the split is wafer-for-wafer identical to what the U-Net trained on:

  1. get_holdout_classes() — same Holdout_classes list, same per-class
     target (2000 // 6), same seed — used to exclude the same ~2000 WM38K
     single-defect wafers that the Spatial project reserves for its
     synthetic mixed-defect benchmark. This exclusion changes the size of
     the WM38K single pool, which changes the offset used to separate
     WM38K indices from WM811K indices in the combined pool below — so it
     has to match exactly, or the reconstructed split won't line up with
     the actual U-Net training run.

  2. The combined-pool stratified 70/15/15 split (WM38K singles minus
     holdout, concatenated with WM811K singles) — same seed, same
     stratify-by-dominant-class logic as getWM38KLoaders.

WM38K 'none' wafers are still concatenated into the training pool only
(never split into val/test) — matching getWM38KLoaders' actual behavior.

WM811K resizing uses nearest-neighbor (order=0) via scipy.ndimage.zoom to
preserve categorical {0,1,2} die values, matching
SpatialWm811K.resize_wafer_map exactly.

Final "held-out WM811K" evaluation is measured ONLY on the WM811K val+test
partition — the same set SpatialWM811KEval.py measures the U-Net against —
so the two models' WM811K numbers are directly comparable.

NOTE: import paths below (src.cnn.model, src.cnn.accuracy) are best guesses based
on the snippets shared — adjust to match your actual file layout.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

# Ensures "src" is importable whether this file is run directly (e.g. VS
# Code's Run button) or as a module (python -m src.cnn.train_wm38_singles_vs_wm811k).
# This file lives in src/cnn/, so the project root is two directories up.
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.cnn.config import (
    WM38Data,
    WM811KData,
    WM811K_LABEL_MAP,
    CLASS_NAMES,
    CNN_EPOCHS,
    CNN_LEARNING_RATE,
    CNN_DROPOUT,
    device,
)
from src.cnn.model import buildModel          # adjust import path if different
from src.cnn.accuracy import evaluateCNN      # adjust import path if different

num_defect_classes = 8  # excludes None

# Must match SpatialDataload.Holdout_classes exactly, using the CORRECTED
# class order (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch,
# Random, None) established earlier in this project.
Holdout_classes = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch']


# ─────────────────────────────────────────────────────────────────
# Replica of SpatialDataload.get_holdout_classes — same seed, same
# per-class target, so it excludes the exact same WM38K wafers the
# U-Net's synthetic benchmark reserved.
# ─────────────────────────────────────────────────────────────────
def get_holdout_classes(raw_labels, seed=42):
    rng = np.random.default_rng(seed)

    defect_count = raw_labels.sum(axis=1)
    single = np.where(defect_count == 1)[0]

    per_class_target = 2000 // len(Holdout_classes)

    holdout_by_class = {}
    for name in Holdout_classes:
        class_idx = CLASS_NAMES.index(name)
        class_wafers = single[raw_labels[single, class_idx] == 1]
        chosen = rng.choice(class_wafers, size=per_class_target, replace=False)
        holdout_by_class[name] = chosen

    all_holdout_idx = np.concatenate(list(holdout_by_class.values()))
    return holdout_by_class, all_holdout_idx


# ─────────────────────────────────────────────────────────────────
# WeightedRandomSampler — same convention as SpatialDataload.weighted_sampler
# ─────────────────────────────────────────────────────────────────
def weighted_sampler(onehot_labels):
    class_count = onehot_labels[:, :num_defect_classes].sum(axis=0).clip(min=1)
    class_weights = 1.0 / class_count

    sample_weights = np.array([
        class_weights[np.where(onehot_labels[i, :num_defect_classes] == 1)[0]].max()
        if onehot_labels[i, :num_defect_classes].sum() > 0
        else class_weights.min()
        for i in range(len(onehot_labels))
    ])

    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float32),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ─────────────────────────────────────────────────────────────────
# WM811K single-defect pool — loaded once, nearest-neighbor resized
# ─────────────────────────────────────────────────────────────────
def load_wm811k_singles():
    wm811k = pd.read_pickle(WM811KData)
    wm811k = wm811k.dropna(subset=["waferMap"])
    wm811k = wm811k.drop(columns=["waferIndex"], errors="ignore")
    wm811k["failureType"] = wm811k["failureType"].apply(
        lambda x: x if isinstance(x, str) and len(x) > 0 else float("nan")
    )
    wm811k = wm811k[wm811k["failureType"].notna()]
    wm811k = wm811k[wm811k["failureType"] != "none"]  # singles only

    print(f"WM811K singles (all): {len(wm811k)}")
    print(wm811k["failureType"].value_counts())

    images, labels = [], []
    for i in range(len(wm811k)):
        raw_map = np.array(wm811k["waferMap"].iloc[i], dtype="float32")
        h, w = raw_map.shape
        resized = zoom(raw_map, (52 / h, 52 / w), order=0)
        img = np.clip(np.round(resized), 0, 2) / 2.0

        hot = np.zeros(9, dtype="float32")
        hot[WM811K_LABEL_MAP[wm811k["failureType"].iloc[i]]] = 1.0

        images.append(img)
        labels.append(hot)

    return np.stack(images), np.stack(labels)


# ─────────────────────────────────────────────────────────────────
# Reconstructs the exact combined WM38K+WM811K split the U-Net trained
# on (see SpatialWM811KEval.get_wm811k_eval_split for the original).
# Returns WM811K-local train/val/test indices.
# ─────────────────────────────────────────────────────────────────
def get_wm811k_split(raw_labels_38k, wm811k_labels, seed=42):
    defect_count = raw_labels_38k.sum(axis=1)
    single = np.where(defect_count == 1)[0]

    _, holdout_idx = get_holdout_classes(raw_labels_38k, seed=seed)
    single = np.setdiff1d(single, holdout_idx)
    n_wm38k_single = len(single)
    n_wm811k = len(wm811k_labels)

    combined_labels_8 = np.concatenate(
        [raw_labels_38k[single], wm811k_labels[:, :num_defect_classes]], axis=0
    )
    dominant_label_single = np.argmax(combined_labels_8, axis=1)

    combined_n = n_wm38k_single + n_wm811k
    train_idx, temp_idx = train_test_split(
        np.arange(combined_n), test_size=0.30,
        random_state=seed, stratify=dominant_label_single
    )
    dominant_label_temp = dominant_label_single[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=dominant_label_temp
    )

    def to_wm811k_local(idx_array):
        mask = idx_array >= n_wm38k_single
        return idx_array[mask] - n_wm38k_single

    wm811k_train = to_wm811k_local(train_idx)
    wm811k_val = to_wm811k_local(val_idx)
    wm811k_test = to_wm811k_local(test_idx)

    print(f"WM811K split (mirrors U-Net exactly) — train: {len(wm811k_train)}  "
          f"val: {len(wm811k_val)}  test: {len(wm811k_test)}  "
          f"(total: {n_wm811k})")

    return wm811k_train, wm811k_val, wm811k_test


# ─────────────────────────────────────────────────────────────────
# Combined loaders — WM38K singles+none, WM811K train slice folded in,
# WM811K val/test slices ALSO folded into val/test loaders for symmetric
# training/monitoring (matches getWM38KLoaders' val_dataset/test_dataset,
# which are built from the combined pool, not WM38K-only).
# ─────────────────────────────────────────────────────────────────
def get_combined_loaders(seed=42, batch_size=64):
    data = np.load(WM38Data)
    raw_images = data["arr_0"].astype("float32") / 2.0
    raw_labels = data["arr_1"]

    no_defect = (raw_labels.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis=1)  # [N, 9]

    defect_count = raw_labels.sum(axis=1)
    none = np.where(defect_count == 0)[0]

    _, holdout_idx = get_holdout_classes(raw_labels, seed=seed)
    single = np.setdiff1d(np.where(defect_count == 1)[0], holdout_idx)
    print(f"WM38K — usable singles (holdout-excluded): {len(single)}  none: {len(none)}")

    wm811k_images, wm811k_labels = load_wm811k_singles()
    wm811k_train_idx, wm811k_val_idx, wm811k_test_idx = get_wm811k_split(
        raw_labels, wm811k_labels, seed=seed
    )

    dominant_label_single = np.argmax(labels[single, :num_defect_classes], axis=1)
    single_train_idx, single_temp_idx = train_test_split(
        single, test_size=0.30, random_state=seed, stratify=dominant_label_single
    )
    dominant_label_temp = np.argmax(labels[single_temp_idx, :num_defect_classes], axis=1)
    single_val_idx, single_test_idx = train_test_split(
        single_temp_idx, test_size=0.50, random_state=seed, stratify=dominant_label_temp
    )

    # ── Train: WM38K singles (train slice) + WM38K none + WM811K train slice
    train_images = np.concatenate([
        raw_images[single_train_idx],
        raw_images[none],
        wm811k_images[wm811k_train_idx],
    ], axis=0)
    train_labels = np.concatenate([
        labels[single_train_idx],
        labels[none],
        wm811k_labels[wm811k_train_idx],
    ], axis=0)
    print(f"Train pool (WM38K singles + none + WM811K train): {len(train_images)}")

    # ── Val: WM38K val slice + WM811K val slice
    val_images = np.concatenate([raw_images[single_val_idx], wm811k_images[wm811k_val_idx]], axis=0)
    val_labels = np.concatenate([labels[single_val_idx], wm811k_labels[wm811k_val_idx]], axis=0)

    # ── Test: WM38K test slice + WM811K test slice
    test_images = np.concatenate([raw_images[single_test_idx], wm811k_images[wm811k_test_idx]], axis=0)
    test_labels = np.concatenate([labels[single_test_idx], wm811k_labels[wm811k_test_idx]], axis=0)

    train_ds = TensorDataset(torch.tensor(train_images).unsqueeze(1), torch.tensor(train_labels).float())
    val_ds = TensorDataset(torch.tensor(val_images).unsqueeze(1), torch.tensor(val_labels).float())
    test_ds = TensorDataset(torch.tensor(test_images).unsqueeze(1), torch.tensor(test_labels).float())

    sampler = weighted_sampler(train_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Also hand back the WM811K-only val+test subset for the final held-out
    # comparison — this is the number that lines up with SpatialWM811KEval.
    wm811k_holdout_images = np.concatenate(
        [wm811k_images[wm811k_val_idx], wm811k_images[wm811k_test_idx]], axis=0
    )
    wm811k_holdout_labels = np.concatenate(
        [wm811k_labels[wm811k_val_idx], wm811k_labels[wm811k_test_idx]], axis=0
    )
    wm811k_holdout_ds = TensorDataset(
        torch.tensor(wm811k_holdout_images).unsqueeze(1).float(),
        torch.tensor(wm811k_holdout_labels).float(),
    )
    wm811k_holdout_loader = DataLoader(wm811k_holdout_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, wm811k_holdout_loader


# ─────────────────────────────────────────────────────────────────
# Training + evaluation entry point
# ─────────────────────────────────────────────────────────────────
def train_and_evaluate(
    epochs=CNN_EPOCHS,
    lr=CNN_LEARNING_RATE,
    dropout=CNN_DROPOUT,
    batch_size=64,
    seed=42,
    checkpoint_path="checkpoints/best_cnn_model.pt",
):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    train_loader, val_loader, test_loader, wm811k_holdout_loader = get_combined_loaders(
        seed=seed, batch_size=batch_size
    )
    model, criterion, optimizer = buildModel(dropout=dropout, learning_rate=lr)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)

            out = model(images)
            loss = criterion(out, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = torch.sigmoid(out) > 0.5
            correct += (pred == targets).all(dim=1).sum().item()
            total += targets.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                out = model(images)
                loss = criterion(out, targets)
                val_loss += loss.item()
                pred = torch.sigmoid(out) > 0.5
                val_correct += (pred == targets).all(dim=1).sum().item()
                val_total += targets.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        print(f"Epoch [{epoch + 1:>3}/{epochs}] | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Checkpoint saved (val_loss={best_val_loss:.4f})")

    print("\nLoading best checkpoint for final evaluation...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    print("\n=== Combined Test Set (WM38K + WM811K test slices) ===")
    evaluateCNN(model, test_loader, criterion)

    print("\n=== WM811K Held-out (val+test only) — comparable to SpatialWM811KEval ===")
    evaluateCNN(model, wm811k_holdout_loader, criterion)

    return model


if __name__ == "__main__":
    train_and_evaluate()