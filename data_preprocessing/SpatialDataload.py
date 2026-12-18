import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
import sys
import os
from scipy.ndimage import label

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import (WM38K_data, batch_size, WM38K_classes, Class_threshold)

from SpatialData import WM38KDataset

def weighted_sampler(onehot_labels):
    #goes through each class counting amount of samples and gives more weight to those with less samples
    class_count = onehot_labels[:, :len(WM38K_classes) - 1].sum(axis=0).clip(min=1)
    class_weights = 1.0 / class_count

    sample_weights = np.array([
        class_weights[np.where(onehot_labels[i, :len(WM38K_classes) - 1] == 1)[0]].max()
        if onehot_labels[i, :len(WM38K_classes) - 1].sum() > 0
        else class_weights.min()
        for i in range(len(onehot_labels))
    ])

    return WeightedRandomSampler(weights = torch.tensor(sample_weights, dtype=torch.float32), 
                                   num_samples = len(sample_weights), replacement = True)



def print_class_distribution(labels, indices, split_name):
    print(f"\n {split_name} class distribution:")
    for i, name in enumerate(WM38K_classes[:8]):
        count = int((labels[indices, i].sum()))
        print(f"{name}: {count}  wafers")

Holdout_classes = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch']

def get_holdout_classes(seed = 42):
    rng = np.random.default_rng(seed)

    data = np.load(WM38K_data)
    raw_labels = data['arr_1']
    defect_count = raw_labels.sum(axis=1)
    single = np.where(defect_count == 1)[0]

    per_class_target = 2000 // len(Holdout_classes)

    holdout_by_class = {}
    for name in Holdout_classes:
        class_idx = WM38K_classes.index(name)
        class_wafers = single[raw_labels[single, class_idx] == 1]
        chosen = rng.choice(class_wafers, size=per_class_target, replace=False)
        holdout_by_class[name] = chosen

    all_holdout_idx = np.concatenate(list(holdout_by_class.values()))
    return holdout_by_class, all_holdout_idx



    
def getWM38KLoaders(seed = 42):
    print("Loading the dataset")
    data = np.load(WM38K_data)

    raw_images = data["arr_0"]
    raw_labels = data["arr_1"]

    no_defect = (raw_labels.sum(axis = 1, keepdims = True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis = 1)

    defect_count = raw_labels.sum(axis = 1)
    single = np.where(defect_count == 1)[0]
    mixed = np.where(defect_count >= 2)[0]
    none = np.where(defect_count == 0)[0]

    _, holdout_idx = get_holdout_classes(seed= 42)
    single = np.setdiff1d(single, holdout_idx)
    print(f"Excluded {len(holdout_idx)} holdout wafers — single pool now {len(single)}")

    # ── Bring WM811K singles back in, none pool stays WM38K-only ────
    from SpatialWm811K import load_wm811k_singles
    wm811k_defect_images, wm811k_defect_labels, _, _ = load_wm811k_singles()

    wm811k_defect_labels_full = np.concatenate(
        [wm811k_defect_labels, np.zeros((len(wm811k_defect_labels), 1), dtype=np.float32)], axis=1
    )

    combined_single_images = np.concatenate([raw_images[single], wm811k_defect_images], axis=0)
    combined_single_labels = np.concatenate([labels[single], wm811k_defect_labels_full], axis=0)

    print(f"Combined single pool: {len(combined_single_images)} "
          f"(WM38K: {len(single)}, WM811K: {len(wm811k_defect_images)})")
    print(f"None pool (WM38K only): {len(none)}")

    # ── Stratified split on the combined single pool ────────────────
    dominant_label_single = np.argmax(combined_single_labels[:, :8], axis = 1)
    single_train_idx, single_temp_idx = train_test_split(
        np.arange(len(combined_single_images)), test_size = 0.30,
        random_state = seed, stratify = dominant_label_single
    )

    dominant_label_temp = np.argmax(combined_single_labels[single_temp_idx, :8], axis = 1)
    single_val_idx, single_test_idx = train_test_split(
        single_temp_idx, test_size = 0.50, random_state = seed, stratify = dominant_label_temp
    )

    print(f"Stage 1: single defects splits (WM38K + WM811K combined)")
    print(f"Train: {len(single_train_idx)} 70%")
    print(f"Validation: {len(single_val_idx)} 15%")
    print(f"Test: {len(single_test_idx)} 15%")

    # ── Real train pool (combined singles + WM38K none), masks built normally ──
    real_train_images = np.concatenate([combined_single_images[single_train_idx], raw_images[none]], axis=0)
    real_train_labels = np.concatenate([combined_single_labels[single_train_idx], labels[none]], axis=0)
    print(f"Combined train (single + none): {len(real_train_images)}")

    train_dataset = WM38KDataset(real_train_images, real_train_labels, augment = True)

    # ── Synthetic-mixed slice — still drawn from WM38K training singles only ──
    from SpatialBenchmark import build_training_synthetic_pairs
    synth_images, synth_masks, synth_labels_8, synth_combo_labels = build_training_synthetic_pairs(
        raw_images[single], labels[single, :8], pairs_per_combo=100
    )
    synth_labels = np.concatenate(
        [synth_labels_8, np.zeros((len(synth_labels_8), 1), dtype=np.float32)], axis=1
    )

    train_dataset.images = np.concatenate([train_dataset.images, synth_images], axis=0)
    train_dataset.labels = np.concatenate([train_dataset.labels, synth_labels], axis=0)
    train_dataset.masks  = np.concatenate([train_dataset.masks, synth_masks], axis=0)
    print(f"Final train set: {len(real_train_images)} real + {len(synth_images)} synthetic = {len(train_dataset.images)}")

    val_images, val_labels   = combined_single_images[single_val_idx],  combined_single_labels[single_val_idx]
    test_images, test_labels = combined_single_images[single_test_idx], combined_single_labels[single_test_idx]

    val_dataset  = WM38KDataset(val_images, val_labels, augment = False)
    test_dataset = WM38KDataset(test_images, test_labels, augment = False)

    training_sampler = weighted_sampler(train_dataset.labels)

    train_loader = DataLoader(train_dataset, batch_size = batch_size,
                              sampler = training_sampler, num_workers = 0, pin_memory = True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size, shuffle = False, num_workers = 0, pin_memory = True)
    test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False, num_workers = 0, pin_memory = True)

    mixed_data = (raw_images[mixed], labels[mixed])

    return train_loader, val_loader, test_loader, mixed_data

"""Loads specifically the no defect wafer maps to train for noise"""
def getNoneLoader(seed=42):
    data = np.load(WM38K_data)
    raw_images = data["arr_0"]
    raw_labels = data["arr_1"]

    no_defect = (raw_labels.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    labels = np.concatenate([raw_labels, no_defect], axis=1)

    none_index = np.where(labels[:, 8] == 1)[0]

    none_train, none_val = train_test_split(none_index, test_size=0.20, random_state=seed)

    train_dataset = WM38KDataset(raw_images[none_train], labels[none_train], augment=True)
    val_dataset = WM38KDataset(raw_images[none_val], labels[none_val], augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader


def make_pseudo_labels(model, images, label_vectors, batch_size = 32, threshold = 0.5):
    """Runs the stage 1 model on the mixed wafers to make a new mask
    Needed to make adjustments to ensure that pseudo labels dont hallucinate labels not present in wafer

    Adding erosion and dialation to account for noise
    """

    from SpatialConfig import device, background_label

    number_defect_classes = 8
    N, H, W = images.shape
    pseudo_masks = np.zeros((N, number_defect_classes, H, W), dtype = np.float32)

    actual_active = (label_vectors[:, :number_defect_classes] > 0).astype(np.float32)

    with torch.no_grad():
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            batch = images[i:end]
            #normalizes and moves to the gpu
            imgs = torch.tensor(batch / 2.0, dtype = torch.float32).unsqueeze(1).to(device)

            segment_scans, _, _ = model(imgs)

            #These take in [B, 8, H, W]
            probability = torch.sigmoid(segment_scans)
            thresholds = torch.tensor(
                [Class_threshold[c] for c in range(number_defect_classes)], dtype = torch.float32).view(1, -1, 1, 1).to(device)

            predictions = (probability > thresholds).float()

            #Adding the method for noise clean up
            preds_np = predictions.cpu().numpy()
            preds_np = clean_predictions(preds_np)
            predictions = torch.tensor(preds_np, dtype=torch.float32).to(device)

            #Added to deal with the hallucinating classes
            active_batch = torch.tensor(actual_active[i:end], dtype =  torch.float32).unsqueeze(-1).unsqueeze(-1).to(device)

            #predictions *= active_batch

            #Applies a die mask 
            valid_mask = torch.tensor((batch != 0).astype(np.float32)).unsqueeze(1).expand_as(predictions).to(device)

            #changes background to -1 by default
            result = predictions * valid_mask + (background_label * (1 - valid_mask))

            pseudo_masks[i:end] = result.cpu().numpy()
    return pseudo_masks



cross_connectivity = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)


CLEAN_CONFIG = {
    0: (cross_connectivity, 10),  # Center
    1: (cross_connectivity, 10),  # Donut
    2: (cross_connectivity, 5),  # Edge-Loc
    3: (cross_connectivity, 10),  # Edge-Ring
    4: (cross_connectivity, 10),  # Loc
    5: (cross_connectivity, 10),  # Near-Full
    6: (cross_connectivity, 5),   # Scratch 
    7: (cross_connectivity, 10),  # Random
}

def clean_predictions(preds_np):
    for b in range(preds_np.shape[0]):
        for c in range(preds_np.shape[1]):
            structure, min_size = CLEAN_CONFIG[c]
            channel = preds_np[b, c] > 0
            labeled, num_components = label(channel, structure=structure)

            cleaned = preds_np[b, c].copy()
            for comp_id in range(1, num_components + 1):
                component_mask = labeled == comp_id
                if component_mask.sum() < min_size:
                    cleaned[component_mask] = 0
            preds_np[b, c] = cleaned

    return preds_np



