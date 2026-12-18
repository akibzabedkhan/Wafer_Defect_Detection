import numpy as np
import itertools
import sys
import os

sys.path.append(os.path.dirname(__file__))
from SpatialConfig import WM38K_data, WM38K_classes, background_label, defect_label
from SpatialDataload import Holdout_classes, get_holdout_classes
from scipy.ndimage import label

num_defect_classes = len(WM38K_classes) - 1  # 8
PAIRS_PER_COMBO = 100


"""Handling the excess noise in wafers"""
full_connectivity = np.ones((3, 3), dtype=bool)   # 8-connectivity, for Scratch
cross_connectivity = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)  # 4-connectivity, for blobs

DENOISE_CONFIG = {
    # class_idx: (structure, min_component_size)
    0: (cross_connectivity, 11),
    1: (cross_connectivity, 11),  
    2: (cross_connectivity, 12),  
    3: (cross_connectivity, 12),  
    4: (cross_connectivity, 11),  
    6: (full_connectivity, 12),   
}

def denoise_wafer_map(wafer_map, class_idx):
    structure, min_size = DENOISE_CONFIG[class_idx]

    defective = wafer_map == 2
    labeled, num_components = label(defective, structure=structure)

    cleaned = wafer_map.copy()
    for comp_id in range(1, num_components + 1):
        component_mask = labeled == comp_id
        if component_mask.sum() < min_size:
            cleaned[component_mask] = 1

    return cleaned

_wm38k_none_pool = None

def _load_wm38k_none_pool():
    global _wm38k_none_pool
    if _wm38k_none_pool is None:
        from SpatialConfig import WM38K_data
        data = np.load(WM38K_data)
        raw_images = data["arr_0"]
        raw_labels = data["arr_1"]
        none_idx = np.where(raw_labels.sum(axis=1) == 0)[0]
        _wm38k_none_pool = raw_images[none_idx]
        print(f"Loaded WM38K none pool for noise injection: {len(_wm38k_none_pool)} wafers")
    return _wm38k_none_pool


def add_realistic_noise(fused_map, rng):
    """
    Overlays background noise from a random WM38K 'none' wafer onto a clean
    fused map. Only touches good-die pixels (1) that align with the none
    wafer's own noise pixels — mask stays clean since this never touches masks.
    """
    none_pool = _load_wm38k_none_pool()
    none_map = none_pool[rng.integers(0, len(none_pool))]

    noisy = fused_map.copy()
    noise_pixels = (fused_map == 1) & (none_map == 2)
    noisy[noise_pixels] = 2
    return noisy

""" Directly overlaps tgo different defect wafers"""
def fuse_wafer_pair(wafer_a, class_a_idx, wafer_b, class_b_idx):

    H, W = wafer_a.shape

    valid_a = wafer_a != 0
    valid_b = wafer_b != 0
    valid_fused = valid_a | valid_b

    defective_a = wafer_a == 2
    defective_b = wafer_b == 2

    fused_wafer_map = np.zeros((H, W), dtype=wafer_a.dtype)
    fused_wafer_map[valid_fused] = 1
    fused_wafer_map[defective_a | defective_b] = 2

    fused_mask = np.zeros((num_defect_classes, H, W), dtype=np.float32)
    fused_mask[:, ~valid_fused] = background_label
    fused_mask[class_a_idx, defective_a] = defect_label
    fused_mask[class_b_idx, defective_b] = defect_label

    label_vector = np.zeros(num_defect_classes, dtype=np.float32)
    label_vector[class_a_idx] = 1
    label_vector[class_b_idx] = 1

    return fused_wafer_map, fused_mask, label_vector

def build_synthetic_benchmark(seed = 42, pairs_per_combo = PAIRS_PER_COMBO):
    rng = np.random.default_rng(seed)

    data = np.load(WM38K_data)
    raw_images = data["arr_0"]

    holdout_by_class, _ = get_holdout_classes(seed=42)

    class_pairs = list(itertools.combinations(Holdout_classes, 2))
    print(f"Building synthetic benchmark: {len(class_pairs)} combos x {pairs_per_combo} = "
          f"{len(class_pairs) * pairs_per_combo} synthetic wafers")

    all_wafer_maps, all_masks, all_labels, all_combo_labels = [], [], [], []

    for class_a, class_b in class_pairs:
        idx_a_pool = holdout_by_class[class_a]
        idx_b_pool = holdout_by_class[class_b]
        class_a_idx = WM38K_classes.index(class_a)
        class_b_idx = WM38K_classes.index(class_b)

        chosen_a = rng.choice(idx_a_pool, size=pairs_per_combo, replace=True)
        chosen_b = rng.choice(idx_b_pool, size=pairs_per_combo, replace=True)

        for ia, ib in zip(chosen_a, chosen_b):
            fused_map, fused_mask, label_vec = fuse_wafer_pair(
                raw_images[ia], class_a_idx, raw_images[ib], class_b_idx
            )
            all_wafer_maps.append(fused_map)
            all_masks.append(fused_mask)
            all_labels.append(label_vec)
            all_combo_labels.append(f"{class_a}+{class_b}")

    wafer_maps = np.stack(all_wafer_maps)
    masks = np.stack(all_masks)
    labels = np.stack(all_labels)
    combo_labels = np.array(all_combo_labels)

    print(f"Synthetic benchmark built: {wafer_maps.shape[0]} wafers")
    return wafer_maps, masks, labels, combo_labels


def build_clean_vs_noisy_benchmark(wafer_a, class_a_idx, wafer_b, class_b_idx, rng):
    # Clean ground truth — denoise sources first, then fuse
    clean_a = denoise_wafer_map(wafer_a, class_a_idx)
    clean_b = denoise_wafer_map(wafer_b, class_b_idx)
    clean_map, clean_mask, label_vec = fuse_wafer_pair(clean_a, class_a_idx, clean_b, class_b_idx)

    # Noisy input — same clean fusion, then realistic WM38K noise layered on top
    noisy_map = add_realistic_noise(clean_map, rng)
    noisy_mask = clean_mask  # mask reflects only the true (clean) defect region

    return noisy_map, noisy_mask, clean_map, clean_mask, label_vec

def save_synthetic_benchmark(wafer_maps, masks, labels, combo_labels,
                              path='datasets/synthetic_mixed_benchmark.npz'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        wafer_maps = wafer_maps,
        masks = masks,
        labels = labels,
        combo_labels=combo_labels,
    )
    print(f"Saved synthetic benchmark to {path}")


def load_synthetic_benchmark(path='datasets/synthetic_mixed_benchmark.npz'):
    data = np.load(path, allow_pickle=False)
    wafer_maps = data['wafer_maps']
    masks = data['masks']
    labels = data['labels']
    combo_labels = data['combo_labels']
    print(f"Loaded synthetic benchmark from {path}: {wafer_maps.shape[0]} wafers")
    return wafer_maps, masks, labels, combo_labels

def build_training_synthetic_pairs(train_images, train_labels_8, pairs_per_combo=20, seed=123):
    """
    Builds fused 2-defect wafers from every pairwise combo of the 6 core defect classes
    (excludes Near-Full and Random), sourced from the TRAINING single-defect pool only.

    Sources are denoised before fusing so the mask reflects only the true defect
    region, then realistic WM38K background noise is layered onto the wafer map
    (not the mask) to simulate the noise you'd expect from overlaying two real
    defective wafers — without teaching the model that noise pixels are defects.
    """
    rng = np.random.default_rng(seed)
    dominant = np.argmax(train_labels_8, axis=1)

    # Exclude Near-Full (5) and Random (7) from mixing
    mixable_classes = [c for c in range(num_defect_classes) if c not in (5, 7)]
    class_pairs = list(itertools.combinations(mixable_classes, 2))
    print(f"Building training synthetic pairs: {len(class_pairs)} combos x {pairs_per_combo} = "
          f"{len(class_pairs) * pairs_per_combo} synthetic wafers")

    all_wafer_maps, all_masks, all_labels, all_combo_labels = [], [], [], []

    for class_a_idx, class_b_idx in class_pairs:
        pool_a = np.where(dominant == class_a_idx)[0]
        pool_b = np.where(dominant == class_b_idx)[0]

        if len(pool_a) == 0 or len(pool_b) == 0:
            print(f"  Skipping {WM38K_classes[class_a_idx]}+{WM38K_classes[class_b_idx]} — empty pool")
            continue

        chosen_a = rng.choice(pool_a, size=pairs_per_combo, replace=True)
        chosen_b = rng.choice(pool_b, size=pairs_per_combo, replace=True)

        for ia, ib in zip(chosen_a, chosen_b):
            clean_a = denoise_wafer_map(train_images[ia], class_a_idx)
            clean_b = denoise_wafer_map(train_images[ib], class_b_idx)

            fused_map, fused_mask, label_vec = fuse_wafer_pair(
                clean_a, class_a_idx, clean_b, class_b_idx
            )
            fused_map = add_realistic_noise(fused_map, rng)

            all_wafer_maps.append(fused_map)
            all_masks.append(fused_mask)
            all_labels.append(label_vec)
            all_combo_labels.append(f"{WM38K_classes[class_a_idx]}+{WM38K_classes[class_b_idx]}")

    wafer_maps = np.stack(all_wafer_maps)
    masks = np.stack(all_masks)
    labels = np.stack(all_labels)
    combo_labels = np.array(all_combo_labels)

    print(f"Training synthetic pairs built: {wafer_maps.shape[0]} wafers")
    return wafer_maps, masks, labels, combo_labels

def build_synthetic_benchmark_clean_vs_noisy(seed = 42, pairs_per_combo = PAIRS_PER_COMBO):
    rng = np.random.default_rng(seed)

    data = np.load(WM38K_data)
    raw_images = data["arr_0"]

    holdout_by_class, _ = get_holdout_classes(seed=42)

    class_pairs = list(itertools.combinations(Holdout_classes, 2))
    print(f"Building clean/noisy synthetic benchmark: {len(class_pairs)} combos x {pairs_per_combo} = "
          f"{len(class_pairs) * pairs_per_combo} synthetic wafers")

    all_noisy_maps, all_noisy_masks = [], []
    all_clean_maps, all_clean_masks = [], []
    all_labels, all_combo_labels = [], []

    for class_a, class_b in class_pairs:
        idx_a_pool = holdout_by_class[class_a]
        idx_b_pool = holdout_by_class[class_b]
        class_a_idx = WM38K_classes.index(class_a)
        class_b_idx = WM38K_classes.index(class_b)

        chosen_a = rng.choice(idx_a_pool, size=pairs_per_combo, replace=True)
        chosen_b = rng.choice(idx_b_pool, size=pairs_per_combo, replace=True)

        for ia, ib in zip(chosen_a, chosen_b):
            noisy_map, noisy_mask, clean_map, clean_mask, label_vec = build_clean_vs_noisy_benchmark(
                raw_images[ia], class_a_idx, raw_images[ib], class_b_idx, rng
            )
            all_noisy_maps.append(noisy_map)
            all_noisy_masks.append(noisy_mask)
            all_clean_maps.append(clean_map)
            all_clean_masks.append(clean_mask)
            all_labels.append(label_vec)
            all_combo_labels.append(f"{class_a}+{class_b}")

    noisy_maps = np.stack(all_noisy_maps)
    noisy_masks = np.stack(all_noisy_masks)
    clean_maps = np.stack(all_clean_maps)
    clean_masks = np.stack(all_clean_masks)
    labels = np.stack(all_labels)
    combo_labels = np.array(all_combo_labels)

    print(f"Clean/noisy synthetic benchmark built: {noisy_maps.shape[0]} wafers")
    return noisy_maps, noisy_masks, clean_maps, clean_masks, labels, combo_labels


def save_clean_vs_noisy_benchmark(noisy_maps, noisy_masks, clean_maps, clean_masks, labels, combo_labels,
                                    path='datasets/synthetic_clean_vs_noisy_benchmark.npz'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        noisy_maps = noisy_maps,
        noisy_masks = noisy_masks,
        clean_maps = clean_maps,
        clean_masks = clean_masks,
        labels = labels,
        combo_labels = combo_labels,
    )
    print(f"Saved clean/noisy benchmark to {path}")


def load_clean_vs_noisy_benchmark(path='datasets/synthetic_clean_vs_noisy_benchmark.npz'):
    data = np.load(path, allow_pickle=False)
    print(f"Loaded clean/noisy benchmark from {path}: {data['noisy_maps'].shape[0]} wafers")
    return (data['noisy_maps'], data['noisy_masks'], data['clean_maps'], data['clean_masks'],
            data['labels'], data['combo_labels'])

DENOISE_CONFIG_WM811K = {
    0: (cross_connectivity, 11),   # Center
    1: (cross_connectivity, 11),   # Donut
    2: (cross_connectivity, 12),   # Edge-Loc
    3: (cross_connectivity, 12),   # Edge-Ring
    4: (cross_connectivity, 11),   # Loc
    5: (cross_connectivity, 1),    # Near-Full — defect covers most of the wafer;
                                    # no small "noise blob" to filter, so min_size=1
                                    # effectively disables filtering for this class
    6: (full_connectivity, 12),    # Scratch
    7: (cross_connectivity, 1),    # Random — scattered-by-definition; filtering
                                    # would strip the actual defect pattern, so
                                    # min_size=1 disables filtering for this class
}

def denoise_wafer_map_wm811k(wafer_map, class_idx):
    structure, min_size = DENOISE_CONFIG_WM811K[class_idx]

    defective = wafer_map == 2
    labeled, num_components = label(defective, structure=structure)

    cleaned = wafer_map.copy()
    for comp_id in range(1, num_components + 1):
        component_mask = labeled == comp_id
        if component_mask.sum() < min_size:
            cleaned[component_mask] = 1

    return cleaned



if __name__ == "__main__":
    wafer_maps, masks, labels, combo_labels = build_synthetic_benchmark()
    save_synthetic_benchmark(wafer_maps, masks, labels, combo_labels)

    noisy_maps, noisy_masks, clean_maps, clean_masks, labels2, combo_labels2 = build_synthetic_benchmark_clean_vs_noisy()
    save_clean_vs_noisy_benchmark(noisy_maps, noisy_masks, clean_maps, clean_masks, labels2, combo_labels2)