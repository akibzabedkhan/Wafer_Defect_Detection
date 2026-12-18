"""
Dataset for the WaferSegClassNet (WSCN) baseline, ported from the official
Keras repo (ckmvigil/WaferSegClassNet, src/data/make_dataset.py + dataloader.py).

Faithful to the original:
  * Input: the 52x52 {0,1,2} wafer map is resized to 224x224 with
    cv2.INTER_AREA (as in make_dataset.py) and colour-mapped to RGB:
        0 -> [255,0,255], 1 -> [0,255,255], 2 -> [255,255,0]; then /255.
  * Segmentation target: binary mask = every pixel with value 2 (ALL defect
    dies, including random noise -- WSCN does not separate defect types).
  * Classification target: 38-way class index (one class per exact label
    combination, see CLASS_MAPPING order below) -- softmax, not multi-label.

Differences from the original (on purpose, so results are comparable with
your LightWMNet / LSTM / GRU runs):
  * Split is the same seed-42 8:1:1 random split as the other packages
    (original used 80/20 and used the test half for validation).

The 8-bit label vector (bit order [Center, Donut, Edge-Loc, Edge-Ring, Loc,
Near-full, Scratch, Random]) is also returned so evaluation uses the exact
same ClassificationMeter as the other models.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
    cv2.setNumThreads(0)
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False

CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
               "Near-full", "Scratch", "Random"]

# 38 label combinations, index == WSCN class id (copied from the official
# config.py CLASS_MAPPING; comment = official CLASS_NAME_MAPPING).
CLASS_COMBOS = [
    (0, 0, 0, 0, 0, 0, 0, 0),  # 0 Normal
    (1, 0, 0, 0, 0, 0, 0, 0),  # 1 Center
    (0, 1, 0, 0, 0, 0, 0, 0),  # 2 Donut
    (0, 0, 1, 0, 0, 0, 0, 0),  # 3 EL
    (0, 0, 0, 1, 0, 0, 0, 0),  # 4 ER
    (0, 0, 0, 0, 1, 0, 0, 0),  # 5 LOC
    (0, 0, 0, 0, 0, 1, 0, 0),  # 6 NF
    (0, 0, 0, 0, 0, 0, 1, 0),  # 7 S
    (0, 0, 0, 0, 0, 0, 0, 1),  # 8 Random
    (1, 0, 1, 0, 0, 0, 0, 0),  # 9 C+EL
    (1, 0, 0, 1, 0, 0, 0, 0),  # 10 C+ER
    (1, 0, 0, 0, 1, 0, 0, 0),  # 11 C+L
    (1, 0, 0, 0, 0, 0, 1, 0),  # 12 C+S
    (0, 1, 1, 0, 0, 0, 0, 0),  # 13 D+EL
    (0, 1, 0, 1, 0, 0, 0, 0),  # 14 D+ER
    (0, 1, 0, 0, 1, 0, 0, 0),  # 15 D+L
    (0, 1, 0, 0, 0, 0, 1, 0),  # 16 D+S
    (0, 0, 1, 0, 1, 0, 0, 0),  # 17 EL+L
    (0, 0, 1, 0, 0, 0, 1, 0),  # 18 EL+S
    (0, 0, 0, 1, 1, 0, 0, 0),  # 19 ER+L
    (0, 0, 0, 1, 0, 0, 1, 0),  # 20 ER+S
    (0, 0, 0, 0, 1, 0, 1, 0),  # 21 L+S
    (1, 0, 1, 0, 1, 0, 0, 0),  # 22 C+EL+L
    (1, 0, 1, 0, 0, 0, 1, 0),  # 23 C+EL+S
    (1, 0, 0, 1, 1, 0, 0, 0),  # 24 C+ER+L
    (1, 0, 0, 1, 0, 0, 1, 0),  # 25 C+ER+S
    (1, 0, 0, 0, 1, 0, 1, 0),  # 26 C+L+S
    (0, 1, 1, 0, 1, 0, 0, 0),  # 27 D+EL+L
    (0, 1, 1, 0, 0, 0, 1, 0),  # 28 D+EL+S
    (0, 1, 0, 1, 1, 0, 0, 0),  # 29 D+ER+L
    (0, 1, 0, 1, 0, 0, 1, 0),  # 30 D+ER+S
    (0, 1, 0, 0, 1, 0, 1, 0),  # 31 D+L+S
    (0, 0, 1, 0, 1, 0, 1, 0),  # 32 EL+L+S
    (0, 0, 0, 1, 1, 0, 1, 0),  # 33 ER+L+S
    (1, 0, 1, 0, 1, 0, 1, 0),  # 34 C+L+EL+S
    (1, 0, 0, 1, 1, 0, 1, 0),  # 35 C+L+ER+S
    (0, 1, 1, 0, 1, 0, 1, 0),  # 36 D+L+EL+S
    (0, 1, 0, 1, 1, 0, 1, 0),  # 37 D+L+ER+S
]
NUM_CLASSES = len(CLASS_COMBOS)
COMBO_TO_ID = {c: i for i, c in enumerate(CLASS_COMBOS)}
ID_TO_BITS = np.array(CLASS_COMBOS, dtype=np.int64)          # (38, 8)

_IMAGE_COLORS = np.array([[255, 0, 255], [0, 255, 255], [255, 255, 0]], dtype=np.uint8)


class WSCNDataset(Dataset):
    def __init__(self, npz_path: str, indices=None, img_size: int = 224,
                 resize: str = "area"):
        data = np.load(npz_path)
        self.wafer_maps = data["arr_0"]
        labels = data["arr_1"].astype(np.int64)
        self.labels8 = labels.astype(np.float32)
        vals, cnts = np.unique(self.wafer_maps, return_counts=True)
        if vals.max() > 2 or vals.min() < 0:
            print(f"[wscn] WARNING: wafer maps contain values outside {{0,1,2}}: "
                  f"{dict(zip(vals.tolist(), cnts.tolist()))} -- clipping to 0..2.")
        self.img_size = img_size
        self.class_names = CLASS_NAMES
        self.indices = np.arange(len(self.wafer_maps)) if indices is None else np.asarray(indices)

        if resize == "area" and not _HAS_CV2:
            print("[wscn] WARNING: cv2 not found, falling back to nearest-neighbour resize.")
            resize = "nearest"
        self.resize = resize

        keys = [tuple(int(v) for v in row) for row in labels]
        unknown = {k for k in keys if k not in COMBO_TO_ID}
        if unknown:
            raise ValueError(f"Label combinations not in WSCN's 38-class mapping: {sorted(unknown)[:5]}")
        self.class_ids = np.array([COMBO_TO_ID[k] for k in keys], dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def _resize(self, wm: np.ndarray) -> np.ndarray:
        s = self.img_size
        wm = wm.astype(np.uint8)
        if self.resize == "area":
            return cv2.resize(wm, (s, s), interpolation=cv2.INTER_AREA)
        return _nearest(wm, s)

    def __getitem__(self, i):
        idx = self.indices[i]
        wm = np.clip(self._resize(self.wafer_maps[idx]), 0, 2)         # (S,S) in {0,1,2}
        rgb = _IMAGE_COLORS[wm].astype(np.float32) / 255.0             # (S,S,3)
        mask = (wm == 2).astype(np.float32)[None]                      # (1,S,S)
        img = torch.from_numpy(rgb.transpose(2, 0, 1).copy())          # (3,S,S)
        return (img, torch.from_numpy(mask),
                torch.tensor(self.class_ids[idx]),
                torch.from_numpy(self.labels8[idx]))


def _nearest(wm, s):
    h, w = wm.shape
    ys = (np.arange(s) * h // s)
    xs = (np.arange(s) * w // s)
    return wm[ys][:, xs].astype(np.uint8)


def make_splits(npz_path: str, seed: int = 42, ratios=(0.8, 0.1, 0.1)):
    """Identical to lightwmnet/lstm/gru: 8:1:1 random split, fixed seed."""
    n = np.load(npz_path)["arr_0"].shape[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
