"""
Path resolution, assuming this package is placed at:

    <PROJECT_ROOT>/src/lightwmnet/

matching your workspace layout (WAFERPROJECT/src/..., WAFERPROJECT/datasets/...,
WAFERPROJECT/checkpoints/...). This lets train.py / evaluate.py default to
sensible paths regardless of the working directory you invoke them from.

If you move the package elsewhere, everything still works -- just pass
--npz-path / --out-dir explicitly on the command line to override these
defaults.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent      # .../src/lightwmnet
SRC_DIR = PACKAGE_DIR.parent                        # .../src
PROJECT_ROOT = SRC_DIR.parent                       # .../WAFERPROJECT

DATASETS_DIR = PROJECT_ROOT / "datasets"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

DEFAULT_NPZ_PATH = DATASETS_DIR / "MixedWM38.npz"
DEFAULT_MASK_CACHE_PATH = DATASETS_DIR / "MixedWM38_masks.npy"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "lightwmnet"
