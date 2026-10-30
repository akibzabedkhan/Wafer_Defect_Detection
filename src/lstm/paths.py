"""
Path resolution, assuming this package is placed at:

    <PROJECT_ROOT>/src/lstm/

matching your workspace layout (WAFERPROJECT/src/..., WAFERPROJECT/datasets/...,
WAFERPROJECT/checkpoints/...). This lets train.py / evaluate.py default to
sensible paths regardless of the working directory you invoke them from.

This package is fully standalone -- it does not import anything from the
lightwmnet or gru packages.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent      # .../src/lstm
SRC_DIR = PACKAGE_DIR.parent                        # .../src
PROJECT_ROOT = SRC_DIR.parent                       # .../WAFERPROJECT

DATASETS_DIR = PROJECT_ROOT / "datasets"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

DEFAULT_NPZ_PATH = DATASETS_DIR / "MixedWM38.npz"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "lstm"
