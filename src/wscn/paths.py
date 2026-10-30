"""
Path resolution, assuming this package is placed at:

    <PROJECT_ROOT>/src/wscn/

matching the same workspace layout as lightwmnet / lstm / gru
(WAFERPROJECT/src/..., WAFERPROJECT/datasets/..., WAFERPROJECT/checkpoints/...).
Override on the command line with --npz-path / --out-dir.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

DATASETS_DIR = PROJECT_ROOT / "datasets"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

DEFAULT_NPZ_PATH = DATASETS_DIR / "MixedWM38.npz"
DEFAULT_OUT_DIR = CHECKPOINTS_DIR / "wscn"
