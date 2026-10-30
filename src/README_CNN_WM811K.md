# 5-layer CNN on WM-811K (additions; standalone files in src/)

Unzip into `src/` (adds 4 new files + this README; nothing existing is modified).
Run from the PROJECT ROOT (same as train_cnn.py):

    python -m src.train_cnn_wm811k
    python -m src.eval_cnn_wm811k

- Same cache (`datasets/wm811k_singles_52.npz`), stratified split and "legacy" sampler as the
  LightWMNet / WSCN WM-811K runs -> identical TEST wafers. Flip/rot90 augmentation on by default.
- Model/loss/lr/dropout come from src/model.py + src/config.py unchanged (9 outputs, BCEWithLogits).
- Checkpoint = best val macro-F1(9). Outputs in `checkpoints/cnn_wm811k/`.
- Report uses wafer_metrics (verbatim copy), so numbers line up with the other models.
- Untested. `--epochs` / `--samples-per-epoch` control runtime; `--decode argmax` for single-label decoding.
