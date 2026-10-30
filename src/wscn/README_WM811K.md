# WSCN on WM-811K (additions to the wscn package)

Unzip over `src/wscn/` (adds files only; nothing existing is modified).

```
python -m wscn.train_wm811k
python -m wscn.evaluate_wm811k
```

- Uses the same cache (`datasets/wm811k_singles_52.npz`), stratified 80/20 split, val-from-train carve-out
  and sampler policies as your LightWMNet WM-811K run, so the TEST wafers are identical.
  If the cache already exists nothing is rebuilt; otherwise it is built through your
  `SpatialWm811K.load_wm811k_singles()` (`--spatial-dir`).
- 9-way softmax (8 single defects + None) instead of the 38-way head used on MixedWM38.
- Same two-stage WSCN recipe (contrastive pretrain -> frozen-encoder finetune), checkpoint on best val macro-F1(9).
- Reports with your `wafer_metrics` (copied verbatim as `metrics_wm811k.py`), outputs in `checkpoints/wscn_wm811k/`.
- Defaults to your LightWMNet parity settings (legacy sampler, flip/rot90 augmentation);
  `--sampler none --no-augment` gives the original WSCN behaviour.
- Untested; use `--samples-per-epoch` / `--img-size` to cut runtime.
