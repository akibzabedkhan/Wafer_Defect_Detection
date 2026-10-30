# LSTM baseline (unofficial, standalone)

An LSTM classification baseline for comparison against Table 9 of:

> Z. Hu and Y. Wu, "Lightweight Hybrid Wafer Defect Pattern Network Based on
> Feedforward Efficient Attention," *CAAI Transactions on Intelligence
> Technology*, 2026.

This package is **fully standalone** — it does not import anything from the
`lightwmnet` or `gru` packages, and can be dropped into `src/` independently.

## Scoping note

The paper lists LSTM as a generic baseline comparison in Table 9, with no
architectural detail given — no input encoding, hidden size, depth, or
pooling strategy is specified. An LSTM is a sequence model and a wafer map
is a 2D image, so *some* choice has to be made about how to turn one into
the other. This implementation makes a standard, defensible choice —
identical in spirit to the GRU baseline for consistency: each row of the
wafer map is treated as one timestep (a length-(channels × width) vector),
fed through a bidirectional LSTM, and the time-averaged hidden state is
passed to a linear classification head. See `model.py` for details.

This is classification-only (no segmentation), matching how the paper
actually reports this baseline.

## Structure

```
lstm/
  paths.py           # path resolution (see "Workspace layout" below)
  data/
    dataset.py         # WM38KClassificationDataset, 8:1:1 split
  model.py                # LSTMClassifier
  metrics.py                # classification metrics, Table 9 style report
  train.py                    # training loop
  evaluate.py                   # Table 9 style report
```

## Workspace layout

Wired to drop directly into `src/` and auto-find your existing dataset,
matching the lightwmnet/gru packages' layout:

```
WAFERPROJECT/
  datasets/
    MixedWM38.npz          <-- used automatically, no flag needed
  checkpoints/
    lstm/                    <-- created automatically (best.pt, last.pt, test_idx.npy)
    gru/                      <-- (if you have the gru package too)
    lightwmnet/                <-- (if you have the lightwmnet package too)
  src/
    lstm/                        <-- this package
    gru/                          <-- (separate, unrelated package)
    lightwmnet/                    <-- (separate, unrelated package)
```

**Important for comparison:** this package uses the same `seed=42` random
split logic as `lightwmnet` and `gru`, so its `test_idx.npy` will contain
the exact same held-out samples as those runs against the same dataset file
— meaning their Table 9 numbers are directly comparable, even though the
packages share no code.

## Setup

```bash
cd WAFERPROJECT/src
# put the 'lstm' folder here, so you have src/lstm/...
pip install -r lstm/requirements.txt
```

## Usage

Run from `WAFERPROJECT/src/`:

```bash
python -m lstm.train
python -m lstm.evaluate
```

No flags needed — defaults to native 52×52 resolution (no upsampling
needed, since there's no conv-stride constraint here), 50 epochs, Adam
optimizer with LR reduce-on-plateau. Writes to `checkpoints/lstm/`.
