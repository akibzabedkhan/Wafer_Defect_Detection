# GRU baseline (unofficial, standalone)

A GRU classification baseline for comparison against Table 9 of:

> Z. Hu and Y. Wu, "Lightweight Hybrid Wafer Defect Pattern Network Based on
> Feedforward Efficient Attention," *CAAI Transactions on Intelligence
> Technology*, 2026.

This package is **fully standalone** — it does not import anything from the
`lightwmnet` package, and can be dropped into `src/` independently.

## Scoping note

The paper lists GRU as a generic baseline comparison in Table 9, with no
architectural detail given — no input encoding, hidden size, depth, or
pooling strategy is specified. A GRU is a sequence model and a wafer map is
a 2D image, so *some* choice has to be made about how to turn one into the
other. This implementation makes a standard, defensible choice: each row of
the wafer map is treated as one timestep (a length-(channels × width)
vector), fed through a bidirectional GRU, and the time-averaged hidden state
is passed to a linear classification head. See `model.py` for details.

This is classification-only (no segmentation), matching how the paper
actually reports this baseline.

## Structure

```
gru/
  paths.py           # path resolution (see "Workspace layout" below)
  data/
    dataset.py         # WM38KClassificationDataset, 8:1:1 split
  model.py                # GRUClassifier
  metrics.py                # classification metrics, Table 9 style report
  train.py                    # training loop
  evaluate.py                   # Table 9 style report
```

## Workspace layout

Wired to drop directly into `src/` and auto-find your existing dataset,
matching the lightwmnet package's layout:

```
WAFERPROJECT/
  datasets/
    MixedWM38.npz          <-- used automatically, no flag needed
  checkpoints/
    gru/                     <-- created automatically (best.pt, last.pt, test_idx.npy)
    lightwmnet/               <-- (if you have the lightwmnet package too)
  src/
    gru/                        <-- this package
    lightwmnet/                  <-- (separate, unrelated package)
```

**Important for comparison:** this package uses the same `seed=42` random
split logic as `lightwmnet`, so its `test_idx.npy` will contain the exact
same held-out samples as a LightWMNet run against the same dataset file —
meaning their Table 9 numbers are directly comparable, even though the two
packages share no code.

## Setup

```bash
cd WAFERPROJECT/src
# put the 'gru' folder here, so you have src/gru/...
pip install -r gru/requirements.txt
```

## Usage

Run from `WAFERPROJECT/src/`:

```bash
python -m gru.train
python -m gru.evaluate
```

No flags needed — defaults to native 52×52 resolution (no upsampling
needed, since there's no conv-stride constraint here), 50 epochs, Adam
optimizer with LR reduce-on-plateau. Writes to `checkpoints/gru/`.
