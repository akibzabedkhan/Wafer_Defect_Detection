# LightWMNet (unofficial PyTorch reimplementation)

Reimplementation of:

> Z. Hu and Y. Wu, "Lightweight Hybrid Wafer Defect Pattern Network Based on
> Feedforward Efficient Attention," *CAAI Transactions on Intelligence
> Technology*, 2026. https://doi.org/10.1049/cit2.70075

No official code is public, so this was built directly from the paper text,
equations, and figures. It targets **Table 9** (classification F1 per WDP
group) as the primary comparison point, per your request — the segmentation
side is included for completeness (it's how the paper's loss and dual-head
design work) but has a known fidelity gap on mixed defects, explained below.

## What's faithful vs. approximated

| Component | Status |
|---|---|
| FFCa (Fig. 3a, Eqs. 5–6) | Faithful — the spec is unambiguous. |
| Loss combination (Eq. 13), Dice loss (Eq. 14) | Faithful, generalized to multi-class Dice (reduces to Eq. 14 in the binary case). |
| Channel-recalibration "skeleton" (Eqs. 1–3) | Faithful. |
| Segmentation/classification metrics (Eqs. 16–24) | Faithful. |
| Hierarchical encoder stage structure | **Interpreted.** Section 3.2.1's "two-layer, K=7→K=3" description doesn't fully resolve on its own; combined with Fig. 2 (four stages at 1/4, 1/8, 1/16, 1/32) it's implemented as a standard PVT/SegFormer-style overlap-patch-embed hierarchy (stage 1: K=7/S=4/P=3, stages 2–4: K=3/S=2/P=1). |
| FFSa (Fig. 3b, Eqs. 7–12) | **Best-faith reconstruction.** The paper's equations 7–11 have inconsistent indices that don't resolve to a single unambiguous computation graph. The implementation preserves every described ingredient (grouped features, dual H/W pooling + conv1d + sigmoid, a softmax-gated branch and a plain-conv branch summed together, feedforward block with residual) but the exact wiring is a guess. See the docstring in `models/attention.py`. |
| Pixel-level segmentation masks | **Approximated at the data layer**, not the model layer — see below. |
| Classification loss (Eq. 15) | Implemented as multi-label BCE (the standard generalization of the paper's one-hot cross-entropy once you allow more than one active bit, which mixed-defect samples require). |

## The one thing that matters for Table 9: the data

WM38K/MixedWM38 ships as a `.npz` with:
- `arr_0`: `(N, 52, 52)`, values `{0=blank, 1=normal die, 2=defective die}`
- `arr_1`: `(N, 8)` multi-label one-hot, bit order `[Center, Donut, Edge-Loc,
  Edge-Ring, Loc, Near-full, Scratch, Random]` (confirmed against the
  dataset's public repo).

**There are no pixel-level masks in the raw data.** The paper generates them
via connected-component analysis + area filtering (Section 3.1), which is
implemented in `data/preprocess.py`. For **mixed**-defect wafers, knowing
*which* pixels belong to *which* overlapping defect type isn't recoverable
from the array alone, and the paper doesn't specify a disambiguation method
beyond "connected domain analysis." This implementation assigns the shared
defect region to the first active label bit as a documented approximation —
it will understate the segmentation quality (Table 4 style) on mixed
defects, but **does not affect the classification numbers**, since the
classification head is trained directly against the true `arr_1` vector, not
against the generated masks. This is why the scope was split this way: Table
9 reproduction should be reliable even though the segmentation side is
approximate.

If you later want faithful mixed-defect masks, that needs per-class shape
heuristics (e.g. border-ring detection for Edge-Ring, elongated-blob
detection for Scratch) that go beyond what the paper discloses — happy to
build that next if you need it.

## Structure

```
lightwmnet/
  paths.py            # path resolution -- see "Workspace layout" below
  data/
    preprocess.py   # connected-component mask generation (Sec. 3.1)
    dataset.py       # WM38KDataset, 8:1:1 split (Sec. 4.1)
  models/
    attention.py      # ChannelRecalibration, FFCa, FFSa, AttentionBlock
    encoder.py          # HierarchicalAttentionEncoder (4 stages)
    decoder.py            # MixMLPDecoder (Eq. 4)
    lightwmnet.py           # full model, dual seg+cls heads
  losses.py                  # Dice + BCE combined loss (Eqs. 13-15)
  metrics.py                   # PA/mPA/IoU/mIoU/Dice, Acc/Prec/Rec/F1, WDP grouping
  train.py                       # training loop (Table 3 hyperparameters)
  evaluate.py                      # Table 4 / Table 9 / Table 10 style report
```

## Workspace layout

This package is wired to drop directly into `src/` and auto-find your
existing dataset/checkpoint folders, i.e.:

```
WAFERPROJECT/
  datasets/
    MixedWM38.npz          <-- used automatically, no flag needed
  checkpoints/
    lightwmnet/             <-- created automatically (best.pt, last.pt, test_idx.npy)
  src/
    lightwmnet/              <-- this package
      train.py
      evaluate.py
      ...
```

`paths.py` resolves `<project_root>` as two levels up from itself
(`src/lightwmnet/paths.py` -> `src/` -> `WAFERPROJECT/`), then defaults to
`datasets/MixedWM38.npz` and `checkpoints/lightwmnet/`. If you ever move the
package or rename the dataset file, just pass `--npz-path` / `--out-dir`
explicitly to override.

## Setup

```bash
cd WAFERPROJECT/src
# put the 'lightwmnet' folder here, so you have src/lightwmnet/...
pip install -r lightwmnet/requirements.txt
```

## Usage

Run everything from `WAFERPROJECT/src/` (or anywhere, using explicit paths):

```bash
# (optional) precompute masks once instead of generating them on the fly
python -m lightwmnet.data.preprocess ../datasets/MixedWM38.npz ../datasets/MixedWM38_masks.npy

# train -- no flags needed, defaults to ../datasets/MixedWM38.npz and
# ../checkpoints/lightwmnet/. Hyperparameters match Table 3 (SGD, poly LR,
# lr=0.01, momentum=0.9, wd=5e-4, 100 epochs).
python -m lightwmnet.train --mask-cache-path ../datasets/MixedWM38_masks.npy

# evaluate -> Table 4 / Table 9 / Table 10 style report on the held-out test split
# also no flags needed -- reads checkpoints/lightwmnet/best.pt and test_idx.npy automatically
python -m lightwmnet.evaluate --mask-cache-path ../datasets/MixedWM38_masks.npy
```

`--batch-size 128` at `--img-size 256` (the defaults) is memory-heavy (the
paper used an RTX 4080Ti); pass `--batch-size 32` or similar if you hit OOM
-- the poly LR schedule scales with however many iterations you actually
run, so it'll still behave sensibly.

## Verified

The full pipeline (model forward/backward, loss, dataset, train loop, eval
loop) has been smoke-tested end-to-end on synthetic data matching the
WM38K `.npz` schema — shapes, gradients, and the training/eval scripts all
run cleanly. It has **not** been trained on your real data or benchmarked
against the paper's reported numbers yet; that's the natural next step once
you point it at your actual file.

## Suggested next steps

1. Point `--npz-path` at your real WM38K `.npz` and run a short training job
   (e.g. 5–10 epochs) to sanity-check loss curves before committing to the
   full 100-epoch run from Table 3.
2. Compare your `evaluate.py` output against Table 9's per-WDP-group F1
   scores.
3. If FFSa's approximation looks like it's the bottleneck (e.g. segmentation
   IoU/Dice much lower than Table 4's numbers even on single-defect
   samples), that module is the first place to revisit.
4. Once this baseline is validated, come back for the other models in
   Table 9 (DCNet, GRU, LSTM, DenseNet, ResNet, MSF-Trans, WSCN, Seg-based,
   MER-Net) for the full comparison.
