# 38K segmentation U-Net on the shared 8:1:1 split (additive)

Put these files in the same folder as segmentTrain.py (nothing existing is modified). From the PROJECT ROOT:

    python <folder>/segmentTrainShared.py --epochs 3      # quick test
    python <folder>/segmentTrainShared.py                 # full run (85 epochs from segmentConfig)
    python <folder>/segmentTrainShared.py --eval-only     # re-score checkpoints/segment_shared/best.pt

* Split = seed-42 permutation, 80/10/10 -- identical to LightWMNet/WSCN/LSTM/GRU. If
  checkpoints/lightwmnet/test_idx.npy exists, the script verifies the test wafers match it
  (--reference-test-idx to point at another model's file).
* Checkpoint / LR schedule / early stopping use VAL only; TEST is scored once at the end.
* Outputs in checkpoints/segment_shared/: best.pt, splits.npz, test_idx.npy, history.json,
  test_metrics.json, test_per_combination.csv (F1/precision/recall/accuracy per combo, in %).
* Report adds per-combination accuracy and "WDP1+Normal" (the paper's Avg-WDP1 definition).
* Untested on GPU (metrics module was cross-checked against the original on random data).
