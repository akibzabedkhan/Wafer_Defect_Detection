# WaferSegClassNet (WSCN) baseline -- PyTorch port

Port of the official Keras implementation (https://github.com/ckmvigil/WaferSegClassNet,
Nag et al., Computers in Industry 2022) so it can be scored with the same
Table 9 report as LightWMNet / LSTM / GRU. **Not run/tested yet** -- written
from the official source; expect to fix small things on first run.

## Install location
Drop into `WAFERPROJECT/src/wscn/` (same layout as the other packages).
Requires: torch, numpy, opencv-python.

## Run
```
python -m wscn.train    --npz-path ../../datasets/MixedWM38.npz
python -m wscn.evaluate --npz-path ../../datasets/MixedWM38.npz --csv wscn_table9.csv
```
`train --stage pretrain|finetune|all` lets you split the two stages.
Outputs go to `checkpoints/wscn/` (`best.pt`, `test_idx.npy`, `val_idx.npy`, ...).

## What is faithful to the original
- Architecture (encoder 8-16-16-32-64 with separable convs, U-Net decoder, GAP+Dense64+Dense38 head).
- Stage 1: N-pair contrastive pretraining (T=0.05, Adam 1e-3, 100 ep). Stage 2: encoder frozen
  (BN in eval mode, dropout still active, as with Keras `trainable=False`), BCE+Dice + categorical CE, 50 ep.
- ReduceLROnPlateau(0.1, patience 20, min 1e-5), batch 32, 224x224, cv2 INTER_AREA resize,
  RGB colour-mapped input, binary mask = all defect dies (value 2).
- 38-way softmax over label combinations (not 8-way multi-label).

## Deliberate differences (for comparability)
- Same seed-42 8:1:1 split as your other models; best checkpoint chosen on **val**
  (original used the test half for validation/checkpointing).
- Stage 2 starts from the *final* pretrained encoder, like the original's in-memory
  encoder; `--use-best-pretrain` loads the best contrastive checkpoint instead.

## Evaluation
Argmax of the 38-way output is mapped back to the 8-bit label vector and fed to the
identical `ClassificationMeter` (copied from your patched lightwmnet/metrics.py), so
per-combination accuracy / precision / recall / F1 and Avg-WDPn rows match the other models.
Also prints WSCN-native binary mean-IoU/Dice and 38-way top-1 accuracy.

Note: per-combination accuracy is one-vs-rest over all test wafers, so it is dominated
by true negatives -- read it alongside F1.
