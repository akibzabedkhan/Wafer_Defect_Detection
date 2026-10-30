"""
src/train_cnn_shared.py
Trains the 5-layer CNN on the SHARED 8:1:1 MixedWM38 split used by
gru / lstm / lightwmnet / wscn / segment_shared, so its Table 9 numbers are
directly comparable. Same model and hyperparameters as train_cnn.py; only the
split and checkpoint selection (lowest val loss instead of last epoch) change.

Nothing existing is modified -- writes to checkpoints/cnn_shared/.

Usage (from the project root):
    python -m src.cnn.train_cnn_shared
"""
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cnn.config import WM38Data, CNN_EPOCHS, device
from src.cnn.dataLoad import loadWM38
from src.cnn.model import buildModel

OUT_DIR = "checkpoints/cnn_shared"
GRU_TEST_IDX = "checkpoints/gru/test_idx.npy"
BATCH_SIZE = 64
SEED = 42


def make_splits(n, seed=SEED, ratios=(0.8, 0.1, 0.1)):
    """Identical to gru/data/dataset.py make_splits."""
    perm = np.random.RandomState(seed).permutation(n)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


@torch.no_grad()
def evaluate_loss(model, loader, criterion):
    model.eval()
    total, n = 0.0, 0
    for image, labels in loader:
        image, labels = image.to(device), labels.to(device)
        total += criterion(model(image), labels).item()
        n += 1
    return total / max(n, 1)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    images, labels = loadWM38()          # images /2.0 -> {0, 0.5, 1}; labels [N, 9]
    train_idx, val_idx, test_idx = make_splits(len(images))

    if os.path.exists(GRU_TEST_IDX):
        same = np.array_equal(np.sort(np.load(GRU_TEST_IDX)), np.sort(test_idx))
        print(f"Test split identical to {GRU_TEST_IDX}: {same}")
        if not same:
            raise RuntimeError("Shared test split does not match the GRU run -- aborting.")

    np.save(os.path.join(OUT_DIR, "test_idx.npy"), test_idx)
    np.save(os.path.join(OUT_DIR, "val_idx.npy"), val_idx)

    def loader(idx, shuffle):
        ds = TensorDataset(torch.tensor(images[idx]), torch.tensor(labels[idx]).float())
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader, val_loader = loader(train_idx, True), loader(val_idx, False)
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    model, criterion, optimizer = buildModel()

    best_val = float("inf")
    for epoch in range(CNN_EPOCHS):
        model.train()
        t0 = time.time()
        running = 0.0
        for image, target in train_loader:
            image, target = image.to(device), target.to(device)
            loss = criterion(model(image), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()

        train_loss = running / len(train_loader)
        val_loss = evaluate_loss(model, val_loader, criterion)
        msg = (f"  Epoch [{epoch+1:>3}/{CNN_EPOCHS}] | train_loss={train_loss:.4f} "
               f"val_loss={val_loss:.4f} ({time.time() - t0:.1f}s)")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))
            msg += "  <- saved"
        print(msg)

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "last.pt"))
    print(f"\nBest val_loss={best_val:.4f}. Checkpoints in {OUT_DIR} (best.pt, last.pt)")


if __name__ == "__main__":
    main()
