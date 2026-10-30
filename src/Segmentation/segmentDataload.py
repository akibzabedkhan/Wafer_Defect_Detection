import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
import sys
import os

sys.path.append(os.path.dirname(__file__))
from segmentConfig import (
    WM38_DATA_PATH,
    SEG_BATCH_SIZE,
    WM38_CLASS_NAMES,
)
from segmentData import WM38SegDataset

#Many models use weighted sampling to deal with class imbalence 
def make_weighted_sampler(labels_onehot):
    #deals with class imbalence, takes the number of instances of each class and give more weight to those with less
    #clip prevents divide by zero
    class_counts  = labels_onehot[:, :8].sum(axis=0).clip(min=1)
    class_weights = 1.0 / class_counts

    #if a wafer has mult. defects it gets the highest weight
    sample_weights = np.array([
        class_weights[np.where(labels_onehot[i, :8] == 1)[0]].max()
        if labels_onehot[i, :8].sum() > 0
        else class_weights.min()
        for i in range(len(labels_onehot))
    ])
    #Pytorch sampler which samples based off the weights 
    return WeightedRandomSampler(
        weights     = torch.tensor(sample_weights, dtype=torch.float32),
        num_samples = len(sample_weights),
        #This lets the same sample be used mult. times if high weight
        replacement = True,
    )



def getSegmentationLoaders(batch_size = SEG_BATCH_SIZE, test_split = 0.2, random_state = 42):
    """
    Loads MixedWM38, builds multi-hot masks, returns DataLoaders.
    Split: 80% train | 20% test (stratified)
    """
    print("Loading MixedWM38...")
    data = np.load(WM38_DATA_PATH)
    #Loads the images and labels with 52x52 and 8 defect class multihot vector
    raw_images = data['arr_0']              # [N, 52, 52]
    raw_labels = data['arr_1']              # [N, 8]

    # Add 9th no-defect dimension
    no_defect = (raw_labels.sum(axis = 1, keepdims = True) == 0).astype(np.float32)
    labels    = np.concatenate([raw_labels, no_defect], axis = 1)  # [N, 9]

    print(f"Total samples: {len(raw_images)}")
    print(f"\nClass distribution:")
    for i, name in enumerate(WM38_CLASS_NAMES):
        print(f"  {name:12s}: {int(labels[:, i].sum()):5d} wafers")

    # Stratify splits by dominant class making it so that the split is equal amonng the classes
    dominant = np.argmax(labels, axis=1)
    idx      = np.arange(len(raw_images))

    idx_train, idx_test = train_test_split(
        idx,
        test_size    = test_split,
        random_state = random_state,
        stratify     = dominant,
    )

    print(f"\nSplit — Train: {len(idx_train)} | Test: {len(idx_test)}")

    # Build datasets
    train_dataset = WM38SegDataset(
        #Augement flips the training data for varied training
        raw_images[idx_train], labels[idx_train], augment = True
    )
    test_dataset = WM38SegDataset(
        raw_images[idx_test],  labels[idx_test],  augment = False
    )

    # Weighted sampler for training only
    train_sampler = make_weighted_sampler(labels[idx_train])

    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        #shuffled by weited sampler
        sampler = train_sampler,
        num_workers = 0,
        #cpu to gpu
        pin_memory = True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size = batch_size,
        shuffle = False,
        #worth to increase speed of testing
        num_workers = 0,
        pin_memory = True,
    )

    return train_loader, test_loader, idx_train, idx_test