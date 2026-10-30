import numpy as np
import torch
from torch.utils.data import Dataset
import sys
import os

sys.path.append(os.path.dirname(__file__))
from segmentConfig import (WM38_CLASS_NAMES)

#We need to build wafer masks in order for segmentation to work.
#Each pixel will get assigned a vector for each defect class
#H,w is height and width of image. Here its always 52 by 52
def build_multihot_mask(wafer_map, label_vector):
    """
    wafer_map    : 2D numpy array [H, W], values {0, 1, 2}
    label_vector : 1D numpy array [8], multi-hot defect label

    Returns:
        mask : float32 array [H, W, 8]
               background pixels → row of -1s
               good die pixels   → row of 0s
               defective pixels  → copy of label_vector
    """
    H, W = wafer_map.shape
    mask = np.zeros((H, W, 8), dtype = np.float32)

    mask[wafer_map == 0] = -1.0          # background
                                         # good die → already 0
    mask[wafer_map == 2] = label_vector.astype(np.float32)  # defective

    return mask


class WM38SegDataset(Dataset):
    """
    Returns per sample:
        image : float32 tensor [1, H, W]
        mask  : float32 tensor [H, W, 8]
        label : float32 tensor [9]
    """
    #makes all masks upfront before training 
    def __init__(self, images, labels_onehot, augment=False):
        self.images        = images
        self.labels_onehot = labels_onehot
        self.augment       = augment

        print("Building multi-hot masks...")
        self.masks = np.stack([
            build_multihot_mask(images[i], labels_onehot[i, :8])
            for i in range(len(images))
        ])
        print(f"Masks built: {self.masks.shape}")

    def __len__(self):
        return len(self.images)
    
    #Gives a 50% chance to flip horizontally, 50% chance to flip vertically, and 25% chance to rotate by 90 degrees (or 180 or 270)
    #does this for both mask and actual image 
    def _augment(self, image, mask):
        if torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[2])
            mask  = torch.flip(mask,  dims=[1])

        if torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[1])
            mask  = torch.flip(mask,  dims=[0])

        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            image = torch.rot90(image, k, dims=[1, 2])
            mask  = torch.rot90(mask,  k, dims=[0, 1])

        return image, mask

    def __getitem__(self, idx):
        #Changes all pixel values to half so: 0 → 0, 1 → 0.5, 2 → 1.0
        image = torch.tensor(
            self.images[idx] / 2.0, dtype=torch.float32
        ).unsqueeze(0)

        #Unsqueeze adds the additional tensor for the image despite it being grayscale
        mask = torch.tensor(
            self.masks[idx], dtype=torch.float32
        )
        #returns the 9 class vector for the image for classification
        label = torch.tensor(
            self.labels_onehot[idx], dtype=torch.float32
        )

        if self.augment:
            image, mask = self._augment(image, mask)

        return image, mask, label