#File for easily editing settings

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Datasets
WM38Data = "datasets/MixedWM38.npz"
WM811KData = "datasets/WM811K.pkl"

#Imaging for segmentation
IMG_SIZE = 52
NUM_CLASSES_SEG = 9

WM38_CLASS_NAMES = [
    'Center',
    'Donut',
    'Edge-Loc',
    'Edge-Ring',
    'Loc',
    'Near-full',
    'Scratch',
    'Random',
    'None',
]

CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Scratch', 'Random', 'none']

WM811K_LABEL_MAP = {
    'Center'    : 0,
    'Donut'     : 1,
    'Edge-Loc'  : 2,
    'Edge-Ring' : 3,
    'Loc'       : 4,
    'Near-full' : 5,
    'Scratch'   : 6,
    'Random'    : 7,
    'none'      : 8
}

#mask labels for segmentation
SEG_BACKGROUND_LABEL = -1
SEG_GOOD_LABEL = 0
SEG_DEFECT_BASE = 1

# CNN
CNN_EPOCHS = 50
CNN_LEARNING_RATE = 0.0001
CNN_DROPOUT = 0.25


