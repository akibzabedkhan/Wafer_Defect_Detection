"""Entire class for handling parameters for Segmenattion 38K
If you need to change paarameters for hyperparameters look to SegmentHyperParam.py"""


#Uses GPU instead of CPU
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Path to the dataset
WM38_DATA_PATH = "datasets/MixedWM38.npz"

#Every image is 52 X 52 in this dataset
IMG_SIZE = 52         #correct size for wm38K

#Labels for each die
SEG_BACKGROUND  = -1
SEG_GOOD_DIE    =  0
SEG_DEFECT_BASE =  1

# ─────────────────────────────────────────────
# Class names
# Index in this list + SEG_DEFECT_BASE = mask value
# e.g. 'Center' is index 0 → mask value 1
#      'Donut'  is index 1 → mask value 2  etc.
# ─────────────────────────────────────────────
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
#Number of classes
NUM_SEG_CLASSES = 9

#Base variables to work off of
SEG_BATCH_SIZE      = 32
SEG_EPOCHS          = 85
SEG_LEARNING_RATE   = 0.0001
SEG_WEIGHT_DECAY    = 1e-4
SEG_LOSS_IGNORE_IDX = -1    
PATIENCE            = 999 
MIXED_PRECISION     = True  
CHECKPOINT_DIR      = "checkpoints/"
Dropout_amount = 0.0