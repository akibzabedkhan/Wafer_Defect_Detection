"""New Class for handling parameters for the per die segmentation task
"""

#Uses GPU instead of CPU
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WM811K_data = "datasets/WM811K.pkl"

WM38K_data = "datasets/MixedWM38.npz"
image_size = 52

background_label = -1
good_die_label = 0
defect_label = 1

"""Known class labels for each defect type"""
WM38K_classes = [
    'Center',       
    'Donut',       
    'Edge-Loc',    
    'Edge-Ring',   
    'Loc',    
    'Near-full',      
    'Scratch',     
    'Random',           
    'none'
]

#Number of classes refer to each defect plus the none class
number_of_classes = 9

#Threshold doesnt need a none class as none isnt predicted by the model
Class_threshold = {
    0: 0.55,  # Center
    1: 0.5,  # Donut
    2: 0.45,  # Edge-Loc
    3: 0.8,  # Edge-Ring
    4: 0.4,  # Loc
    5: 0.5,  # Near-Full
    6: 0.15, # Scratch 
    7: 0.5,  # Random
}

#Variables for training
batch_size = 32
epochs = 105
learning_rate = 0.0001
weight_decay = 1e-4
loss_ignore_index = -1
mixed_precision = 999
checkpoint_dir = "checkpoints/"
Dropout_amount = 0.00




