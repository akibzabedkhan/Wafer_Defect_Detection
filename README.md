# Semiconductor Wafer Defect Segmentation and Classification for Yield Analysis using U-Net architecture

This github contains the code for models, trained checkpoints, and visualizations created during research. 
Each defect-detection model is compared against the MixedWM38K and WM-811K datasets. The SpatialU-net and 
LightWMNet are trained with mixed wafers for comparison and the SpatialU-net is used for a yield analysis 
on the WM38K dataset.

## Setup
Python 3.12 with: 
torch 
numpy 
scikit-learn 
scipy 
pandas 
matplotlib 
opencv-python

## Download the datasets into a datasets/ folder at the project root:
- datasets/MixedWM38.npz: https://github.com/Junliangwangdhu/WaferMap
- datasets/WM811K.pkl: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

## Saved checkpoints
Certain pre-trained checkpoints are saved in order to reproduce results.


## In order to run tests:
**From the project root:**

```
python -m src.cnn.train_cnn_shared            # CNN, MixedWM38
python -m src.cnn.eval_cnn_shared
python -m src.cnn.train_cnn_wm811k            # CNN, WM-811K (evaluates at the end)

python src/Segmentation/segmentTrainShared.py # Segmentation U-Net, MixedWM38
python src/Segmentation/segmentEvalShared.py

python src/SpatialSegment/SpatialTrain.py     # Spatial U-Net
python src/SpatialSegment/SpatialHoldoutEval.py
python src/SpatialSegment/SpatialEvalPseudo.py
python src/SpatialSegment/SpatialYield.py
```

**From src/:**

```
python -m gru.train          && python -m gru.evaluate
python -m lstm.train         && python -m lstm.evaluate
python -m lightwmnet.train   && python -m lightwmnet.evaluate
python -m wscn.train         && python -m wscn.evaluate
python -m <model>.train_wm811k && python -m <model>.evaluate_wm811k   # WM-811K versions
```

## Preprocessed data
data_preprocessing/ contains the preprocessing and synthetic data code.
Copy the files in data_preprocessing/processed/ into datasets/ before running the scripts.
