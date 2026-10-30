import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(__file__))
from segmentConfig import (
    SEG_LEARNING_RATE,
    SEG_WEIGHT_DECAY,
    device,
    Dropout_amount,
)
from segmentModel import DoubleConv, Down, Up


# ─────────────────────────────────────────────────────────────────
# Classification head
# ─────────────────────────────────────────────────────────────────
class ClassificationHead(nn.Module):
    """
    Small head off the bottleneck feature map.

    Pools the bottleneck's most abstract, global features and predicts
    the 8-bit multi-hot defect combo directly — a whole-wafer decision,
    trained against the real ground-truth label vector. This decouples
    "which combo is this wafer" from "is this pixel defective," instead
    of reconstructing the combo from thresholded per-pixel predictions.
    """
    def __init__(self, in_ch=256, num_classes=8, dropout=Dropout_amount):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.pool(x)
        return self.fc(x)  # raw logits [B, num_classes]


# ─────────────────────────────────────────────────────────────────
# U-Net + classification head
# ─────────────────────────────────────────────────────────────────
class SegClassUNet(nn.Module):
    """
    Same encoder/bottleneck/decoder as SegmentationUNet (segmentModel.py),
    plus a dedicated classification head branching off the bottleneck.

    Returns:
        seg_logits   : [B, 8, H, W]  — per-pixel defect logits (unchanged)
        class_logits : [B, 8]        — whole-wafer combo logits (new)
    """
    def __init__(self, dropout=Dropout_amount):
        super().__init__()

        # ── Encoder (identical to SegmentationUNet) ────────────
        self.enc1 = DoubleConv(1, 32, dropout)
        self.enc2 = Down(32, 64, dropout)
        self.enc3 = Down(64, 128, dropout)
        self.bottleneck = Down(128, 256, dropout)

        # ── Decoder (identical to SegmentationUNet) ────────────
        self.dec3 = Up(256 + 128, 128, dropout)
        self.dec2 = Up(128 + 64, 64, dropout)
        self.dec1 = Up(64 + 32, 32, dropout)

        # ── Heads ───────────────────────────────────────────────
        self.seg_head = nn.Conv2d(32, 8, kernel_size=1)
        self.class_head = ClassificationHead(in_ch=256, num_classes=8, dropout=dropout)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        d3 = self.dec3(b, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        seg_logits = self.seg_head(d1)          # [B, 8, 52, 52]
        class_logits = self.class_head(b)       # [B, 8]

        return seg_logits, class_logits


# ─────────────────────────────────────────────────────────────────
# Build function
# ─────────────────────────────────────────────────────────────────
def buildSegClassModel(lr=SEG_LEARNING_RATE, weight_decay=SEG_WEIGHT_DECAY, dropout=Dropout_amount):
    """
    Instantiates the model, both loss functions, and optimizer.

    seg_criterion   : BCEWithLogitsLoss(reduction='none') — masked manually
                      in the train loop, exactly as in segmentModel.py
    class_criterion : BCEWithLogitsLoss() — standard multi-label loss
                      against the real ground-truth 8-bit label vector
    """
    model = SegClassUNet(dropout=dropout).to(device)

    seg_criterion = nn.BCEWithLogitsLoss(reduction='none')
    class_criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model built (Seg+Class) — trainable parameters: {total_params:,}")

    return model, seg_criterion, class_criterion, optimizer
