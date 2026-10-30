import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.append(os.path.dirname(__file__))
from segmentConfig import (
    NUM_SEG_CLASSES,
    SEG_LEARNING_RATE,
    SEG_WEIGHT_DECAY,
    device,
    Dropout_amount
)


# ─────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    """
    Two consecutive Conv → BatchNorm → ReLU blocks.
    This is the core repeated unit in U-Net.
    in_ch  → out_ch → out_ch
    """
    def __init__(self, in_ch, out_ch, dropout = Dropout_amount):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """
    Downsampling step: MaxPool2d to halve spatial size, then DoubleConv.
    This is the encoder path — shrinks the image, grows the channels.
    """
    def __init__(self, in_ch, out_ch, dropout = Dropout_amount):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, dropout),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """
    Upsampling step: bilinear upsample to double spatial size,
    then concatenate the matching encoder feature map (skip connection),
    then DoubleConv.

    The skip connection is the key idea in U-Net — it passes fine
    spatial detail from the encoder directly to the decoder so the
    model knows exactly where things are, not just what they are.
    """
    def __init__(self, in_ch, out_ch, dropout = Dropout_amount):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle size mismatch from odd input dimensions
        # e.g. 52 → 26 → 13 — padding needed when going back up
        if x.shape != skip.shape:
            x = F.pad(x, [0, skip.shape[3] - x.shape[3],
                          0, skip.shape[2] - x.shape[2]])

        # Concatenate along channel dimension
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────
# U-Net
# ─────────────────────────────────────────────────────────────────
class SegmentationUNet(nn.Module):
    """
    Lightweight U-Net for wafer die segmentation.

    Input  : [B, 1,  52, 52]  — single channel wafer map
    Output : [B, 8,  52, 52]  — 8 defect class scores per die
                                 (raw logits, not sigmoid)

    Architecture:
        Encoder:  1 → 32 → 64 → 128
        Bottleneck:    128 → 256
        Decoder:  256+128 → 128 → 64+64 → 64 → 32+32 → 32
        Head:     32 → 8
    """
    def __init__(self, dropout = 0.0):
        super().__init__()

        # ── Encoder ─────────────────────────────────────────────
        # Each Down halves H and W, doubles channels
        # Input 52x52 → 26x26 → 13x13 → 6x6
        self.enc1 = DoubleConv(1, 32, dropout)   # [B,  1, 52, 52] → [B,  32, 52, 52]
        self.enc2 = Down(32, 64, dropout)         # [B, 32, 52, 52] → [B,  64, 26, 26]
        self.enc3 = Down(64, 128, dropout)        # [B, 64, 26, 26] → [B, 128, 13, 13]

        # ── Bottleneck ───────────────────────────────────────────
        # Deepest point — most abstract features, smallest spatial size
        self.bottleneck = Down(128, 256, dropout)  # [B, 128, 13, 13] → [B, 256, 6, 6]

        # ── Decoder ─────────────────────────────────────────────
        # Each Up doubles H and W, uses skip connection from encoder
        # in_ch = bottleneck_ch + matching_encoder_ch
        self.dec3 = Up(256 + 128, 128, dropout)   # [B, 384,  6,  6] → [B, 128, 13, 13]
        self.dec2 = Up(128 + 64,   64, dropout)   # [B, 192, 13, 13] → [B,  64, 26, 26]
        self.dec1 = Up(64  + 32,   32, dropout)   # [B,  96, 26, 26] → [B,  32, 52, 52]

        # ── Output head ─────────────────────────────────────────
        # 1x1 conv maps 32 channels → 8 defect class scores per pixel
        # No activation here — BCEWithLogitsLoss expects raw logits
        self.head = nn.Conv2d(32, 8, kernel_size=1)

    def forward(self, x):
        # Encoder — save outputs for skip connections
        e1 = self.enc1(x)           # [B,  32, 52, 52]
        e2 = self.enc2(e1)          # [B,  64, 26, 26]
        e3 = self.enc3(e2)          # [B, 128, 13, 13]

        # Bottleneck
        b  = self.bottleneck(e3)    # [B, 256,  6,  6]

        # Decoder — each step uses the matching encoder output
        d3 = self.dec3(b,  e3)     # [B, 128, 13, 13]
        d2 = self.dec2(d3, e2)     # [B,  64, 26, 26]
        d1 = self.dec1(d2, e1)     # [B,  32, 52, 52]

        # Output: raw logits per class per pixel
        return self.head(d1)        # [B,   8, 52, 52]


# ─────────────────────────────────────────────────────────────────
# Build function
# ─────────────────────────────────────────────────────────────────
def buildSegModel(lr = SEG_LEARNING_RATE, weight_decay = SEG_WEIGHT_DECAY, dropout = Dropout_amount):
    """
    Instantiates the model, loss, and optimizer.
    Called from segmentTrain.py.

    Loss: BCEWithLogitsLoss
        - Combines sigmoid + binary cross entropy in one stable step
        - Works per-class independently — right for multi-hot labels
        - Background pixels are masked out manually in the train loop

    Returns: model, criterion, optimizer
    """
    model = SegmentationUNet(dropout = dropout).to(device)

    criterion = nn.BCEWithLogitsLoss(reduction = 'none')
    # reduction='none' keeps per-pixel losses so we can
    # apply our background mask before averaging

    optimizer = torch.optim.Adam(model.parameters(),lr = lr, weight_decay = weight_decay,)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model built — trainable parameters: {total_params:,}")

    return model, criterion, optimizer