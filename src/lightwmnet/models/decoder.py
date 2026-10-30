"""
Multi-layer MLP decoder ("Mix-MLP"), Section 3.2.1.1, Eq. 4.

Steps (matching the text):
  1. Each stage's feature map is projected to a common channel dim C
     through an MLP (implemented as a Linear applied over the channel
     axis, SegFormer-style).
  2. All projected maps are upsampled to H/4 x W/4 and concatenated
     -> H/4 x W/4 x 4C.
  3. An MLP fuses the concatenated features again.
  4. An MLPHead predicts the segmentation logits, H/4 x W/4 x N_cls.

We also expose the fused H/4 x W/4 x C feature (pre-head) since the
classification branch (Section 3.4 / Eq 15) reads off a pooled version
of it (see models/lightwmnet.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelMLP(nn.Module):
    """Linear projection applied over the channel dimension of a
    (B, C, H, W) tensor -- the 'MLP' referenced throughout Section 3.2.1.1.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Linear(in_ch, out_ch)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)     # (B, HW, C)
        x = self.proj(x)                     # (B, HW, out_ch)
        x = x.transpose(1, 2).reshape(b, -1, h, w)
        return x


class MixMLPDecoder(nn.Module):
    def __init__(self, in_dims, embed_dim: int = 128, num_classes: int = 9,
                 dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.projs = nn.ModuleList([ChannelMLP(d, embed_dim) for d in in_dims])
        self.fuse = ChannelMLP(embed_dim * len(in_dims), embed_dim)
        self.fuse_bn = nn.BatchNorm2d(embed_dim)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, feats, target_size):
        """feats: list of 4 feature maps from the encoder (low->high level).
        target_size: (H/4, W/4) tuple to upsample everything to."""
        ups = []
        for f, proj in zip(feats, self.projs):
            t = proj(f)
            t = F.interpolate(t, size=target_size, mode="bilinear", align_corners=False)
            ups.append(t)
        x = torch.cat(ups, dim=1)
        x = self.fuse(x)
        x = self.act(self.fuse_bn(x))
        fused = self.dropout(x)
        mask_logits = self.head(fused)
        return mask_logits, fused
