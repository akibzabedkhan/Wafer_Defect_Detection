"""
Hierarchical Attention Encoder (Section 3.2.1, Figure 2).

Interpretation used here (see README for the reasoning): a 4-stage
overlap-patch-embed hierarchy in the style of PVT/SegFormer.
  Stage 1: K=7, S=4, P=3  -> H/4  x W/4  x C1
  Stage 2: K=3, S=2, P=1  -> H/8  x W/8  x C2
  Stage 3: K=3, S=2, P=1  -> H/16 x W/16 x C3
  Stage 4: K=3, S=2, P=1  -> H/32 x W/32 x C4
Each stage = OverlapPatchEmbed -> [AttentionBlock] * depth -> BatchNorm2d,
matching the "AttenBlock -> BatchNorm" boxes per stage in Figure 2.
"""
import torch.nn as nn

from .attention import AttentionBlock


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int, padding: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding)
        self.norm = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.norm(self.proj(x))


class EncoderStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int, padding: int,
                 depth: int, reduction: int, ffsa_groups: int, ffca_k: int,
                 mlp_ratio: int, drop: float, drop_path: float):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(in_ch, out_ch, kernel, stride, padding)
        self.blocks = nn.ModuleList([
            AttentionBlock(out_ch, reduction=reduction, ffsa_groups=ffsa_groups,
                            ffca_k=ffca_k, mlp_ratio=mlp_ratio, drop=drop,
                            drop_path=drop_path)
            for _ in range(depth)
        ])
        self.norm = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x


class HierarchicalAttentionEncoder(nn.Module):
    def __init__(self, in_chans: int = 3,
                 embed_dims=(32, 64, 160, 256),
                 depths=(2, 2, 2, 2),
                 reduction: int = 4,
                 ffsa_groups: int = 4,
                 ffca_k: int = 3,
                 mlp_ratio: int = 4,
                 drop: float = 0.0,
                 drop_path: float = 0.0):
        super().__init__()
        assert len(embed_dims) == 4 and len(depths) == 4
        kernels = (7, 3, 3, 3)
        strides = (4, 2, 2, 2)
        paddings = (3, 1, 1, 1)

        in_chs = [in_chans] + list(embed_dims[:-1])
        self.stages = nn.ModuleList([
            EncoderStage(in_chs[i], embed_dims[i], kernels[i], strides[i], paddings[i],
                         depths[i], reduction, ffsa_groups, ffca_k, mlp_ratio, drop,
                         drop_path)
            for i in range(4)
        ])
        self.embed_dims = list(embed_dims)

    def forward(self, x):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats  # [1/4, 1/8, 1/16, 1/32] feature maps
