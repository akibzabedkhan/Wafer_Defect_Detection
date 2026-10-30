"""
LightWMNet: full model.

Two outputs, matching the paper's dual segmentation+classification design
(Section 3, Eq. 13):
  - seg_logits:  (B, num_seg_classes, H/4, W/4) -- pixel-level defect-region
                 mask, supervised with Dice loss (Eq. 14).
  - cls_logits:  (B, num_defect_types) -- multi-label defect-type
                 classification (matches WM38K's 8-bit one-hot `arr_1`
                 labels directly), supervised with the cross-entropy /
                 BCE loss described in Eq. 15.

num_seg_classes defaults to num_defect_types + 1 (background), i.e. one
pixel-mask channel per WM38K label bit plus background. See data/preprocess.py
for how these pseudo-masks are generated, and the README for the
known limitation on mixed-defect samples.
"""
import torch
import torch.nn as nn

from .encoder import HierarchicalAttentionEncoder
from .decoder import MixMLPDecoder


class LightWMNet(nn.Module):
    def __init__(self,
                 in_chans: int = 3,
                 embed_dims=(32, 64, 160, 256),
                 depths=(2, 2, 2, 2),
                 decoder_dim: int = 128,
                 num_defect_types: int = 8,
                 num_seg_classes: int = 9,
                 reduction: int = 4,
                 ffsa_groups: int = 4,
                 ffca_k: int = 3,
                 mlp_ratio: int = 4,
                 drop: float = 0.0,
                 drop_path: float = 0.0,
                 cls_dropout: float = 0.2):
        super().__init__()
        self.encoder = HierarchicalAttentionEncoder(
            in_chans=in_chans, embed_dims=embed_dims, depths=depths,
            reduction=reduction, ffsa_groups=ffsa_groups, ffca_k=ffca_k,
            mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path,
        )
        self.decoder = MixMLPDecoder(
            in_dims=list(embed_dims), embed_dim=decoder_dim,
            num_classes=num_seg_classes, dropout=drop,
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(cls_dropout),
            nn.Linear(decoder_dim, num_defect_types),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        target_size = (h // 4, w // 4)
        feats = self.encoder(x)
        seg_logits, fused = self.decoder(feats, target_size)
        cls_logits = self.cls_head(fused)
        return seg_logits, cls_logits


def build_lightwmnet(cfg) -> LightWMNet:
    """Build a LightWMNet from a simple namespace/dict of hyperparameters."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    return LightWMNet(
        in_chans=get("in_chans", 3),
        embed_dims=tuple(get("embed_dims", (32, 64, 160, 256))),
        depths=tuple(get("depths", (2, 2, 2, 2))),
        decoder_dim=get("decoder_dim", 128),
        num_defect_types=get("num_defect_types", 8),
        num_seg_classes=get("num_seg_classes", 9),
        reduction=get("reduction", 4),
        ffsa_groups=get("ffsa_groups", 4),
        ffca_k=get("ffca_k", 3),
        mlp_ratio=get("mlp_ratio", 4),
        drop=get("drop", 0.0),
        drop_path=get("drop_path", 0.0),
        cls_dropout=get("cls_dropout", 0.2),
    )


if __name__ == "__main__":
    # quick shape sanity check
    m = LightWMNet()
    x = torch.randn(2, 3, 256, 256)
    seg, cls = m(x)
    print("seg_logits:", seg.shape)   # expect (2, 9, 64, 64)
    print("cls_logits:", cls.shape)   # expect (2, 8)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params/1e6:.2f} M")
