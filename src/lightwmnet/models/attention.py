"""
Attention modules for LightWMNet, reproducing Section 3.2.1 / 3.3 of:

  Hu & Wu, "Lightweight Hybrid Wafer Defect Pattern Network Based on
  Feedforward Efficient Attention", CAAI Trans. Intelligence Technology, 2026.

Three pieces are implemented here:

  1. ChannelRecalibration - the "basic skeleton" of each AttentionBlock
     (Eqs 1-3): a squeeze-excite style channel gate.
  2. FFCa - feedforward channel attention (Fig 3a, Eqs 5-6). Unambiguous,
     implemented faithfully.
  3. FFSa - feedforward spatial attention (Fig 3b, Eqs 7-12). The paper's
     equations 7-11 have inconsistent/likely-mistyped indices (e.g. the
     relationship between G_i, N_i, A_i, B_i doesn't fully resolve to a
     single computation graph). This is a best-faith reconstruction that
     preserves the *described* ingredients (grouped features, dual
     H/W pooling + conv1d + sigmoid, a softmax branch and a plain-conv
     branch that are summed and used to gate G_i, followed by a
     feedforward conv block with residual) and produces valid,
     trainable tensor shapes. Treat this module as an approximation and
     revisit if you need exact fidelity to the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth, per-sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class ChannelRecalibration(nn.Module):
    """Basic skeleton of the AttentionBlock (Eqs 1-3).

    Global-average-pools the feature map, learns a channel gate through
    two linear layers (ReLU then Sigmoid), and rescales the input.
    """

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.l1 = nn.Linear(dim, hidden)
        self.relu = nn.ReLU(inplace=True)
        self.l2 = nn.Linear(hidden, dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.avgpool(x).view(b, c)          # Z in R^{Ci}
        y1 = self.relu(self.l1(z))               # Eq 1
        y2 = self.sigmoid(self.l2(y1))           # Eq 2
        y2 = y2.view(b, c, 1, 1)
        return x * y2                            # Eq 3


def _mix_ffn(dim: int, mlp_ratio: int, drop: float):
    """Shared feedforward block used inside FFCa / FFSa (Fig 3, right column):
    1x1 conv -> depthwise 3x3 conv (acts as implicit position encoding,
    per the text) -> GELU -> 1x1 conv -> dropout.
    """
    hidden = dim * mlp_ratio
    return nn.Sequential(
        nn.Conv2d(dim, hidden, kernel_size=1),
        nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
        nn.GELU(),
        nn.Conv2d(hidden, dim, kernel_size=1),
        nn.Dropout(drop),
    )


class FFCa(nn.Module):
    """Feedforward Channel Attention (Fig 3a, Eqs 5-6)."""

    def __init__(self, dim: int, k: int = 3, mlp_ratio: int = 4,
                 drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.ffn = _mix_ffn(dim, mlp_ratio, drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.avgpool(x).view(b, 1, c)              # squeeze -> (B,1,C)
        s = self.sigmoid(self.conv1d(z)).view(b, c, 1, 1)
        y = x * s                                       # Eq 5
        y_ffn = self.ffn(y)
        return y + self.drop_path(y_ffn)                # Eq 6 (residual)


class FFSa(nn.Module):
    """Feedforward Spatial Attention (Fig 3b, Eqs 7-12).

    See module docstring: this is a best-faith reconstruction of an
    under-specified module.
    """

    def __init__(self, dim: int, groups: int = 4, mlp_ratio: int = 4,
                 drop: float = 0.0, drop_path: float = 0.0, eps: float = 1e-5):
        super().__init__()
        assert dim % groups == 0, "dim must be divisible by groups for FFSa"
        self.groups = groups
        self.gc = dim // groups
        self.eps = eps

        self.conv1d = nn.Conv1d(self.gc, self.gc, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

        self.conv3x3_a = nn.Conv2d(self.gc, self.gc, kernel_size=3, padding=1, groups=self.gc)
        self.conv3x3_b = nn.Conv2d(self.gc, self.gc, kernel_size=3, padding=1, groups=self.gc)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.ffn = _mix_ffn(dim, mlp_ratio, drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        b, c, h, w = x.shape
        g, gc = self.groups, self.gc
        xg = x.view(b * g, gc, h, w)

        # Two 1D directional pools (Eq 7)
        zh = F.adaptive_avg_pool2d(xg, (h, 1)).squeeze(-1)   # (B*G, gc, H)
        zw = F.adaptive_avg_pool2d(xg, (1, w)).squeeze(-2)   # (B*G, gc, W)
        z = torch.cat([zh, zw], dim=2)                       # (B*G, gc, H+W)
        z = self.sigmoid(self.conv1d(z))
        zh2, zw2 = z.split([h, w], dim=2)

        # Combine directional descriptors into a 2D spatial map, then
        # standardise (Eq 8: (Z - mean) / sqrt(var + eps) * Ci/G + Ci/G)
        n = zh2.unsqueeze(-1) + zw2.unsqueeze(-2)             # (B*G, gc, H, W)
        mean = n.mean(dim=(2, 3), keepdim=True)
        var = n.var(dim=(2, 3), keepdim=True, unbiased=False)
        n = (n - mean) / torch.sqrt(var + self.eps)
        n = n * gc + gc

        # Two branches (Eqs 9-10): a softmax-gated branch and a plain-conv
        # branch, both derived from the grouped feature map.
        a = self.softmax(self.pool(self.conv3x3_a(xg)).flatten(1)).view(b * g, gc, 1, 1) * n
        bb = self.conv3x3_b(xg) * self.pool(n)

        y = xg * self.sigmoid(a + bb)                         # Eq 11
        y = y.view(b, c, h, w)

        y_ffn = self.ffn(y)
        return y + self.drop_path(y_ffn)                      # Eq 12 (residual)


class AttentionBlock(nn.Module):
    """One block of the hierarchical encoder: skeleton -> FFSa -> FFCa,
    matching the small diagram in Figure 2.
    """

    def __init__(self, dim: int, reduction: int = 4, ffsa_groups: int = 4,
                 ffca_k: int = 3, mlp_ratio: int = 4, drop: float = 0.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.skeleton = ChannelRecalibration(dim, reduction)
        self.ffsa = FFSa(dim, groups=ffsa_groups, mlp_ratio=mlp_ratio,
                          drop=drop, drop_path=drop_path)
        self.ffca = FFCa(dim, k=ffca_k, mlp_ratio=mlp_ratio,
                          drop=drop, drop_path=drop_path)

    def forward(self, x):
        x = self.skeleton(x)
        x = self.ffsa(x)
        x = self.ffca(x)
        return x
