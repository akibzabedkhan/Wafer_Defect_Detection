"""
WaferSegClassNet (WSCN) -- PyTorch port of the official Keras network
(ckmvigil/WaferSegClassNet, src/models/network.py).

Encoder (224 -> 14):  convBlock(8) -> convBlock(16) -> convBlock(16)
                      -> gapConvBlock(32, avg-pool) -> terminalConvBlock(64)
Decoder (U-Net style, transposed conv + skip concat): 32, 16, 16, 8, then
                      1x1 conv + sigmoid (binary defect mask).
Classifier:           GAP(T1) -> Dense(64, ReLU) -> Dense(38)  [softmax in loss]
Projection head:      GAP(T1) -> Dense(128, ReLU)              [contrastive pretrain]

Keras details kept: Conv -> ReLU -> BN ordering, SeparableConv = depthwise +
pointwise, BN momentum 0.99 / eps 1e-3 (torch momentum 0.01), he_normal for
Conv2D, glorot-uniform elsewhere.

IMPORTANT (matches the original training recipe): after contrastive
pretraining the encoder layers are set trainable=False. In Keras that means
encoder BatchNorm runs in inference mode, but Dropout stays active in
training. `WSCN.train()` reproduces that when `freeze_encoder=True`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bn(c):
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class SepConv(nn.Module):
    """Keras SeparableConv2D(activation='relu', padding='same')."""
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, k, padding=k // 2, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=True)

    def forward(self, x):
        return F.relu(self.pw(self.dw(x)))


class ConvStack(nn.Module):
    """Conv -> ReLU -> BN -> Dropout -> SepConv(ReLU) -> BN.
    Returns (skip, out): skip is the first conv's post-ReLU output (layer_1)."""
    def __init__(self, cin, cout, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.bn1 = _bn(cout)
        self.drop = nn.Dropout(dropout)
        self.sep = SepConv(cout, cout)
        self.bn2 = _bn(cout)

    def forward(self, x):
        s = F.relu(self.conv(x))
        y = self.drop(self.bn1(s))
        y = self.bn2(self.sep(y))
        return s, y


class Encoder(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        self.b1 = ConvStack(in_ch, 8)
        self.b2 = ConvStack(8, 16)
        self.b3 = ConvStack(16, 16)
        self.b4 = ConvStack(16, 32)
        self.term = ConvStack(32, 64)

    def forward(self, x):
        s1, y = self.b1(x); d1 = F.max_pool2d(y, 2)
        s2, y = self.b2(d1); d2 = F.max_pool2d(y, 2)
        s3, y = self.b3(d2); d3 = F.max_pool2d(y, 2)
        s4, y = self.b4(d3); d4 = F.avg_pool2d(y, 2)      # gapConvBlock
        _, t1 = self.term(d4)                              # terminalConvBlock
        return (s1, s2, s3, s4), t1


class UpBlock(nn.Module):
    def __init__(self, cin, skip_ch, cout, dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.stack = ConvStack(cout + skip_ch, cout, dropout)

    def forward(self, x, skip):
        x = torch.cat([self.up(x), skip], dim=1)
        return self.stack(x)[1]


class Decoder(nn.Module):
    def __init__(self, seg_classes=1):
        super().__init__()
        self.u1 = UpBlock(64, 32, 32)
        self.u2 = UpBlock(32, 16, 16)
        self.u3 = UpBlock(16, 16, 16)
        self.u4 = UpBlock(16, 8, 8)
        self.out = nn.Conv2d(8, seg_classes, 1)

    def forward(self, t1, skips):
        s1, s2, s3, s4 = skips
        x = self.u1(t1, s4)
        x = self.u2(x, s3)
        x = self.u3(x, s2)
        x = self.u4(x, s1)
        return self.out(x)                                  # logits (sigmoid in loss)


def _init_keras_style(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.groups == 1 and m.kernel_size == (3, 3):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # he_normal
            nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)                        # glorot_uniform
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ContrastiveModel(nn.Module):
    """Encoder + GAP + Dense(128, ReLU) for N-pair contrastive pretraining."""
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.proj = nn.Linear(64, 128)
        _init_keras_style(self)

    def forward(self, x):
        _, t1 = self.encoder(x)
        return F.relu(self.proj(t1.mean(dim=(2, 3))))


class WSCN(nn.Module):
    def __init__(self, num_classes=38, seg_classes=1, freeze_encoder=True):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(seg_classes)
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.freeze_encoder = freeze_encoder
        _init_keras_style(self)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def load_encoder(self, contrastive_state_dict):
        enc = {k[len("encoder."):]: v for k, v in contrastive_state_dict.items()
               if k.startswith("encoder.")}
        self.encoder.load_state_dict(enc)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_encoder:
            # Keras trainable=False: BN uses moving stats, Dropout still active.
            for m in self.encoder.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        skips, t1 = self.encoder(x)
        seg_logits = self.decoder(t1, skips)
        h = F.relu(self.fc1(t1.mean(dim=(2, 3))))
        cls_logits = self.fc2(h)
        return seg_logits, cls_logits
