"""
LSTM classification baseline for Table 9.

SCOPING NOTE: the paper lists LSTM as a generic baseline comparison
(Table 9) with no architectural detail -- no input encoding, hidden size,
depth, or pooling strategy is specified. An LSTM is a sequence model and a
wafer map is a 2D image, so *some* choice has to be made about how to turn
one into the other. This implementation makes a standard, defensible
choice, identical in spirit to the GRU baseline for consistency: each row
of the wafer map is treated as one timestep (a length-(channels x width)
vector), fed through a bidirectional LSTM, and the time-averaged hidden
state is passed to a linear classification head.

This is classification-only, matching how the paper actually reports this
baseline (no segmentation numbers given for it in Table 9).
"""
import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(self, in_chans: int = 3, img_size: int = 52,
                 hidden_size: int = 128, num_layers: int = 2, num_classes: int = 8,
                 bidirectional: bool = True, dropout: float = 0.2):
        super().__init__()
        self.img_size = img_size
        input_size = in_chans * img_size  # one row, all channels, flattened

        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim // 2, num_classes),
        )

    def forward(self, x):
        # x: (B, C, H, W) -> sequence of H timesteps, each a (C*W)-dim vector
        b, c, h, w = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b, h, c * w)
        out, _ = self.lstm(seq)         # (B, H, hidden*dirs)
        pooled = out.mean(dim=1)        # average over the sequence (rows)
        return self.head(pooled)


if __name__ == "__main__":
    m = LSTMClassifier(img_size=52)
    x = torch.randn(4, 3, 52, 52)
    y = m(x)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"LSTM: out={y.shape} params={n_params/1e6:.2f}M")
