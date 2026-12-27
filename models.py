"""HyWind-Net and its controlled variants. Input: (batch, T, L, F)."""
import math, torch, torch.nn as nn
import config as C

class SpatialCNN(nn.Module):
    """Conv2D applied to the L x F slice of every hour; kernel L x 2, no padding, no pooling."""
    def __init__(s, L, F):
        super().__init__()
        s.conv = nn.Conv2d(1, C.FILTERS, (L, C.KERNEL_F)); s.dim = C.FILTERS * (F - C.KERNEL_F + 1)
    def forward(s, x):
        B, T, L, F = x.shape
        return torch.relu(s.conv(x.reshape(B * T, 1, L, F))).reshape(B, T, s.dim)

class SelfAttention(nn.Module):
    def __init__(s, d):
        super().__init__(); s.q, s.k, s.v = (nn.Linear(d, C.D_K, bias=False) for _ in range(3))
    def forward(s, h):
        w = torch.softmax(s.q(h) @ s.k(h).transpose(1, 2) / math.sqrt(C.D_K), -1)
        return w @ s.v(h), w

class Net(nn.Module):
    def __init__(s, L, F=4, cnn=True, rnn="bi", attn=True):
        super().__init__()
        s.cnn = SpatialCNN(L, F) if cnn else None
        d = s.cnn.dim if cnn else L * F
        s.rnn = nn.LSTM(d, C.HIDDEN, batch_first=True, bidirectional=rnn == "bi") if rnn else None
        if rnn: d = C.HIDDEN * (2 if rnn == "bi" else 1)
        s.att = SelfAttention(d) if attn else None
        if attn: d = C.D_K
        s.last = rnn is not None and not attn            # recurrent variants use the final state
        s.bi = rnn == "bi"
        s.head = nn.Sequential(nn.Linear(d if s.last else d * C.WINDOW, C.DENSE), nn.ReLU(), nn.Linear(C.DENSE, L))
    def forward(s, x, return_attention=False):
        h = s.cnn(x) if s.cnn else x.flatten(2); w = None
        if s.rnn:
            h, (hn, _) = s.rnn(h)
            if s.last: h = torch.cat([hn[0], hn[1]], 1) if s.bi else hn[0]
        if s.att: h, w = s.att(h)
        y = s.head(h.flatten(1))
        return (y, w) if return_attention else y

VARIANTS = {
    "CNN": dict(cnn=True, rnn=None, attn=False),
    "LSTM": dict(cnn=False, rnn="uni", attn=False),
    "BiLSTM": dict(cnn=False, rnn="bi", attn=False),
    "CNN-LSTM": dict(cnn=True, rnn="uni", attn=False),
    "CNN-BiLSTM": dict(cnn=True, rnn="bi", attn=False),
    "BiLSTM-Attention": dict(cnn=False, rnn="bi", attn=True),
    "HyWind-Net": dict(cnn=True, rnn="bi", attn=True),
}
