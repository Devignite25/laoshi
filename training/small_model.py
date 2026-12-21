"""A small Conformer-CTC tone model (~9M parameters), built to run on phones.

Raw 16 kHz audio in, token logits out: the log-mel front end is inside the model (a fixed DFT done as a 1-D
convolution, so it exports to ONNX), so an app only has to hand it samples. Same tokens as the big model
(initial + final-with-tone), so score.py / compare.py read its output unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 80


def mel_matrix(n_bins: int, n_mels: int, sr: int = SR, fmin: float = 20.0, fmax: float = 7600.0) -> torch.Tensor:
    """Triangular HTK-style mel filters, shape (n_mels, n_bins)."""
    def hz2mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)

    mels = torch.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    bins = torch.linspace(0, sr / 2, n_bins)
    fb = torch.zeros(n_mels, n_bins)
    for m in range(n_mels):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class Frontend(nn.Module):
    """waveform (B, T) -> log-mel (B, n_mels, frames), normalised per utterance over its real frames."""

    def __init__(self):
        super().__init__()
        n_bins = N_FFT // 2 + 1
        k = torch.arange(N_FFT, dtype=torch.float32)
        f = torch.arange(n_bins, dtype=torch.float32)
        ang = 2 * math.pi * f[:, None] * k[None, :] / N_FFT
        win = torch.hann_window(N_FFT, periodic=True)
        self.register_buffer("cos", (torch.cos(ang) * win)[:, None, :], persistent=False)
        self.register_buffer("sin", (-torch.sin(ang) * win)[:, None, :], persistent=False)
        self.register_buffer("mel", mel_matrix(n_bins, N_MELS), persistent=False)

    def forward(self, x: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
        x = x[:, None, :]
        re = F.conv1d(x, self.cos, stride=HOP)
        im = F.conv1d(x, self.sin, stride=HOP)
        m = torch.log(torch.matmul(self.mel, re * re + im * im) + 1e-6)  # (B, n_mels, T)
        if frames is None:
            mu = m.mean(-1, keepdim=True)
            sd = m.std(-1, keepdim=True)
        else:
            mask = (torch.arange(m.shape[-1], device=m.device)[None, :] < frames[:, None]).to(m.dtype)[:, None, :]
            n = mask.sum(-1, keepdim=True).clamp(min=1)
            mu = (m * mask).sum(-1, keepdim=True) / n
            sd = (((m - mu) ** 2 * mask).sum(-1, keepdim=True) / n).sqrt()
        return (m - mu) / (sd + 1e-5)


class FeedForward(nn.Module):
    def __init__(self, d, ff, p):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(p), nn.Linear(ff, d), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d, k, p):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ln2 = nn.LayerNorm(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad_mask):
        y = self.ln(x)
        if pad_mask is not None:
            y = y.masked_fill(pad_mask[..., None], 0.0)
        y = F.glu(self.pw1(y.transpose(1, 2)), dim=1)
        y = self.dw(y).transpose(1, 2)
        y = self.pw2(F.silu(self.ln2(y)).transpose(1, 2)).transpose(1, 2)
        return self.drop(y)


class Block(nn.Module):
    def __init__(self, d, heads, ff, k, p):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(d, ff, p), FeedForward(d, ff, p)
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.drop = nn.Dropout(p)
        self.conv = ConvModule(d, k, p)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x, pad_mask):
        x = x + 0.5 * self.ff1(x)
        y = self.ln_att(x)
        y, _ = self.att(y, y, y, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(y)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.ln_out(x)


class SmallTone(nn.Module):
    def __init__(self, vocab: int, d: int = 192, layers: int = 10, heads: int = 4, ff: int = 768, k: int = 15,
                 p: float = 0.1):
        super().__init__()
        self.front = Frontend()
        c = d
        self.sub = nn.Sequential(nn.Conv2d(1, c, 3, 2), nn.SiLU(), nn.Conv2d(c, c, 3, 2), nn.SiLU())
        f = ((N_MELS - 3) // 2 + 1 - 3) // 2 + 1
        self.proj = nn.Linear(c * f, d)
        self.drop = nn.Dropout(p)
        self.blocks = nn.ModuleList(Block(d, heads, ff, k, p) for _ in range(layers))
        self.head = nn.Linear(d, vocab)
        self.d = d

    @staticmethod
    def out_frames(samples: torch.Tensor) -> torch.Tensor:
        t = (samples - N_FFT) // HOP + 1
        t = (t - 3) // 2 + 1
        return (t - 3) // 2 + 1

    def pos(self, n: int, device) -> torch.Tensor:
        p = torch.arange(n, device=device, dtype=torch.float32)[:, None]
        i = torch.arange(0, self.d, 2, device=device, dtype=torch.float32)[None, :]
        ang = p / torch.pow(10000.0, i / self.d)
        return torch.stack([torch.sin(ang), torch.cos(ang)], -1).flatten(1)

    def forward(self, x: torch.Tensor, samples: torch.Tensor | None = None, specaug=None):
        frames = None if samples is None else (samples - N_FFT) // HOP + 1
        m = self.front(x, frames)  # (B, mels, T)
        if specaug is not None:
            m = specaug(m)
        y = self.sub(m.transpose(1, 2)[:, None])  # (B, c, T', F')
        b, c, t, f = y.shape
        y = self.proj(y.permute(0, 2, 1, 3).reshape(b, t, c * f))
        y = self.drop(y * math.sqrt(self.d) + self.pos(t, y.device))
        pad = None
        if samples is not None:
            n_out = self.out_frames(samples)
            pad = torch.arange(t, device=y.device)[None, :] >= n_out[:, None]
        for blk in self.blocks:
            y = blk(y, pad)
        return self.head(y)


def spec_augment(m: torch.Tensor, F_: int = 15, nF: int = 2, T_: int = 40, nT: int = 4) -> torch.Tensor:
    """Mask random mel bands and time spans (in place on a copy)."""
    m = m.clone()
    b, f, t = m.shape
    for i in range(b):
        for _ in range(nF):
            w = int(torch.randint(0, F_ + 1, ()))
            s = int(torch.randint(0, max(1, f - w), ()))
            m[i, s:s + w, :] = 0
        for _ in range(nT):
            w = int(torch.randint(0, min(T_, max(1, t // 5)) + 1, ()))
            s = int(torch.randint(0, max(1, t - w), ()))
            m[i, :, s:s + w] = 0
    return m


if __name__ == "__main__":
    net = SmallTone(250)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    x = torch.randn(2, 16000 * 3)
    print(net(x, torch.tensor([48000, 30000])).shape, SmallTone.out_frames(torch.tensor([48000, 30000])))
