"""BS-RoFormer for PyTorch: Band-Split RoPE Transformer (Lu et al. 2023, arXiv:2309.02612), as MVSep Mega 53 has it.

After the code of https://github.com/ZFTurbo/Music-Source-Separation-Training, itself from Phil Wang's
https://github.com/lucidrains/BS-RoFormer, shortened to the released network and to its use, without the libraries they ask
for. The names of the trunk's layers are the authors', as the file of weights asks for them.

Two things are done otherwise than there. Moments are numbered in full precision: in half, as there, whole numbers above 2048
are rounded, which spoils pieces longer than 24 s. And the heads, one for each instrument, keep the bands of one width
together, to be computed at once, and take turns, so that the card need not hold 53 answers.

MIT License

Copyright (c) 2023 Phil Wang
Copyright (c) 2024 Roman Solovyev (ZFTurbo)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby

import torch
import torch.nn.functional as F
from torch import nn

N_FFT, HOP = 2048, 512
WIDTH, DEPTH, HEADS, HEAD_WIDTH = 256, 12, 8, 64        # of the trunk: 12 times along time, then along the bands
SPEEDS = tuple(10000 ** (-k / HEAD_WIDTH) for k in range(0, HEAD_WIDTH, 2))     # radians a place, of each pair of numbers
BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)      # rows of the spectrum in each
NUMBERS = tuple(4 * rows for rows in BANDS)             # of each band at a moment: two channels, real and imaginary


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.scale = width ** 0.5
        self.gamma = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


def turns(places: int, device, dtype):
    """Rotary position embedding: the cosines and sines, (places, `HEAD_WIDTH`), of angles that grow with the place. The angles
    in full precision, whatever the `dtype` of what they turn."""
    angles = torch.outer(torch.arange(places, device=device, dtype=torch.float32), torch.tensor(SPEEDS, device=device))
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((cos, cos), dim=-1).flatten(1).type(dtype), torch.stack((-sin, sin), dim=-1).flatten(1).type(dtype)


def turned(x, cos, sin):
    """Each pair of numbers of x (…, places, `HEAD_WIDTH`) turned: (a, b) into (a cos - b sin, b cos + a sin). Written so as to
    touch the memory little: done pair by pair, in full precision, it took half the time of the network."""
    return torch.addcmul(x * cos, x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2), sin)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        inner = HEADS * HEAD_WIDTH
        self.norm = RMSNorm(WIDTH)
        self.to_qkv = nn.Linear(WIDTH, 3 * inner, bias=False)
        self.to_gates = nn.Linear(WIDTH, HEADS)
        self.to_out = nn.Sequential(nn.Linear(inner, WIDTH, bias=False))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = self.to_qkv(x).unflatten(-1, (3, HEADS, HEAD_WIDTH)).permute(2, 0, 3, 1, 4)
        cos, sin = turns(x.shape[1], x.device, q.dtype)
        y = F.scaled_dot_product_attention(turned(q, cos, sin), turned(k, cos, sin), v)
        y = y * self.to_gates(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return self.to_out(y.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.ModuleDict({"0": RMSNorm(WIDTH), "1": nn.Linear(WIDTH, 4 * WIDTH), "4": nn.Linear(4 * WIDTH, WIDTH)})

    def forward(self, x):
        return self.net["4"](F.gelu(self.net["1"](self.net["0"](x))))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(), FeedForward()])])

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = attention(x) + x
            x = feed_forward(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_features = nn.ModuleList(nn.Sequential(RMSNorm(n), nn.Linear(n, WIDTH)) for n in NUMBERS)

    def forward(self, x):
        return torch.stack([net(band) for net, band in zip(self.to_features, x.split(NUMBERS, dim=-1))], dim=-2)


class Trunk(nn.Module):
    """What the network hears, before any instrument is asked for."""
    def __init__(self):
        super().__init__()
        self.band_split = BandSplit()
        self.layers = nn.ModuleList(nn.ModuleList([Transformer(), Transformer()]) for _ in range(DEPTH))
        self.final_norm = RMSNorm(WIDTH)

    def forward(self, x):
        """(moments, numbers of the spectrum) into (bands, moments, `WIDTH`)."""
        x = self.band_split(x).transpose(0, 1)
        for along_time, along_bands in self.layers:
            x = along_time(x)
            x = along_bands(x.transpose(0, 1)).transpose(0, 1)
        return self.final_norm(x)


class Head(nn.Module):
    """From what the network hears to the mask of one instrument: a small network for each band."""
    def __init__(self, weights: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        def stacked(name: str, bands: Sequence[int]):
            return nn.Parameter(torch.stack([weights[f"{prefix}.to_freqs.{b}.0.{name}"] for b in bands]), requires_grad=False)

        bands = range(len(BANDS))
        self.matrix, self.offset = stacked("0.weight", bands), stacked("0.bias", bands)
        alike = [list(group) for _, group in groupby(bands, key=BANDS.__getitem__)]
        self.matrices = nn.ParameterList(stacked("2.weight", group) for group in alike)
        self.offsets = nn.ParameterList(stacked("2.bias", group) for group in alike)

    def forward(self, x):
        """(bands, moments, `WIDTH`) into (moments, numbers of the spectrum)."""
        x = torch.tanh(torch.baddbmm(self.offset[:, None], x, self.matrix.mT))
        out = []
        for part, matrix, offset in zip(x.split([len(m) for m in self.matrices]), self.matrices, self.offsets):
            out.append(F.glu(torch.baddbmm(offset[:, None], part, matrix.mT), dim=-1).transpose(0, 1).flatten(1))
        return torch.cat(out, dim=-1)


class BSRoformer(nn.Module):
    """The trunk and a head for each instrument, with the file's own numbers (in half precision, as it has them)."""
    def __init__(self, weights: dict[str, torch.Tensor]):
        super().__init__()
        with torch.device("meta"):
            self.trunk = Trunk()
        self.trunk.load_state_dict({name: w for name, w in weights.items()
                                    if not name.startswith("mask_estimators.") and "rotary_embed" not in name}, assign=True)
        count = 1 + max(int(name.split(".")[1]) for name in weights if name.startswith("mask_estimators."))
        self.heads = nn.ModuleList(Head(weights, f"mask_estimators.{k}") for k in range(count))

    def hear(self, sound):
        """A stereo piece (2, samples): its spectrum, and what the trunk makes of it."""
        window = torch.hann_window(N_FFT, device=sound.device)
        spectrum = torch.stft(sound, N_FFT, HOP, window=window, return_complex=True).permute(2, 1, 0)
        return spectrum, self.trunk(torch.view_as_real(spectrum).flatten(1))

    def sound(self, heard, output: int, samples: int):
        """One instrument (2, samples) of the piece `heard`."""
        spectrum, features = heard
        mask = torch.view_as_complex(self.heads[output](features).float().reshape(*spectrum.shape, 2).contiguous())
        spectrum = (spectrum * mask).permute(2, 1, 0).contiguous()
        spectrum[:, 0] = 0          # no constant level
        return torch.istft(spectrum, N_FFT, HOP, window=torch.hann_window(N_FFT, device=mask.device), length=samples)
