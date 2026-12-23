"""SCNet for PyTorch: Sparse Compression Network for Music Source Separation (Tong et al. 2024, arXiv:2401.13276).

From the author's code, https://github.com/starrytong/SCNet, shortened to the released base network and made to read and
give spectrograms. The names of the layers are the author's, as the file of weights asks for them.

MIT License

Copyright (c) 2024 starrytong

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

from math import ceil

import torch
import torch.nn.functional as F
from torch import nn

SOURCES = 4
DIMS = (4, 32, 64, 128)                 # channels after each step of the encoder
SHARES = (0.175, 0.392)                 # of the spectrum in the low and middle bands; the high one has the rest
STRIDES, KERNELS = (1, 4, 16), (3, 4, 16)       # how much each band is compressed
DEPTHS = (3, 2, 1)                      # convolution modules in each band
LAYERS = 6                              # dual-path layers


class Swish(nn.Module):
    def forward(self, x):
        return x * x.sigmoid()


class ConvolutionModule(nn.Module):
    def __init__(self, channels, depth, compress=4, kernel=3):
        super().__init__()
        hidden, pad = channels // compress, kernel // 2
        self.layers = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.Conv1d(channels, hidden * 2, kernel, padding=pad),
            nn.GLU(1),
            nn.Conv1d(hidden, hidden, kernel, padding=pad, groups=hidden),
            nn.GroupNorm(1, hidden),
            Swish(),
            nn.Conv1d(hidden, channels, 1),
        ) for _ in range(depth))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class FusionLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)

    def forward(self, x, skip):
        return F.glu(self.conv((x + skip).repeat(1, 2, 1, 1)), dim=1)


class SDlayer(nn.Module):
    """Down: each band of the spectrum compressed by its own stride."""
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(channels_in, channels_out, (k, 1), (s, 1))
                                   for k, s in zip(KERNELS, STRIDES))

    def forward(self, x):
        rows = x.shape[2]
        cuts = [0, ceil(rows * SHARES[0]), ceil(rows * sum(SHARES)), rows]
        bands, lengths = [], []
        for conv, stride, kernel, a, b in zip(self.convs, STRIDES, KERNELS, cuts, cuts[1:]):
            pad = kernel - stride if stride == 1 else -(b - a) % stride
            bands.append(conv(F.pad(x[:, :, a:b], (0, 0, pad // 2, pad - pad // 2))))
            lengths.append(b - a)
        return bands, lengths


class SUlayer(nn.Module):
    """Up: each band back to the length it had."""
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.convtrs = nn.ModuleList(nn.ConvTranspose2d(channels_in, channels_out, (k, 1), (s, 1))
                                     for k, s in zip(KERNELS, STRIDES))

    def forward(self, x, lengths, original_lengths):
        out = []
        for conv, band, length in zip(self.convtrs, x.split(lengths, dim=2), original_lengths):
            y = conv(band)
            cut = abs(length - y.shape[2]) // 2
            out.append(y[:, :, cut:cut + length])
        return torch.cat(out, dim=2)


class SDblock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.SDlayer = SDlayer(channels_in, channels_out)
        self.conv_modules = nn.ModuleList(ConvolutionModule(channels_out, depth) for depth in DEPTHS)
        self.globalconv = nn.Conv2d(channels_out, channels_out, 3, padding=1)

    def forward(self, x):
        bands, original_lengths = self.SDlayer(x)
        done = []
        for conv, band in zip(self.conv_modules, bands):
            b, c, f, t = band.shape
            y = conv(band.permute(0, 2, 1, 3).reshape(-1, c, t))
            done.append(F.gelu(y.view(b, f, c, t).permute(0, 2, 1, 3)))
        full = torch.cat(done, dim=2)
        return self.globalconv(full), full, [band.shape[2] for band in done], original_lengths


class FeatureConversion(nn.Module):
    """Between the dual-path layers: to the spectrum along time, and back."""
    def __init__(self, inverse):
        super().__init__()
        self.inverse = inverse

    def forward(self, x):
        x = x.float()
        if self.inverse:
            real, imag = x.chunk(2, dim=1)
            return torch.fft.irfft(torch.complex(real, imag), dim=3, norm="ortho")
        x = torch.fft.rfft(x, dim=3, norm="ortho")
        return torch.cat([x.real, x.imag], dim=1)


class DualPathRNN(nn.Module):
    """One recurrent layer along the frequencies, another along time."""
    def __init__(self, channels):
        super().__init__()
        self.lstm_layers = nn.ModuleList(nn.LSTM(channels, channels, bidirectional=True, batch_first=True)
                                         for _ in range(2))
        self.linear_layers = nn.ModuleList(nn.Linear(channels * 2, channels) for _ in range(2))
        self.norm_layers = nn.ModuleList(nn.GroupNorm(1, channels) for _ in range(2))

    def forward(self, x):
        b, c, f, t = x.shape
        y = self.norm_layers[0](x).permute(0, 3, 2, 1).reshape(b * t, f, c)
        y = self.linear_layers[0](self.lstm_layers[0](y)[0])
        x = x + y.view(b, t, f, c).permute(0, 3, 2, 1)
        y = self.norm_layers[1](x).permute(0, 2, 3, 1).reshape(b * f, t, c)
        y = self.linear_layers[1](self.lstm_layers[1](y)[0])
        return x + y.view(b, f, t, c).permute(0, 3, 1, 2)


class SeparationNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dp_modules = nn.ModuleList(DualPathRNN(channels * (1 + i % 2)) for i in range(LAYERS))
        self.feature_conversion = nn.ModuleList(FeatureConversion(inverse=i % 2 == 1) for i in range(LAYERS))

    def forward(self, x):
        for path, convert in zip(self.dp_modules, self.feature_conversion):
            x = convert(path(x))
        return x


class SCNet(nn.Module):
    def __init__(self):
        super().__init__()
        steps = list(zip(DIMS, DIMS[1:]))
        self.encoder = nn.ModuleList(SDblock(a, b) for a, b in steps)
        self.decoder = nn.ModuleList(nn.Sequential(FusionLayer(b), SUlayer(b, a * SOURCES if a == DIMS[0] else a))
                                     for a, b in reversed(steps))
        self.separation_net = SeparationNet(DIMS[-1])

    def forward(self, x):
        """(batch, 4, bins, frames), the real and imaginary parts of two channels, the frames even in number, into
        (batch, sources, 4, bins, frames)."""
        batch, channels, bins, frames = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        kept = []
        for block in self.encoder:
            x, *rest = block(x)
            kept.append(rest)
        x = self.separation_net(x)
        for fusion, up in self.decoder:
            skip, lengths, original_lengths = kept.pop()
            x = up(fusion(x, skip), lengths, original_lengths)
        x = x.reshape(batch, SOURCES, channels, bins, frames)
        return x.float() * std[:, None] + mean[:, None]
