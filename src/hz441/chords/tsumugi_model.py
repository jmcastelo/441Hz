"""Tsumugi-Chords for PyTorch: a network that hears notes, and reads chords off them (anime-song 2026).

From the author's code, https://github.com/anime-song/Tsumugi-Chords, shortened to the released network and to its chords.
The names of the layers are the author's, as the file of weights asks for them.

MIT License

Copyright (c) 2026 anime-song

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

from math import ceil, log2, pi

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE, HOP = 25600, 512           # 50 columns of the spectrum a second
RATE = 25                               # answers a second
LOWEST, BINS, BINS_PER_OCTAVE = 27.5, 312, 36   # the spectrum: from the piano's lowest note, three bins to a semitone
FILTERS = 0.475                         # the length of its filters, against the longest that keep the bins apart
HARMONICS = (1, 2, 3, 4, 5)
HALVING = 64                            # taps of the filter before the sample rate is halved, less one
STEM, WIDTH, LAYERS, HEADS = 64, 256, 6, 8
KEYS, BANDS, QUERIES = 88, BINS // 4, 4         # tokens of each step in time: the piano's keys, the bands, the chord
KEY_FEATURES, BEAT_FEATURES = 25, 11    # what it may be told about the song's keys and beats
QUALITIES, NOTES = 62, 13               # NOTES: the twelve pitch classes from C on, and none
DETAIL = 12 * QUALITIES + 1             # its chords: 12 * quality + root, then none
OUTPUTS = (("root", NOTES), ("bass", NOTES), ("tones", 12), ("detail", DETAIL), ("boundary", 1))


class ConstantQ(nn.Module):
    """A constant-Q spectrum, an octave at a time from the highest down, the sample rate halved between octaves."""

    def __init__(self, bins: int):
        super().__init__()
        self.octaves = ceil(bins / BINS_PER_OCTAVE)
        q = FILTERS / (2 ** (1 / BINS_PER_OCTAVE) - 1)
        freqs = LOWEST * 2.0 ** (np.arange(bins) / BINS_PER_OCTAVE)
        rate = float(SAMPLE_RATE)
        self.sizes = []
        for k in range(self.octaves):
            octave = freqs[max(0, bins - (k + 1) * BINS_PER_OCTAVE):bins - k * BINS_PER_OCTAVE]
            size = 2 ** ceil(log2(q * rate / octave[0]))
            filters = np.stack([_filter(f, rate, min(q * rate / f, size), size) for f in octave])
            self.sizes.append(size)
            self.register_buffer(f"filters_{k}", torch.from_numpy(filters), persistent=False)
            self.register_buffer(f"window_{k}", torch.from_numpy(_hann(size)), persistent=False)
            rate /= 2
        self.register_buffer("halve", torch.from_numpy(_low_pass())[None, None], persistent=False)

    def forward(self, x):
        """(n, samples) to complex (n, bins, frames), the lowest bin first."""
        frames = ceil(x.shape[-1] / HOP)
        out = []
        for k, size in enumerate(self.sizes):
            spec = torch.stft(x, size, HOP >> k, window=getattr(self, f"window_{k}"), center=True, pad_mode="reflect",
                              return_complex=True)
            octave = (spec.transpose(1, 2) @ getattr(self, f"filters_{k}").T).transpose(1, 2)[..., :frames]
            if octave.shape[-1] < frames:
                octave = torch.cat((octave, octave.new_zeros(*octave.shape[:2], frames - octave.shape[-1])), 2)
            out.append(octave)
            if k < self.octaves - 1:
                x = F.conv1d(x[:, None], self.halve, stride=2, padding=HALVING // 2)[:, 0]
        return torch.cat(out[::-1], 1)


def _hann(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * pi * np.arange(n) / n)).astype(np.float32)


def _filter(freq: float, rate: float, length: float, size: int) -> np.ndarray:
    n = ceil(length)
    wave = _hann(n) * np.exp(2j * pi * freq * np.arange(n) / rate)
    padded = np.zeros(size, np.complex128)
    start = (size - n) // 2
    padded[start:start + n] = wave / np.abs(wave).sum()
    return np.fft.fft(padded)[:size // 2 + 1].astype(np.complex64)


def _low_pass() -> np.ndarray:
    """A windowed sinc that lets half of the frequencies through."""
    t = np.arange(HALVING + 1) - HALVING / 2
    taps = 0.5 * np.sinc(0.5 * t) * np.kaiser(HALVING + 1, 5.0)
    return (taps / taps.sum()).astype(np.float32)


class Frontend(nn.Module):
    """Stereo sound to 15 pictures of its spectrum: five harmonics and the onsets for each channel, and three of where in the
    stereo image each bin lies."""

    def __init__(self):
        super().__init__()
        shifts = [BINS_PER_OCTAVE * log2(h) for h in HARMONICS]
        self.large = ceil(BINS + max(shifts))
        self.actual = min(self.large, int(BINS_PER_OCTAVE * log2(SAMPLE_RATE / 2 / LOWEST) + 1))    # below Nyquist
        self.cqt = ConstantQ(self.actual)
        at = torch.arange(BINS, dtype=torch.float32)[None] + torch.tensor(shifts)[:, None]
        lower = at.floor().long()
        self.register_buffer("lower", lower, persistent=False)
        self.register_buffer("upper", (lower + 1).clamp(max=self.large - 1), persistent=False)
        self.register_buffer("alpha", (at - lower)[..., None], persistent=False)

    def forward(self, x):
        """(n, 2, samples) to (n, 15, frames, bins)."""
        n = len(x)
        z = self.cqt(x.flatten(0, 1))
        size = F.pad(z.abs(), (0, 0, 0, self.large - self.actual))
        size = size[:, self.lower] + self.alpha * (size[:, self.upper] - size[:, self.lower])
        parts = [_normalised(size.unflatten(0, (n, 2)).flatten(1, 2))]
        z = z[:, :BINS]
        turn = torch.angle(z[..., 1:] * z[..., :-1].conj()).abs()
        parts.append(_normalised(F.pad(turn * z[..., 1:].abs(), (1, 0)).unflatten(0, (n, 2))))
        z = z.unflatten(0, (n, 2))
        left, right = z[:, 0], z[:, 1]
        cross = left * right.conj()
        energy = cross.abs()
        weight = torch.log1p(energy / energy.mean((1, 2), keepdim=True).clamp_min(1e-12)).clamp(max=4) / 4
        unit = cross / energy.clamp_min(1e-12)
        left, right = left.abs(), right.abs()
        floor = 1e-2 * (left + right).mean((1, 2), keepdim=True).clamp_min(1e-12)
        side = (torch.log((left + floor) / (right + floor)).clamp(-3, 3) / 3) * (weight > 0)
        parts.append(torch.stack((unit.imag * weight, unit.real * weight, side), 1).transpose(2, 3))
        return torch.cat(parts, 1)


def _normalised(x):
    mean, std = x.mean((1, 2, 3), keepdim=True), x.std((1, 2, 3), keepdim=True).clamp_min(1e-8)
    return ((x - mean) / std).transpose(2, 3)


class Stem(nn.Module):
    """Convolutions down to an eighth of the time and a quarter of the bins."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, STEM, 7, padding=3)
        self.conv2 = nn.Conv2d(STEM, STEM, 5, padding=2)
        self.freq_embed = nn.Parameter(torch.zeros(1, STEM, 1, BINS))
        self.block1 = self._block(STEM, 2 * STEM, (2, 1))
        self.block2 = self._block(2 * STEM, 4 * STEM, (2, 2))
        self.block3 = self._block(4 * STEM, 4 * STEM, (2, 2))
        self.block4 = nn.Sequential(nn.Conv2d(4 * STEM, 4 * STEM, 3, padding=1), nn.GroupNorm(4, 4 * STEM))

    @staticmethod
    def _block(into: int, out: int, stride: tuple[int, int]) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(into, out, 3, stride=stride, padding=1), nn.GroupNorm(4, out), nn.GELU())

    def forward(self, x):
        x = F.gelu(self.conv2(F.gelu(self.conv1(x) + self.freq_embed)))
        return self.block4(self.block3(self.block2(self.block1(x))))


class Residual(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, channels), nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1),
                                 nn.GroupNorm(8, channels), nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * self.gamma).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RMSNorm()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.gates = nn.Linear(WIDTH, HEADS)
        self.out = nn.Linear(WIDTH, WIDTH)
        each = WIDTH // HEADS
        self.register_buffer("turns", 1e4 ** (-torch.arange(0, each, 2, dtype=torch.float32) / each), persistent=False)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = self.qkv(h).unflatten(-1, (3, HEADS, WIDTH // HEADS)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(self._rotated(q), self._rotated(k), v)
        y = y * torch.sigmoid(self.gates(h)).transpose(1, 2)[..., None].to(y.dtype)
        return x + self.out(y.transpose(1, 2).flatten(2))

    def _rotated(self, x):
        """Each pair of numbers turned by an angle that grows with the place: in full precision, as half would round it."""
        with torch.autocast(x.device.type, enabled=False):
            angles = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * self.turns
            cos, sin = angles.cos(), angles.sin()
            a, b = x.float()[..., 0::2], x.float()[..., 1::2]
            return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        # (Two places are the author's dropouts, which only training uses: they keep the names of the layers.)
        self.ffn = nn.Sequential(RMSNorm(), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Identity(),
                                 nn.Linear(4 * WIDTH, WIDTH), nn.Identity())

    def forward(self, x):
        x = self.attention(x)
        return x + self.ffn(x)


class PitchQuery(nn.Module):
    """A token for each key of the piano, out of its pitch and its place in the octave."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        pitch = torch.arange(21, 21 + KEYS, dtype=torch.float32)
        angle = 2 * pi * pitch / 12
        self.register_buffer("features", torch.stack((pitch / 128, angle.sin(), angle.cos(), torch.ones(KEYS)), 1),
                             persistent=False)

    def forward(self):
        return self.mlp(self.features)


class Notes(nn.Module):
    """The part that was first trained to hear notes."""

    def __init__(self):
        super().__init__()
        self.frontend = Frontend()
        self.stem = Stem(2 * (len(HARMONICS) + 1) + 3)
        self.stem_extra = nn.Sequential(*(Residual(4 * STEM) for _ in range(4)))
        self.pitch_query = PitchQuery()
        self.types = nn.Parameter(torch.zeros(2, WIDTH))
        self.row_layers = nn.ModuleList(Block() for _ in range(LAYERS))
        self.time_layers = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = RMSNorm()


class TsumugiChords(nn.Module):
    def __init__(self):
        super().__init__()
        self.notes = Notes()
        self.key_in = nn.Conv1d(KEY_FEATURES, WIDTH, 4, stride=4)
        self.beat_in = nn.Conv1d(BEAT_FEATURES, WIDTH, 4, stride=4)
        self.chord_token = nn.Parameter(torch.zeros(QUERIES, WIDTH))
        self.types = nn.Parameter(torch.zeros(3, WIDTH))
        self.merge = nn.Linear(QUERIES * WIDTH, WIDTH)
        self.up = nn.ConvTranspose1d(WIDTH, WIDTH, 4, stride=4)
        self.adapter = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Identity(),
                                     nn.Linear(WIDTH, WIDTH))
        self.out = nn.Linear(WIDTH, sum(n for _, n in OUTPUTS))

    def forward(self, x):
        """Sound (n, 2, samples) at `SAMPLE_RATE` to scores (n, answers, `DETAIL` + `NOTES`), `RATE` a second: of each chord,
        and of each note as the lowest. It is told nothing about keys and beats: the author's features for that are all zeros,
        which leaves the biases."""
        notes = self.notes
        with torch.autocast(x.device.type, enabled=False):
            pictures = notes.frontend(x.float())
        bands = notes.stem_extra(notes.stem(pictures)).permute(0, 2, 3, 1)      # (n, steps, bands, WIDTH)
        n, steps = bands.shape[:2]
        rest = torch.cat((notes.pitch_query() + notes.types[1], (self.key_in.bias + self.types[0])[None],
                          (self.beat_in.bias + self.types[1])[None], self.chord_token + self.types[2]))
        y = torch.cat((bands + notes.types[0], rest.to(bands.dtype).expand(n, steps, -1, -1)), 2)
        for row, time in zip(notes.row_layers, notes.time_layers):
            y = row(y.flatten(0, 1)).unflatten(0, (n, steps)).transpose(1, 2)
            y = time(y.flatten(0, 1)).unflatten(0, (n, -1)).transpose(1, 2)
        y = self.merge(notes.norm(y[:, :, -QUERIES:]).flatten(2))
        y = self.up(y.transpose(1, 2)).transpose(1, 2)[:, :x.shape[-1] * RATE // SAMPLE_RATE]
        y = self.out(y + self.adapter(y)).float()
        given = dict(zip((name for name, _ in OUTPUTS), y.split([n for _, n in OUTPUTS], -1)))
        return torch.cat((given["detail"], given["bass"]), -1)
