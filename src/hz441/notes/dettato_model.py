"""Dettato's transcriber for PyTorch: a network that hears notes in a sound (KobiMusic 2026).

After the author's code, https://github.com/kobimusic/dettato, written anew and shortened to the released network and to its use.
The names of the layers are the author's, as the file of weights asks for them. Changed from there: nothing runs in bfloat16, the
filters are made without loops, and the table of `PitchMix` is made once.

    Dettato
    Copyright 2026 KobiMusic

    This product includes software and model weights developed by KobiMusic
    (https://github.com/kobimusic/dettato, https://huggingface.co/kobimusic).

    Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0), without warranties or conditions
    of any kind.

What it looks at is a spectrum with three bins a semitone, nine times over: moved so that the 1st, 2nd … 7th harmonic of a note, and
the one an octave below, lie at the note itself, and once from shorter pieces, which tell the moment better. From there on
every key of the piano has a lane of its own, and all lanes are treated alike: what it knows of one note it knows of all. The lanes
hear each other at the distances of harmonics (`MIX`), and by attention, which goes across the keys and along the time.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 16000
HOP = 160                   # samples a column of the spectrum
STRIDE = 2                  # columns a frame of the answers: 20 ms
KEYS, LOWEST = 88, 21       # lanes; the first is the piano's lowest key, as a MIDI number
BINS = 3                    # a semitone
WIDTH = 288                 # bins of the spectrum: eight octaves, one more than the keys need
LONG, SHORT = 2048, 512     # samples of its pieces
LEAST = 1e-5                # added to every power
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
CHANNELS = 368
DILATIONS = (1, 2, 4, 8)
MIX = (-2, -1, 1, 2, -12, 12, -19, 19, -24, 24, -28, 28, -31, 31)     # semitones
HEADS = 8
ANSWERS = ("onset", "frame", "offset", "onset2", "frame2", "offset2")   # the last three for a second voice on the same key


def filters(count: int, size: int, lowest: float) -> np.ndarray:
    """(count, size / 2 + 1) triangles over the powers of a piece of `size` samples, a third of a semitone apart from `lowest` Hz up,
    each two thirds wide, but never narrower than two of its bins, and adding up to one."""
    freqs = np.linspace(0, SAMPLE_RATE / 2, size // 2 + 1)
    centres = lowest * 2.0 ** (np.arange(count) / (12 * BINS))[:, None]
    step = 2 ** (1 / (12 * BINS))
    halves = np.maximum(centres * (step - 1 / step), 2 * SAMPLE_RATE / size) / 2
    v = np.maximum(1 - np.abs(freqs - centres) / halves, 0)
    total = v.sum(axis=1, keepdims=True)
    return np.divide(v, total, out=np.zeros_like(v), where=total > 0).astype(np.float32)


class Spectrum(nn.Module):
    """(sounds, samples) -> (sounds, 9, columns, `WIDTH`) logarithms of power."""

    def __init__(self):
        super().__init__()
        shifts = [round(12 * BINS * math.log2(h)) for h in HARMONICS]
        self.starts = [s - shifts[0] for s in shifts]
        self.pieces = (LONG, SHORT)
        first = 27.5 * 2 ** (shifts[0] / (12 * BINS))
        for size, table in ((LONG, filters(WIDTH + self.starts[-1], LONG, first)), (SHORT, filters(WIDTH, SHORT, 27.5))):
            self.register_buffer(f"filters{size}", torch.from_numpy(table), persistent=False)
            self.register_buffer(f"window{size}", torch.hann_window(size), persistent=False)

    def _bands(self, x, size: int):
        z = torch.stft(x, size, HOP, window=getattr(self, f"window{size}"), pad_mode="constant", return_complex=True)
        power = (z.real.square() + z.imag.square())[:, :, :x.shape[-1] // HOP]
        return torch.log(getattr(self, f"filters{size}") @ power + LEAST)

    def forward(self, x):
        long, short = (self._bands(x, size) for size in self.pieces)
        return torch.stack([*(long[:, s:s + WIDTH] for s in self.starts), short], 1).transpose(2, 3)


class Stem(nn.Module):
    """The spectrum -> (sounds, `CHANNELS`, frames, 96): from here on a lane is a key."""

    def __init__(self, wide: int = 64):
        super().__init__()
        self.inorm = nn.BatchNorm2d(len(HARMONICS) + 1)
        self.c1, self.n1 = nn.Conv2d(len(HARMONICS) + 1, wide, 3, padding=1), nn.BatchNorm2d(wide)
        self.c2, self.n2 = nn.Conv2d(wide, wide, 3, padding=1), nn.BatchNorm2d(wide)
        self.down = nn.Conv2d(wide, CHANNELS, 3, stride=(STRIDE, BINS), padding=1)
        self.n3 = nn.BatchNorm2d(CHANNELS)

    def forward(self, x):
        x = F.gelu(self.n1(self.c1(self.inorm(x))))
        return self.n3(self.down(F.gelu(self.n2(self.c2(x)))))


class PitchMix(nn.Module):
    """What each lane takes from those at the distances `MIX`: one weight for each channel and distance."""

    def __init__(self):
        super().__init__()
        self.taps = nn.Parameter(torch.zeros(CHANNELS, len(MIX)))
        self.register_buffer("table", None, persistent=False)

    def prepare(self) -> None:
        """(channels, keys, keys): the same as a table, made once."""
        table = torch.zeros(CHANNELS, KEYS, KEYS)
        for tap, by in zip(self.taps.detach().T, MIX):
            to = torch.arange(max(0, -by), min(KEYS, KEYS - by))
            table[:, to, to + by] = tap[:, None]
        self.table = table

    def forward(self, x):
        n, c, t, p = x.shape
        table = self.table.to(x.dtype).transpose(1, 2)
        return torch.matmul(x.transpose(0, 1).reshape(c, n * t, p), table).view(c, n, t, p).transpose(0, 1)


class LaneBlock(nn.Module):
    """Each lane along the time, then among its harmonics, then what comes of it for each moment by itself."""

    def __init__(self, dilation: int = 1):
        super().__init__()
        self.pmix = PitchMix()
        self.dw_t = nn.Conv2d(CHANNELS, CHANNELS, (7, 1), padding=(3 * dilation, 0), dilation=(dilation, 1), groups=CHANNELS)
        self.norm = nn.BatchNorm2d(CHANNELS)
        self.pw1, self.pw2 = nn.Conv2d(CHANNELS, 2 * CHANNELS, 1), nn.Conv2d(2 * CHANNELS, CHANNELS, 1)
        self.gamma = nn.Parameter(torch.zeros(CHANNELS))

    def forward(self, x):
        y = self.dw_t(x)
        y = self.norm(y + self.pmix(y))
        return x + self.pw2(F.gelu(self.pw1(y))) * self.gamma[:, None, None]


class Attention(nn.Module):
    """Of a moment's lanes to each other, by how far apart they are, or (`along`) of a lane's moments."""

    def __init__(self, along: bool, reach: int = 128):
        super().__init__()
        self.along = along
        self.ln = nn.LayerNorm(CHANNELS)
        self.qkv, self.out = nn.Linear(CHANNELS, 3 * CHANNELS), nn.Linear(CHANNELS, CHANNELS)
        self.gamma = nn.Parameter(torch.zeros(CHANNELS))
        if not along:
            self.rel_bias = nn.Parameter(torch.zeros(HEADS, 2 * reach - 1))
            at = torch.arange(KEYS)
            self.register_buffer("distance", at[None] - at[:, None] + reach - 1, persistent=False)

    @staticmethod
    def turned(q, k):
        """Rotated by where they are in time (rotary positions), so that what counts is how far apart two moments are."""
        half = q.shape[-1] // 2
        speed = 1.0 / 10000 ** (torch.arange(half, device=q.device, dtype=torch.float32) / half)
        angle = torch.arange(q.shape[2], device=q.device, dtype=torch.float32)[:, None] * speed
        cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)
        return [torch.cat((x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos), -1) for x in (q, k)]

    def forward(self, x):
        n, c, t, p = x.shape
        rows = x.permute(0, 3, 2, 1) if self.along else x.permute(0, 2, 3, 1)       # (sounds, lanes, moments, channels), or moments first
        around, many = rows.shape[1:3]
        q, k, v = self.qkv(self.ln(rows)).view(n * around, many, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4).unbind()
        if self.along:
            q, k = self.turned(q, k)
            heard = F.scaled_dot_product_attention(q, k, v)
        else:
            heard = F.scaled_dot_product_attention(q, k, v, attn_mask=self.rel_bias[:, self.distance].to(q.dtype)[None])
        y = (self.out(heard.transpose(1, 2).reshape(n * around, many, c)) * self.gamma).view(n, around, many, c)
        return x + (y.permute(0, 3, 2, 1) if self.along else y.permute(0, 3, 1, 2))


class Memory(nn.Module):
    """Each lane from its start to its end and back, by a network that remembers (a GRU). In full precision."""

    def __init__(self, wide: int = 192):
        super().__init__()
        self.ln = nn.LayerNorm(CHANNELS)
        self.gru = nn.GRU(CHANNELS, wide, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * wide, CHANNELS)

    def forward(self, x):
        n, c, t, p = x.shape
        rows = self.ln(x.permute(0, 3, 2, 1).reshape(n * p, t, c))
        with torch.autocast(x.device.type, enabled=False):
            y, _ = self.gru(rows.float())
        return x + self.out(y.to(rows.dtype)).view(n, p, t, c).permute(0, 3, 2, 1)


class Dettato(nn.Module):
    """(sounds, samples) at `SAMPLE_RATE` -> (sounds, `ANSWERS`, frames, `KEYS`) scores, a frame every 20 ms. Most of it works at half
    that rate. `prepare` it once its numbers are loaded."""

    def __init__(self, depth: int = 15, each: int = 5):
        super().__init__()
        self.front, self.stem = Spectrum(), Stem()
        self.down = nn.Conv2d(CHANNELS, CHANNELS, (3, 1), stride=(2, 1), padding=(1, 0), groups=CHANNELS)
        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(LaneBlock(DILATIONS[i % len(DILATIONS)]))
            if (i + 1) % each == 0:
                self.layers += [Attention(along=False), Attention(along=True), Memory()]
        self.up_norm = nn.BatchNorm2d(CHANNELS)
        self.refine = nn.ModuleList([LaneBlock(), LaneBlock()])
        self.head = nn.Conv2d(CHANNELS, len(ANSWERS), 1)

    def prepare(self) -> Dettato:
        for m in self.modules():
            if isinstance(m, PitchMix):
                m.prepare()
        return self

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = self.front(x.float())
        fine = self.stem(x)[..., :KEYS]
        x = self.down(fine)
        for layer in self.layers:
            x = layer(x)
        x = self.up_norm(x.repeat_interleave(2, dim=2)[:, :, :fine.shape[2]] + fine)
        for layer in self.refine:
            x = layer(x)
        return self.head(x)
