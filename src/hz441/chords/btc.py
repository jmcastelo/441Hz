"""BTC: a bi-directional Transformer for musical chord recognition (Park et al. 2019, arXiv:1907.02698), in NumPy.

After the code and with the weights of ChordMini, https://github.com/ptnghia-j/ChordMini, shortened to what reads a song.

MIT License

Copyright (c) 2026 ChordMini contributors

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

from pathlib import Path

import numpy as np

from . import CLASSES, KINDS, NO_CHORD
from .weights import read_checkpoint

SAMPLE_RATE = 22050
HOP = 2048
RATE = SAMPLE_RATE / HOP        # frames a second
FIRST = -0.5 / RATE             # s: where the first one starts, as frame k is centred on k / RATE
BINS, BINS_PER_OCTAVE = 144, 24
WINDOW = 108                    # frames the network reads at once: 10 s
WIDTH, LAYERS, HEADS = 128, 8, 4
BATCH = 8                       # windows at once: few enough to stay in the processor's cache

# The network's own classes: 14 kinds on each root (class 14 * root + kind), then an unknown chord and none.
_ITS_KINDS = ("min", "maj", "dim", "aug", "min6", "6", "min7", "min", "maj7", "7", "dim", "dim", "sus", "sus")
_ITS_NONE = 169


def spectrum(signal: np.ndarray, tuning: float = 0.0) -> np.ndarray:
    """What the network reads, (frames, `BINS`): the logarithm of a constant-Q spectrum, two bins to a semitone, from a
    mono `signal` at `SAMPLE_RATE`. `tuning`: semitones the song is away from A = 440 Hz."""
    import librosa

    # librosa counts the tuning in bins.
    bins = librosa.cqt(signal, sr=SAMPLE_RATE, hop_length=HOP, n_bins=BINS, bins_per_octave=BINS_PER_OCTAVE,
                       tuning=tuning * BINS_PER_OCTAVE / 12)
    return np.log(np.abs(bins).T + 1e-6).astype(np.float32)


class Btc:
    def __init__(self, checkpoint: str | Path):
        saved = read_checkpoint(checkpoint)
        self._mean, self._std = (float(saved["normalization"][k]) for k in ("mean", "std"))
        w = {name.removeprefix("module."): np.asarray(v, np.float32) for name, v in saved["model_state_dict"].items()}
        first = "self_attn_layers."
        self._enter = w[first + "embedding_proj.weight"].T
        self._layers = [_Layer(w, f"{first}self_attn_layers.{k}.") for k in range(LAYERS)]
        self._norm = _norm(w, first + "layer_norm")
        self._leave = w["output_layer.output_projection.weight"].T, w["output_layer.output_projection.bias"]
        turns = np.arange(WINDOW)[:, None] * np.exp(-np.arange(WIDTH // 2) * np.log(1e4) / (WIDTH // 2 - 1))
        self._places = np.concatenate([np.sin(turns), np.cos(turns)], axis=1).astype(np.float32)

    def chances(self, bins: np.ndarray) -> np.ndarray:
        """The logarithms of the chances of each chord, (frames, `CLASSES`), from `spectrum`."""
        return fold(self.own_chances(bins))

    def own_chances(self, bins: np.ndarray) -> np.ndarray:
        """The same for the network's own 170 classes. Its windows overlap by half; where two meet, each counts for more the
        nearer it is to its middle."""
        n, step = len(bins), WINDOW // 2
        x = (bins - self._mean) / (self._std + 1e-8)
        x = np.pad(x.astype(np.float32), ((0, -n % step + step), (0, 0)))
        at = np.arange(0, len(x) - WINDOW + 1, step)
        hann = np.hanning(WINDOW + 2)[1:-1, None].astype(np.float32)
        total, weight = np.zeros((len(x), len(self._leave[1])), np.float32), np.zeros((len(x), 1), np.float32)
        for k in range(0, len(at), BATCH):
            some = at[k:k + BATCH]
            y = self._run(np.stack([x[s:s + WINDOW] for s in some]))
            y -= np.logaddexp.reduce(y, axis=2, keepdims=True)
            for s, part in zip(some, y):
                total[s:s + WINDOW] += part * hann
                weight[s:s + WINDOW] += hann
        return total[:n] / weight[:n]

    def _run(self, x: np.ndarray) -> np.ndarray:
        """Windows (n, `WINDOW`, `BINS`) to scores (n, `WINDOW`, 170)."""
        x = x @ self._enter + self._places
        for layer in self._layers:
            x = layer(x)
        return self._norm(x) @ self._leave[0] + self._leave[1]


class _Layer:
    """Two blocks side by side: one looks at the past of each frame, the other at its future."""

    def __init__(self, w: dict[str, np.ndarray], name: str):
        later = np.triu(np.full((WINDOW, WINDOW), -np.inf, np.float32), 1)
        self._blocks = [_Block(w, name + "attn_block.", later), _Block(w, name + "backward_attn_block.", later.T)]
        self._join = w[name + "linear.weight"].T, w[name + "linear.bias"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([b(x) for b in self._blocks], axis=2) @ self._join[0] + self._join[1]


class _Block:
    """Attention, then two convolutions over three frames, each added to what came in."""

    def __init__(self, w: dict[str, np.ndarray], name: str, mask: np.ndarray):
        heads = name + "multi_head_attention."
        self._ask, self._key, self._value, self._out = (
            w[f"{heads}{k}_linear.weight"].T for k in ("query", "key", "value", "output"))
        self._ask = self._ask * (WIDTH // HEADS) ** -0.5
        self._mask = mask
        self._norms = _norm(w, name + "layer_norm_mha"), _norm(w, name + "layer_norm_ffn")
        convolutions = [f"{name}positionwise_convolution.layers.{k}.conv." for k in range(2)]
        # Three frames, one after another, times one matrix: (out, in, 3) as (3 * in, out).
        self._convolutions = [(w[c + "weight"].transpose(2, 1, 0).reshape(3 * WIDTH, WIDTH), w[c + "bias"])
                              for c in convolutions]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x + self._attend(self._norms[0](x))
        y = self._norms[1](x)
        for matrix, bias in self._convolutions:
            y = np.pad(y, ((0, 0), (1, 1), (0, 0)))
            y = np.maximum(np.concatenate([y[:, :-2], y[:, 1:-1], y[:, 2:]], axis=2) @ matrix + bias, 0)
        return x + y

    def _attend(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        ask, key, value = (np.swapaxes((x @ m).reshape(n, WINDOW, HEADS, -1), 1, 2)
                           for m in (self._ask, self._key, self._value))
        share = ask @ np.swapaxes(key, 2, 3) + self._mask
        share -= share.max(axis=3, keepdims=True)
        np.exp(share, out=share)
        share /= share.sum(axis=3, keepdims=True)
        return np.swapaxes(share @ value, 1, 2).reshape(n, WINDOW, WIDTH) @ self._out


def _norm(w: dict[str, np.ndarray], name: str):
    gain, bias = w[name + ".gamma"], w[name + ".beta"]

    def norm(x: np.ndarray) -> np.ndarray:
        x = x - x.mean(axis=2, keepdims=True)
        std = np.sqrt(np.square(x).sum(axis=2, keepdims=True) / (WIDTH - 1))
        return gain * x / (std + 1e-6) + bias

    return norm


def fold(own: np.ndarray) -> np.ndarray:
    """The network's classes (frames, 170) as those of `KINDS`, both logarithms of chances: kinds it tells apart and 441Hz
    does not are added up, and what it gives to an unknown chord is left out."""
    out = np.full((len(own), CLASSES), -np.inf, np.float32)
    out[:, NO_CHORD] = own[:, _ITS_NONE]
    for k, kind in enumerate(_ITS_KINDS):
        into = slice(12 * KINDS.index(kind), 12 * KINDS.index(kind) + 12)
        out[:, into] = np.logaddexp(out[:, into], own[:, k:14 * 12:14])
    return out - np.logaddexp.reduce(out, axis=1, keepdims=True)
