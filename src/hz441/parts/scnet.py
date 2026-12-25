"""Whole songs through SCNet (Tong et al. 2024).

The network reads and gives complex spectrograms. A song goes through in pieces of one length, so that the memory
does not grow with it, each overlapping its neighbours by 4 s at least, and the results are joined with cross-fades.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from math import ceil
from typing import Protocol

import numpy as np

from . import SAMPLE_RATE

N_FFT, HOP = 4096, 1024
PIECE = 28 * SAMPLE_RATE        # samples that go through the network at once
FADE = 4 * SAMPLE_RATE          # the least two pieces overlap, and the length of the cross-fade


class Engine(Protocol):
    """Something that runs the network."""
    name: str

    def separate(self, piece: np.ndarray) -> np.ndarray:
        """One stereo piece (2, samples), float32 at 44.1 kHz, into its parts (4, 2, samples); or more than four, the same
        number for every piece (`pair`)."""


def starts(n: int, piece: int = PIECE, fade: int = FADE) -> list[int]:
    """Where the pieces of a song of `n` samples begin: evenly spread from its start to its end, so that all are full
    of music, overlapping by `fade` at least. One piece for a song no longer than that."""
    if n <= piece:
        return [0]
    count = ceil((n - fade) / (piece - fade))
    return [round(k * (n - piece) / (count - 1)) for k in range(count)]


def separate_blocks(engine: Engine, signal: np.ndarray, progress: Callable[[int, int], None] | None = None,
                    piece: int = PIECE, fade: int = FADE) -> Iterator[np.ndarray]:
    """The parts of a stereo `signal` (2, samples), as consecutive blocks (4, 2, some samples) that add up to its length:
    a long song never lies whole in memory four times over. `progress(pieces done, pieces)` may raise to stop."""
    n = signal.shape[1]
    if signal.shape[0] != 2 or n == 0:
        raise ValueError(f"a stereo signal is needed, not one of shape {signal.shape}")
    at = starts(n, piece, fade)
    total = None            # the sum of the pieces so far, from the current one's start on
    weight = np.zeros(piece, np.float32)
    ramp = (np.arange(fade, dtype=np.float32) + 0.5) / fade
    for k, start in enumerate(at):
        if progress is not None:
            progress(k, len(at))
        x = np.zeros((2, piece), np.float32)
        x[:, :min(piece, n - start)] = signal[:, start:start + piece]
        w = np.ones(piece, np.float32)
        if k > 0:
            w[:fade] = ramp
        if k < len(at) - 1:
            w[-fade:] *= ramp[::-1]
        y = engine.separate(x) * w
        total = y if total is None else total + y
        weight += w
        done = (at[k + 1] if k < len(at) - 1 else n) - start     # nothing later reaches these samples
        yield total[:, :, :done] / weight[:done]
        total[:, :, :piece - done] = total[:, :, done:].copy()
        total[:, :, piece - done:] = 0.0
        weight[:piece - done] = weight[done:].copy()
        weight[piece - done:] = 0.0
    if progress is not None:
        progress(len(at), len(at))


def separate(engine: Engine, signal: np.ndarray, progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """All the parts of a stereo `signal` (2, samples) at once: (4, 2, samples), in the order of `PARTS`."""
    return np.concatenate(list(separate_blocks(engine, signal, progress)), axis=2)


def padding(n: int) -> int:
    """Zeros the network wants after `n` samples: whole hops, and an even number of frames."""
    pad = HOP - n % HOP
    return pad if ((n + pad) // HOP + 1) % 2 == 0 else pad + HOP


def stft(x: np.ndarray) -> np.ndarray:
    """The network's spectrogram of (channels, samples): (channels, bins, frames). Centred frames, reflected at the ends,
    and no window, as it was trained."""
    x = np.pad(x, ((0, 0), (N_FFT // 2, N_FFT // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT, axis=1)[:, ::HOP]
    return np.swapaxes(np.fft.rfft(frames, axis=2, norm="ortho"), 1, 2).astype(np.complex64)


def istft(spec: np.ndarray, n: int) -> np.ndarray:
    """Back to `n` samples from (…, bins, frames): the frames added where they overlap, divided by how many do."""
    frames = np.fft.irfft(np.swapaxes(spec, -1, -2), n=N_FFT, axis=-1, norm="ortho").astype(np.float32)
    count = frames.shape[-2]
    out = np.zeros(frames.shape[:-2] + (N_FFT + HOP * (count - 1),), np.float32)
    weight = np.zeros(out.shape[-1], np.float32)
    for t in range(count):
        out[..., t * HOP:t * HOP + N_FFT] += frames[..., t, :]
        weight[t * HOP:t * HOP + N_FFT] += 1
    return (out / np.maximum(weight, 1))[..., N_FFT // 2:N_FFT // 2 + n]
