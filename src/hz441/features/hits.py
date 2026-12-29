"""The hits of a song's separated drums (M49), beat by beat: they have no notes, so this is what they play; and where the other
parts start their notes (M51), which is heard in the same way.

At each frame (`HOP` samples) and in each of the three `BANDS`, roughly those of the kick, the snare and the cymbals, the **rise**
is how much louder the sound has become since the frame before,

    r_k(t) = mean over the mel bands m in k of max(L_m(t) − L_m(t − 1), 0)

with L_m the energy of a mel band in dB, not below `FLOOR` under the song's loudest (so that the noise of the stored sound in a
pause is no hit). Of each beat, `PLACES` places are kept, the first on the beat itself, each with the strongest rise nearer to it
than to the next one. Twelve places can be divided by four and by three: they fit sixteenths, triplets and swing.

Of the ways tried, this one tells best whether eight beats are played the same (New ideas §13.17).

A note of another part starts where the mean of its three rises has a **peak**: nothing within `REACH` on either side rises more,
or one start would light the places beside its own. That tells the starts of what is struck, plucked or blown hard, and hardly those
of what swells, such as strings or pads; seven other ways do no better (New ideas §13.18). No Qt.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .beats import LEAD

N_FFT, HOP = 1024, 128      # samples: windows of 46 ms every 6 ms, at 22 050 Hz
N_MELS, TOP = 64, 10_000.0  # mel bands, up to so many Hz
BANDS = (150.0, 2500.0)     # Hz: between the low and the middle band, and between the middle and the high one
PLACES = 12
FLOOR = 60.0                # dB
EARLY = 0.015               # s: the rise of a hit peaks this long before it, when the window begins to hold it …
SHIFT = EARLY - LEAD        # … and a beat starts so long before its own hit (`beats.LEAD`), which is to fall on its first place
REACH = 0.035               # s
_BLOCK = 4096               # frames transformed at a time


def rises(signal: np.ndarray, rate: int) -> np.ndarray:
    """(3, frames) how much louder each band becomes at each frame, in dB."""
    import librosa

    mel = librosa.filters.mel(sr=rate, n_fft=N_FFT, n_mels=N_MELS, fmax=TOP).T
    centres = librosa.mel_frequencies(N_MELS + 2, fmin=0.0, fmax=TOP)[1:-1]
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    x = np.pad(np.asarray(signal, np.float32), N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    power = np.concatenate([(np.abs(rfft(frames[i:i + _BLOCK] * window, axis=1)) ** 2) @ mel for i in range(0, len(frames), _BLOCK)])
    loudest = float(power.max())
    if not loudest > 0:
        return np.zeros((len(BANDS) + 1, len(frames)), np.float32)
    level = 10 * np.log10(np.maximum(power, loudest * 10 ** (-FLOOR / 10)))
    up = np.maximum(np.diff(level, axis=0, prepend=level[:1]), 0.0)
    of = np.searchsorted(BANDS, centres, side="right")
    return np.stack([up[:, of == k].mean(axis=1) for k in range(len(BANDS) + 1)]).astype(np.float32)


def beat_hits(signal: np.ndarray, rate: int, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n, 3, `PLACES`) the hits of the drums' mono `signal` over the song's n beats, which follow one another."""
    return _by_place(rises(signal, rate), rate, times, durations)


def note_starts(signal: np.ndarray, rate: int, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n, `PLACES`) how much the mono `signal` of another part rises where it starts its notes, in dB, over the song's n beats."""
    up = rises(signal, rate).mean(axis=0, keepdims=True)
    peaks = np.where(up < maximum_filter1d(up, 2 * round(REACH * rate / HOP) + 1, axis=1), 0, up)
    return _by_place(peaks, rate, times, durations)[:, 0]


def place_edges(times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n · `PLACES` + 1,) when each place of the song's n beats begins, and when the last one ends, in seconds."""
    start, long = np.asarray(times, np.float64), np.asarray(durations, np.float64)
    edges = start[:, None] + long[:, None] * (np.arange(PLACES) - 0.5) / PLACES
    return np.append(edges.ravel(), start[-1:] + long[-1:] * (1 - 0.5 / PLACES))


def _by_place(up: np.ndarray, rate: int, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n, k, `PLACES`) the strongest of k rows of rises (k, frames) at each place of the n beats."""
    if not len(times):
        return np.zeros((0, len(up), PLACES), np.float32)
    edges = place_edges(times, durations)
    at = np.maximum.accumulate(np.clip(np.round((edges - SHIFT) * rate / HOP).astype(int), 0, up.shape[1]))
    padded = np.pad(up, ((0, 0), (0, 1)))           # (past the end of the sound: nothing)
    return np.maximum.reduceat(padded, at, axis=1)[:, :-1].reshape(len(up), len(times), PLACES).transpose(1, 0, 2)
