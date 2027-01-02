"""Sound laid on a steady beat, and moved to another key, for walks that mix the parts of songs.

`lay(x, at, to, semitones, part)` puts the instants `at` of a sound (its beats) at the instants `to`, and
everything between them in proportion. Players do not keep perfect time: a piece stretched by one ratio
has the right length, but its inner beats stray from a steady beat by some 50 ms, and two parts so
apart are heard as two bands. So the ratio changes from beat to beat.

**Key.** The sound is first resampled, which moves its pitch and its length together; the beats of the
resampled sound are then laid on the grid, which puts the length right.

**A phase vocoder** (Flanagan & Golden 1966) writes the output as overlapping windows, one every `hop`.
The window written at output time t is taken from where the map of the beats says that t lies in the
source. What it needs are phases that carry on from the window before it. The source itself tells them:
with X the spectrum there, A the spectrum one hop earlier in the source and Y' the one written last,

    Y = X · u,   u = the direction of Σ Y' · conj(A)   (over the two channels)

at each peak of the spectrum, and the bins round a peak are turned with it (Puckette 1995; Laroche &
Dolson 1999), so that a note stays one note. Both channels turn alike, which keeps the stereo image.
Where the source is not stretched A is what was written last, u stays as it was and the sound is untouched.

The windows are short for the drums, whose hits a long one would smear, and long for low notes. With them
the attacks stay as sharp as recorded; starting the phases anew at each hit was tried and added nothing.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .parts.voices import SINGERS

SR = 44100
OVERLAP = 4                    # windows over each sample
WINDOWS = {"drums": 1024, "bass": 4096, "rest": 4096, "voice": 2048,       # samples: short for hits, long for low notes
           # The instruments: the shorter one where the notes stay about as true as the voice's with it (New ideas §13.19.6).
           "piano": 4096, "synthesiser": 4096, "electric guitar": 4096, "acoustic guitar": 4096,
           **dict.fromkeys(("trumpet", "low brass", "saxophone", "woodwinds", "violins", "cellos", "organ", "plucked strings",
                            "percussion", *SINGERS), 2048)}
CHUNK = 256                    # windows transformed at once


@njit(cache=True, nogil=True)
def _carry(A, X, Y, last):
    """Fill Y (windows, 2, bins) with X turned so that each window carries on from the one before, `last` being
    the one written before the first (changed in place)."""
    frames, channels, bins = X.shape
    m = np.empty(bins, np.float32)
    for f in range(frames):
        for k in range(bins):
            s = np.float32(0.0)
            for c in range(channels):
                z = X[f, c, k]
                s += z.real * z.real + z.imag * z.imag
            m[k] = s
        k0, peak = 0, -1
        for k in range(bins + 1):
            top = k < bins and (k < 1 or m[k] > m[k - 1]) and (k < 2 or m[k] > m[k - 2]) \
                and (k > bins - 2 or m[k] >= m[k + 1]) and (k > bins - 3 or m[k] >= m[k + 2])
            if not top and k < bins:
                continue
            k1 = bins                          # where the peak before this one ends: the lowest bin between them
            if k < bins:
                if peak < 0:
                    peak = k
                    continue
                k1 = peak + 1
                for j in range(peak + 1, k + 1):
                    if m[j] < m[k1]:
                        k1 = j
            u = 1.0 + 0.0j
            if peak >= 0:
                s = 0.0 + 0.0j
                for c in range(channels):
                    s += last[c, peak] * np.conj(A[f, c, peak])
                size = abs(s)
                if size > 1e-20:
                    u = s / size
            for c in range(channels):
                for j in range(k0, k1):
                    Y[f, c, j] = X[f, c, j] * u
            k0, peak = k1, k
        last[:] = Y[f]


def lay(x: np.ndarray, at: np.ndarray, to: np.ndarray, semitones: float = 0.0, part: str = "rest") -> np.ndarray:
    """The sound x, (n, 2) float32 at SR, with its instants `at` (s, increasing) at `to` (s, increasing), moved by
    `semitones`. Before the first instant and after the last it runs at its own pace; it lasts as long as there is
    sound for it."""
    from scipy.fft import irfft, rfft

    at, to = np.asarray(at, float), np.asarray(to, float)
    if len(at) != len(to) or len(at) < 2 or (np.diff(at) <= 0).any() or (np.diff(to) <= 0).any():
        raise ValueError("the instants must come in pairs, in order")
    seconds = to[-1] + len(x) / SR - at[-1]
    n = max(0, int(round(seconds * SR)))
    if n == 0 or len(x) == 0:
        return np.zeros((n, 2), np.float32)
    ratio = 2.0 ** (semitones / 12)
    if abs(semitones) > 0.005:
        import soxr

        x = soxr.resample(np.asarray(x, np.float32), SR * ratio, SR)
    size = WINDOWS[part]
    hop = size // OVERLAP
    pad = size + hop                                              # silence before the sound and after it
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    frames = n // hop + OVERLAP + 1
    starts = (np.arange(frames) - OVERLAP + 1) * hop              # of the windows, in the output
    t = (starts + size / 2) / SR                                  # their middles, and where these lie in the source
    where = np.interp(t, to, at)
    where = np.where(t < to[0], at[0] - (to[0] - t), np.where(t > to[-1], at[-1] + (t - to[-1]), where))
    source = np.round(where / ratio * SR - size / 2).astype(np.int64) + pad
    source = np.clip(source, hop, len(x) + pad)
    padded = np.concatenate([np.zeros((pad, 2), np.float32), x, np.zeros((pad + size, 2), np.float32)])
    slices = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)            # (starts, 2, size)
    out = np.zeros(((frames - 1) * hop + size, 2), np.float32)
    last = np.zeros((2, size // 2 + 1), np.complex64)
    for i in range(0, frames, CHUNK):
        s = source[i:i + CHUNK]
        A = rfft(slices[s - hop] * window, axis=2)
        X = rfft(slices[s] * window, axis=2)
        Y = np.empty_like(X)
        _carry(A, X, Y, last)
        y = irfft(Y, size, axis=2) * window
        for f in range(len(s)):
            out[(i + f) * hop:(i + f) * hop + size] += y[f].T
    # (Hann windows squared, a quarter of their length apart, add up to 3/2.)
    lead = (OVERLAP - 1) * hop
    return out[lead:lead + n] / np.float32(1.5 * OVERLAP / 4)
