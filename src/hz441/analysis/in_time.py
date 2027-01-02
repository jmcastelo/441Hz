"""Do two parts play in time with each other? (M58): whether they start their notes together, as a section of winds does, or a singer and the
backing voices.

That both sound at the same time says little, as most parts sound most of the time where they play at all. The starts of the notes do. Each beat is cut
into `PLACES`, and it is written down in which of them a part starts a note (`strikes`), one bit for each. Nobody plays so exactly, so a start counts
by half in the places beside it: with a(k) 1 where one starts and 0 elsewhere,

    x(k) = min(1, a(k) + (a(k − 1) + a(k + 1)) / 2)

The measure is the correlation of x and y, those of the two parts, over all the places of the passage. So it does not matter how many notes they play: 1 is
the same rhythm, 0 no more in common than chance has it, and below 0 each plays where the other rests.

In the library two winds of a song that play at once have 0.52 in the mean of two bars, 0.11 if one of them is moved by some bars, and 0.04 if they are of
different songs. A voice and its backing voices have 0.43, 0.15 and 0.05, a voice and a saxophone 0.06: they take turns (M58, step 5). No Qt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

PLACES = 12                 # of a beat: it can be cut in four and in three


def strikes(starts: np.ndarray, beats: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """(beats,) in which places of each beat a part starts a note (bit 0: on the beat). `starts`: of its notes (s); `beats`, `ends`: when each beat begins and
    ends. The first place reaches from half a place before the beat to half a place after it."""
    beats, out = np.asarray(beats, np.float64), np.zeros(len(beats), np.uint16)
    long = np.asarray(ends, np.float64) - beats
    at = np.searchsorted(beats - long / (2 * PLACES), starts, "right") - 1
    at, starts = at[at >= 0], np.asarray(starts, np.float64)[at >= 0]
    place = np.floor((starts - beats[at]) / long[at] * PLACES + 0.5).astype(int)
    there = (place >= 0) & (place < PLACES)
    np.bitwise_or.at(out, at[there], (1 << place[there]).astype(np.uint16))
    return out


@njit(cache=True, nogil=True)
def _blurred(bits, beat, x):
    """x of the places of a beat, into `x`."""
    near = np.int64(bits[beat]) << 1                                 # and, before and after them, the nearest of the beats beside it
    if beat:
        near |= np.int64(bits[beat - 1]) >> (PLACES - 1)
    if beat + 1 < len(bits):
        near |= (np.int64(bits[beat + 1]) & 1) << (PLACES + 1)
    for k in range(PLACES):
        x[k] = 1.0 if near >> (k + 1) & 1 else 0.5 * ((near >> k & 1) + (near >> (k + 2) & 1))


@njit(cache=True, nogil=True)
def _in_time(bits, rows, other, ends, out):
    x, ys = np.zeros(PLACES), np.zeros((ends[-1], PLACES))
    for b in range(ends[-1]):
        _blurred(other, b, ys[b])
    for i in range(len(rows)):
        x1 = x2 = y1 = y2 = xy = 0.0
        j = 0
        for b in range(ends[-1]):
            if rows[i] + b >= len(bits):
                break
            _blurred(bits, rows[i] + b, x)
            for k in range(PLACES):
                y = ys[b, k]
                x1, x2, y1, y2, xy = x1 + x[k], x2 + x[k] * x[k], y1 + y, y2 + y * y, xy + x[k] * y
            if b + 1 == ends[j]:
                n = ends[j] * PLACES
                apart = (x2 - x1 * x1 / n) * (y2 - y1 * y1 / n)
                out[i, j] = (xy - x1 * y1 / n) / np.sqrt(apart) if apart > 1e-9 else 0.0
                j += 1


def in_time(bits: np.ndarray, rows: np.ndarray, other: np.ndarray, ends: list[int]) -> np.ndarray:
    """(rows, ends): how well a part (its `strikes`) keeps time with another from each of these rows on, for each of these numbers of beats, in their order.
    `other`: what that one strikes in as many beats as the last of them, or more. 0 where one of them starts no note."""
    out = np.zeros((len(rows), len(ends)), np.float32)
    _in_time(bits, np.asarray(rows, np.int64), np.asarray(other, np.uint16), np.asarray(ends, np.int64), out)
    return out
