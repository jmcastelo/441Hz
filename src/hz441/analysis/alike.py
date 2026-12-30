"""How alike are the notes of two passages? (M57): for a section of a walk that comes back, not as it was but as near to it as another
passage comes.

Each beat is cut into `PARTS_OF_A_BEAT`, and in the middle of each it is written down which of the twelve pitch classes a part sounds there
(`rolls`), one bit for each: so rhythm counts as well as pitch, the octave does not. With A and B what two passages of as many beats sound,
as pairs of a moment and a class, one of them moved by some semitones, their likeness is (Dice, 1945)

    ℓ = 2 |A ∩ B| / (|A| + |B|)

1: the same notes at the same time, 0: none in common, or nothing at all. The nearest passage of four bars, in the median: 0.72 in the
bass of the same song, 0.75 in its rest and 0.46 in its voice; in other songs 0.44, 0.60 and 0.26 (New ideas §13.22.4). No Qt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

PARTS_OF_A_BEAT = 4
_COUNT = np.array([bin(mask).count("1") for mask in range(4096)], np.uint8)


def rolls(notes: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """(beats, `PARTS_OF_A_BEAT`) which pitch classes sound (bit 0: C) in the middle of each part of each beat (s, in their order).
    `notes`: rows of start and end (s) and the pitch (semitones, 60: middle C), whatever follows."""
    share = (np.arange(PARTS_OF_A_BEAT) + 0.5) / PARTS_OF_A_BEAT
    at = (np.asarray(starts, np.float64)[:, None] + np.asarray(ends - starts, np.float64)[:, None] * share).ravel()
    out = np.zeros(len(at), np.uint16)
    _sound(np.searchsorted(at, notes[:, 0]), np.searchsorted(at, notes[:, 1]), np.round(notes[:, 2]).astype(np.int64) % 12, out)
    return out.reshape(-1, PARTS_OF_A_BEAT)


@njit(cache=True, nogil=True)
def _sound(first, last, pitch, out):
    for i in range(len(first)):
        for k in range(first[i], last[i]):
            out[k] |= np.uint16(1 << pitch[i])


def alike(passage: np.ndarray, others: np.ndarray, starts: np.ndarray, up: int = 0) -> np.ndarray:
    """ℓ of a passage, `up` semitones higher, with those of as many beats that begin at the beats `starts` of `others` (both `rolls`)."""
    up %= 12
    mask = passage.astype(np.int64)
    moved = np.ascontiguousarray((mask << up | mask >> 12 - up) & 4095)
    out = np.empty(len(starts), np.float32)
    _alike(moved, others, np.asarray(starts, np.int64), _COUNT, out)
    return out


@njit(cache=True, nogil=True)
def _alike(passage, others, starts, count, out):
    beats, parts = passage.shape
    mine = 0
    for b in range(beats):
        for q in range(parts):
            mine += count[passage[b, q]]
    for i in range(len(starts)):
        both, theirs = 0, 0
        for b in range(beats):
            for q in range(parts):
                other = others[starts[i] + b, q]
                both += count[passage[b, q] & other]
                theirs += count[other]
        out[i] = 2 * both / (mine + theirs) if mine + theirs else 0.0
