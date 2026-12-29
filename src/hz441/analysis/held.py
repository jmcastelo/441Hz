"""Which notes would a cut break? (M57): for walks that mix parts, whose pieces should not start in the middle of a note.

A piece that begins inside a long note begins without its attack, and one that ends inside one breaks it off. Where the notes of the parts
have been heard (`notes`, M56), this is known beforehand. A note is broken by a cut if it began more than `MARGIN` before it and goes on
for more than `MARGIN` after it; what `held` gives is the share of the notes sounding there that are broken: 1 inside a chord that is held
on, 0 between two. Pieces are not judged by it as it is, or a walk would flee to music with short notes, but beside what is usual in their
song (`parts_walk.Material.broken`; New ideas §13.22.1). No Qt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MARGIN = 0.1            # s: a note that starts or ends so near a cut is not broken by it


def held(notes: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """(beats, 2) the share of what sounds there that is broken by a cut at the start, and at the end, of each beat (s, in their order).
    `notes`: rows of start and end (s), whatever follows. Where nothing sounds, nothing is broken: 0."""
    first, last = notes[:, 0], notes[:, 1]
    out = np.zeros((len(starts), 2), np.float32)
    for k, (at, side) in enumerate(((starts, -MARGIN), (ends, MARGIN))):
        # (what counts as sounding at a start is what goes on after it, and at an end what was there before it)
        broken = _across(np.asarray(at, np.float64), first + MARGIN, last - MARGIN)
        out[:, k] = broken / np.maximum(_across(np.asarray(at, np.float64), first + side, last + side), 1)
    return out


@njit(cache=True, nogil=True)
def _across(at, first, last):
    """How many of the stretches from `first` to `last` have each of the times `at`, which grow, inside them."""
    change = np.zeros(len(at) + 1, np.int64)
    for a, b in zip(np.searchsorted(at, first, "right"), np.searchsorted(at, last, "left")):
        if b > a:
            change[a] += 1
            change[b] -= 1
    return np.cumsum(change)[:-1]
