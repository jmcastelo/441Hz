"""Do the notes of two parts fit? (M52): what a tune, or a bass, plays on the notes of a harmony, and what beside them.

Two passages can be on the same chord while a note of the one lies a semitone beside a note of the other, which is heard as
wrong. The notes of every part are kept (`features.part_notes`), so they can be compared themselves. In every beat they are
folded into one octave, the twelve pitch classes, and those weaker than `HEARD` of the beat's strongest are left out
(`classes`). With x_b(i) how strongly the one part plays the class i in beat b, moved to its new key, and Y_b the classes that
the other plays (`played`), the fit (`fits`) is

    F = ( Σ x_b(i) on a class of Y_b  −  Σ x_b(i) a semitone beside one, and on none ) / Σ x_b(i)

over the beats in which the other plays anything: 1 if every note is one of the other's, −1 if every one lies beside one, 0 if
there is nothing to compare. In the songs themselves a voice's notes are on one of the rest's for 38 % and beside one for 19 %;
with the rest of another passage, 22 % and 32 % (New ideas §13.19.3). No Qt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..features.pitch import MIDI_LOW

HEARD = 0.3             # of the strongest class of its beat: what is weaker is left out
_BITS = 1 << np.arange(12)


def classes(notes: np.ndarray) -> np.ndarray:
    """(beats, 12) how strongly a part plays each pitch class (0 = C) in each beat, what is weak left out, from its `notes`
    (beats, semitones): 0–255, a share of the strongest of the song."""
    notes = np.maximum(np.nan_to_num(np.asarray(notes, np.float32)), 0)
    found = np.roll(notes.reshape(len(notes), notes.shape[1] // 12, 12).sum(axis=1), MIDI_LOW % 12, axis=1)
    top = found.max(axis=1, keepdims=True, initial=0)
    if not top.any():
        return np.zeros((len(notes), 12), np.uint8)
    return np.ceil(np.where(found >= HEARD * top, found, 0) * (255 / top.max())).astype(np.uint8)       # (what is heard is never 0)


def played(found: np.ndarray) -> np.ndarray:
    """(beats,) which of these `classes` are played: a bit for each."""
    return (found > 0) @ _BITS


def moved(mask: np.ndarray, up: int) -> np.ndarray:
    """What is `played`, `up` semitones higher."""
    return (mask << up % 12 | mask >> 12 - up % 12) & 4095


@njit(cache=True, nogil=True)
def _fits(notes, starts, other, others, beats, up, out):
    for i in range(len(out)):
        on = beside = total = 0
        for b in range(beats):
            mask = other[others[i] + b]
            if not mask:
                continue
            near = (mask << 1 | mask >> 11 | mask >> 1 | mask << 11) & ~mask
            for c in range(12):
                x = int(notes[starts[i] + b, c])
                if x:
                    bit = 1 << (c + up) % 12
                    total += x
                    if mask & bit:
                        on += x
                    elif near & bit:
                        beside += x
        out[i] = (on - beside) / total if total else 0.0


def fits(notes: np.ndarray, starts: np.ndarray, other: np.ndarray, others: np.ndarray, beats: int, up: int = 0) -> np.ndarray:
    """F of the notes (`classes`) in the `beats` from each of `starts`, moved up by `up` semitones, with what the other part plays
    (`played`) in those from each of `others`. Either may be a single passage, compared with all of the other's."""
    starts, others = np.broadcast_arrays(np.asarray(starts, np.int64), np.asarray(others, np.int64))
    out = np.empty(len(starts), np.float32)
    _fits(notes, np.ascontiguousarray(starts), np.asarray(other, np.int64), np.ascontiguousarray(others), beats, up % 12, out)
    return out
