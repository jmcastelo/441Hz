"""The top line of notes (M56): the tune of an instrument that leads, from the notes that Dettato heard in its part.

Of an instrument that plays several notes at a time the tune is mostly the highest. So at each moment, a `STEP` long, the line is on
the highest note that sounds (`highest`). Between two notes of a tune there is often a gap in which a lower one that is still held
shows through, or nothing: the line does not fall for so short a time (`GAP`). At a beat it is on the note that it is on the longest (`by_beats`),
if it is on any for `SOUNDS` of the beat; and at any moment on that of the moment (`at`).

In real pop songs with known notes it is right in 72 % of the beats of a piano, where the line that `tune` follows is in 16; in the
written solos of trumpets and saxophones a little better by beats, 83 % against 81, and clearly so moment by moment, 86 % against 77
(New ideas §13.21). A singer is better followed by `tune`: a voice glides, and notes do not. No Qt.
"""

from __future__ import annotations

import numpy as np

STEP = 0.01                     # s: the notes are kept in hundredths (`parts.store`)
GAP = 0.05                      # s
SOUNDS = 0.2                    # of a beat: with more, the short notes of a fast solo are lost
PITCHES = 128
NONE = -1


def highest(notes: np.ndarray, seconds: float) -> np.ndarray:
    """(steps,) the highest of these `notes` (rows of start, end, pitch, …) at each `STEP` of so many `seconds`, `NONE` where none sounds."""
    line = np.full(int(np.ceil(seconds / STEP - 1e-6)), NONE)
    for start, end, pitch in notes[np.argsort(notes[:, 2], kind="stable"), :3]:
        first = round(start / STEP)
        line[first:max(round(end / STEP), first + 1)] = pitch
    cuts = np.flatnonzero(np.diff(line)) + 1
    for a, b in zip(cuts[:-1], cuts[1:]):
        if (b - a) * STEP <= GAP + 1e-6 and line[a - 1] > line[a] < line[b]:
            line[a:b] = line[a - 1]
    return line


def at(line: np.ndarray, times: np.ndarray) -> np.ndarray:
    """(times,) the note of the line (`highest`) at these moments (s), NaN where there is none."""
    k = np.floor(np.asarray(times, np.float64) / STEP + 1e-6).astype(int)
    inside = (k >= 0) & (k < len(line))
    found = line[np.where(inside, k, 0)] if len(line) else np.full(len(k), NONE)
    return np.where(inside & (found != NONE), found, np.nan)


def by_beats(line: np.ndarray, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(beats,) the note that the line is on the longest in each beat, NaN where it is on none for `SOUNDS` of it."""
    beats, edges = len(times), np.round(np.append(times, times[-1] + durations[-1]) / STEP).astype(int)
    beat = np.searchsorted(edges, np.arange(len(line)), side="right") - 1
    ok = (line != NONE) & (beat >= 0) & (beat < beats)
    held = np.bincount(beat[ok] * PITCHES + line[ok], minlength=beats * PITCHES).reshape(beats, PITCHES)
    return np.where(held.sum(axis=1) >= SOUNDS * np.diff(edges), held.argmax(axis=1), np.nan)
