"""What of the notes that Dettato hears counts, by part (M56). Notes are rows of start and end (s), pitch (MIDI) and how sure it is.

- Any part: from `SURE` on. One limit for all does as well as the best for each.
- A voice sings one note at a time: of those that sound together the surest (`one_at_a_time`). The network often gives several.
- A bass plays one at a time: the lowest (`lowest`), in the octave in which 441Hz's own reader hears it (`in_octave`), for the
  network hears some basses an octave too high.
- Where a part lies `FAINT` under the song there is nothing but a residue of the others: `sounds` says where it is not so, and
  the rest is not even looked at. In the voice, 31 of 100 notes were found there, and none was right.

Measured on 100 pop songs with known notes (New ideas §13.21). No Qt.
"""

from __future__ import annotations

import numpy as np

from ..parts.voices import LEAD_VOICE

SURE = 0.3
FAINT = 1e-4                    # of the power of the song where it is loud (−40 dB)
LOUD = 90                       # percentile of the song's levels
OCTAVES = (0, -12, 12)          # the first counts if none is better
AROUND = 10.0                   # s: the octave is that of the notes so near, half of it on either side
OVERTONES = (12, 19, 24, 28, 31, 34, 36)        # semitones over a note: its 2nd to 8th partials
TOGETHER, STILL = 0.05, 0.03    # s: notes that start nearer than this start together; one that ends this much after another starts still sounds


def sounds(part: np.ndarray, song: np.ndarray) -> np.ndarray:
    """Where a part is heard, from its levels and the song's (mean squares, at the same moments)."""
    return part > FAINT * np.percentile(song, LOUD)


def one_at_a_time(notes: np.ndarray) -> np.ndarray:
    """Without the notes that share more than half of the shorter one's time with a surer one that stays."""
    first, last, stays = notes[:, 0].tolist(), notes[:, 1].tolist(), np.ones(len(notes), bool)
    for group in _overlapping(notes):
        kept: list[tuple[float, float]] = []
        for i in group[np.argsort(-notes[group, 3], kind="stable")].tolist():
            a, b = first[i], last[i]
            if any(min(b, d) - max(a, c) > 0.5 * min(b - a, d - c) for c, d in kept):
                stays[i] = False
            else:
                kept.append((a, b))
    return notes[stays]


def _overlapping(notes: np.ndarray) -> list[np.ndarray]:
    """The groups of notes that sound together, one after the other without a gap: which they are, in their order; most notes of a voice
    are in none."""
    if not len(notes):
        return []
    order = np.argsort(notes[:, 0], kind="stable")
    new = np.flatnonzero(notes[order[1:], 0] >= np.maximum.accumulate(notes[order, 1])[:-1]) + 1        # nothing before lasts so long
    return [np.sort(group) for group in np.split(order, new) if len(group) > 1]


def lowest(notes: np.ndarray) -> np.ndarray:
    """One note at a time: the lowest of those that start together, and none that begins on an overtone of the one that still sounds. Any
    other note ends the one before."""
    line: list[np.ndarray] = []
    for note in notes[np.lexsort((notes[:, 2], np.round(notes[:, 0] / TOGETHER)))]:
        if line and line[-1][1] > note[0]:
            last = line[-1]
            if last[1] > note[0] + STILL and (abs(last[0] - note[0]) < TOGETHER or note[2] - last[2] in OVERTONES):
                continue
            last[1] = note[0]
        line.append(note)
    return np.array(line).reshape(-1, notes.shape[1])


def in_octave(notes: np.ndarray, line: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The notes of a bass moved an octave up or down where that agrees better with the `line` (MIDI, NaN: none) that 441Hz follows,
    a value for each step between `edges` (s): over `AROUND` seconds, by how long the two are on the same note."""
    if not len(notes):
        return notes
    same = np.zeros((len(OCTAVES), len(notes)))
    first = np.clip(np.searchsorted(edges, notes[:, 0], "right") - 1, 0, len(line))
    last = np.clip(np.searchsorted(edges, notes[:, 1], "left"), 0, len(line))
    for i, (a, b) in enumerate(zip(first, last)):
        inside = np.minimum(edges[a + 1:b + 1], notes[i, 1]) - np.maximum(edges[a:b], notes[i, 0])
        same[:, i] = [np.maximum(inside, 0)[line[a:b] == notes[i, 2] + by].sum() for by in OCTAVES]
    middle = notes[:, :2].mean(axis=1)
    order = np.argsort(middle)
    upto = np.pad(np.cumsum(same[:, order], axis=1), ((0, 0), (1, 0)))
    near = [np.searchsorted(middle[order], middle + by) for by in (-AROUND / 2, AROUND / 2)]
    agreed = upto[:, near[1]] - upto[:, near[0]]
    moved = notes.copy()
    moved[:, 2] += np.array(OCTAVES)[(agreed + 1e-6 * (np.array(OCTAVES) == 0)[:, None]).argmax(axis=0)]
    return moved


def that_count(part: str, notes: np.ndarray, line: np.ndarray | None = None, edges: np.ndarray | None = None) -> np.ndarray:
    """What of a part's `notes` is taken as played. For a bass, the `line` that 441Hz follows, as for `in_octave`, if it is known."""
    notes = notes[notes[:, 3] >= SURE]
    if part in ("voice", LEAD_VOICE):
        return one_at_a_time(notes)
    if part != "bass":
        return notes
    return lowest(notes) if line is None or edges is None else in_octave(lowest(notes), line, edges)
