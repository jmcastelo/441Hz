"""What a separated part plays at every quarter of a beat (M51). A beat is too coarse to draw a solo, in which two or three notes a
beat are common: of those written down of 22 jazz solos, 37 % appear with one step a beat and 63 % with four (New ideas §13.18).

Of each part are kept

- its **notes**: the note estimate of `features.pitch` averaged over each step, beside the part's level (`pitch.notes_level`), one
  byte each: `SCALE` times the square root, so that soft notes are not lost. What is under `FAINT` is left out, so that a song
  takes some 100 kB;
- its **line**: the one note it plays, if it plays one at a time, followed as its tune is (`analysis.tune`).

Two notes a fifth apart have the overtones of one that is lower than both, and a bass with no fundamental seems to play an octave
too low. So a note of the line below `LOWEST`, the low string of a bass, that hardly sounds itself while its octave does
(`UNHEARD`) is taken an octave up. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.tune import reader, tune
from .pitch import MIDI_LOW, notes_level

STEPS = 4                   # a beat
FAINT = 0.02                # of the part's level: a weaker note is not kept
SCALE = 127.0               # of a byte: a note as strong as the part's level; twice the root of it at most
LOWEST = 28                 # MIDI: E1
UNHEARD = 15.0              # dB: how much louder the octave above such a note is
_NONE = 0                   # a step without a line


@dataclass(frozen=True, eq=False)
class FineNotes:
    notes: np.ndarray       # (steps, 84) how strong each note is, beside the part's level (0: faint or none)
    line: np.ndarray        # (steps,) the note of its line, as a MIDI number; NaN where there is none


def steps(times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n · `STEPS`,) when each step of the song's n beats starts, in seconds."""
    start, long = np.asarray(times, np.float64), np.asarray(durations, np.float64)
    return (start[:, None] + long[:, None] * np.arange(STEPS) / STEPS).ravel()


def fine_notes(frames: dict[str, np.ndarray], rate: float, times: np.ndarray, durations: np.ndarray, part: str) -> FineNotes:
    """What a `part` plays, from the groups "notes" and "pitch" (84, frames) of its sound, `rate` a second."""
    count = frames["notes"].shape[1]
    cuts = np.clip(np.round(steps(times, durations) * rate).astype(int), 0, count - 1)
    frames_each = np.maximum(np.diff(np.append(cuts, count)), 1)            # (a step without a frame of its own has the next one)
    notes, energy = ((np.add.reduceat(frames[name], cuts, axis=1) / frames_each).T for name in ("notes", "pitch"))
    level = notes_level(notes)
    line = heard(tune(notes, energy, level, reader=reader(part)), energy)
    share = notes / level if level > 0 else np.zeros_like(notes)
    return FineNotes(np.where(share < FAINT, 0, share).astype(np.float32), line)


def heard(line: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """The `line` with those of its lowest notes an octave up that hardly sound themselves, by the `energy` (steps, 84) in dB."""
    line = line.copy()
    low = np.flatnonzero(line < LOWEST)
    at = line[low].astype(int) - MIDI_LOW
    line[low[energy[low, at + 12] - energy[low, at] > UNHEARD]] += 12
    return line


def packed(fine: FineNotes) -> tuple[np.ndarray, np.ndarray]:
    """(beats, `STEPS`, 84) and (beats, `STEPS`) bytes: its notes and its line."""
    notes = np.round(SCALE * np.sqrt(np.minimum(fine.notes, 4))).astype(np.uint8)
    line = np.nan_to_num(fine.line, nan=_NONE).astype(np.uint8)
    return notes.reshape(-1, STEPS, notes.shape[1]), line.reshape(-1, STEPS)


def unpacked(notes: np.ndarray, line: np.ndarray) -> FineNotes:
    """What was `packed`."""
    line = line.ravel()
    return FineNotes(np.square(notes.reshape(-1, notes.shape[2]) / np.float32(SCALE)), np.where(line == _NONE, np.nan, line))
