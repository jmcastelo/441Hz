"""A song's tune (M42): the line a voice or a lead instrument draws, followed through the stored notes.

The strongest note of a beat is often the accompaniment's, so the tune is not looked for by strength alone.
At each beat (or frame) every semitone q from `LOW` to `HIGH`, the range of voices and leads, is weighed by nine
**clues** (`CLUES`), read from the note estimates n and the energy per semitone E (dB) of `features.pitch`:
how strong the note is beside the beat's strongest, how much energy it has and how much its neighbours a semitone
away have (a voice glides and trembles, and spreads over them; a piano or a guitar does not), its second
partial, and its height. Their weighted sum s_t(q) is a score, and

    p_t(q) = exp s_t(q) / Σ_r exp s_t(r)

the chance that the tune is on q. The `WEIGHTS` are a conditional logistic regression fitted once to 110 sung
songs with annotated pitch (New ideas §13.6), each also transposed, so that no singer's range is favoured.

The tune is the path that maximises

    Σ_t ln p_t(q_t) − c Σ_t min(max(|q_t − q_{t−1}| − 1, 0), OCTAVE)

where a step of a semitone or none is free and a leap costs up to an octave's worth. The cost c is `LEAP_BEAT` a
semitone between beats and `LEAP_FRAME` between frames, many times shorter.

Where the strongest note in the range is under `CLEAR` of the song's level of notes, there is no tune (NaN). The
line does not know whether anyone sings: with no voice or lead it follows what is most like one.

**Other lines** (M44) are followed by the same clues over another range and with weights of their own (`Reader`): the tune
in the voice of a separated song (`VOICE`), where no accompaniment competes and lower notes can be let in, and the
**bass note**, in the separated bass (`BASS`) or in the whole mix (`BASS_MIX`). Those were fitted to 50 songs of MUSDB18, to the
pitch that `pyin` finds in the true voices and basses (New ideas §13.9). No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..features.pitch import MIDI_LOW, N_NOTES, notes_level
from .parts import KINDS

LOW, HIGH = 50, 86          # MIDI: D3 to D6
FAINT = 0.003               # of the level: notes weaker than this are all as faint
OCTAVE = 12                 # semitones: a longer leap costs no more
LEAP_BEAT, LEAP_FRAME = 0.1, 1.0
CLEAR = 0.05                # of the level: a weaker note is no tune
MIN_BEATS = 20              # beats with a tune a song needs for its median pitch

CLUES = ("note, beside the strongest", "energy, beside the strongest", "energy a semitone below, beside its own",
         "energy a semitone above, beside its own", "note a semitone below", "note a semitone above",
         "second partial, beside its own energy", "height", "height squared")
WEIGHTS = np.array([1.396, 2.915, 1.893, 1.674, 0.161, 0.238, 1.222, 0.139, -0.905])


@dataclass(frozen=True, eq=False)
class Reader:
    """What a line is followed by: the range of its notes (MIDI, both included) and the weights of the `CLUES`."""
    low: int
    high: int
    weights: np.ndarray


MIX = Reader(LOW, HIGH, WEIGHTS)
VOICE = Reader(45, 86, np.array([1.808, 0.637, 0.572, 1.030, 0.285, 0.067, 0.693, -1.853, -0.257]))        # A2 to D6
BASS = Reader(25, 60, np.array([2.926, 0.919, 1.874, -0.511, 0.442, 0.297, 1.732, -0.330, 0.387]))        # C♯1 to C4
BASS_MIX = Reader(25, 60, np.array([1.852, 3.716, 1.337, 0.818, 0.378, 0.050, 2.939, -1.724, 0.211]))
CHORDS = KINDS["guitars"] + KINDS["keyboards"]      # those that play several notes at a time


def reader(name: str) -> Reader:
    """What the line of the voice, of an instrument or of the bass is followed by."""
    return BASS if name == "bass" else MIX if name in CHORDS else VOICE


def clues(notes: np.ndarray, energy: np.ndarray, level: float, low: int = LOW, high: int = HIGH) -> np.ndarray:
    """(n, high − low + 1, `CLUES`) from rows of notes and of energies (dB), both (n, 84). Notes in natural
    logarithms of their share of the level, energies in tens of a factor (20 dB), heights in octaves from A♭4."""
    at = np.arange(low - MIDI_LOW, high - MIDI_LOW + 1)
    a = np.log(np.maximum(notes / level, FAINT))
    e = energy / 20.0
    own, height = e[:, at], np.broadcast_to((at + MIDI_LOW - 68) / 12.0, (len(a), len(at)))
    return np.stack([a[:, at] - a[:, at].max(axis=1, keepdims=True), own - e.max(axis=1, keepdims=True),
                     e[:, at - 1] - own, e[:, at + 1] - own, a[:, at - 1], a[:, at + 1], e[:, at + 12] - own,
                     height, height ** 2], axis=2)


@njit(cache=True)
def _path(gain: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """The columns of the best path through `gain` (n, k), less cost[|step|] at each step."""
    n, k = gain.shape
    back = np.zeros((n, k), np.int64)
    score = gain[0].copy()
    new = np.empty(k)
    for t in range(1, n):
        for j in range(k):
            best, at = -np.inf, 0
            for i in range(k):
                v = score[i] - cost[abs(i - j)]
                if v > best:
                    best, at = v, i
            new[j] = best + gain[t, j]
            back[t, j] = at
        score[:] = new
    out = np.empty(n, np.int64)
    out[-1] = np.argmax(score)
    for t in range(n - 1, 0, -1):
        out[t - 1] = back[t, out[t]]
    return out


def tune(notes: np.ndarray, energy: np.ndarray, level: float | None = None, leap: float = LEAP_BEAT,
         reader: Reader = MIX) -> np.ndarray:
    """(n,) the tune's pitch at each row as a MIDI number, NaN where there is none, from the feature groups
    "notes" and "pitch" (the energy in dB), both (n, 84). `level`: the song's (`notes_level`), when the rows are
    only part of it; `leap`: the cost of a semitone; `reader`: another line than the tune of the whole mix."""
    n = np.nan_to_num(np.asarray(notes, np.float64)).reshape(-1, N_NOTES)
    if level is None or not np.isfinite(level):
        level = notes_level(n)
    if not len(n) or level <= 0:
        return np.full(len(n), np.nan)
    s = clues(n, np.asarray(energy, np.float64), level, reader.low, reader.high) @ reader.weights
    s -= s.max(axis=1, keepdims=True)
    s -= np.log(np.exp(s).sum(axis=1, keepdims=True))
    cost = leap * np.clip(np.arange(s.shape[1]) - 1.0, 0.0, OCTAVE)
    line = reader.low + _path(s, cost).astype(np.float64)
    line[n[:, reader.low - MIDI_LOW:reader.high - MIDI_LOW + 1].max(axis=1) < CLEAR * level] = np.nan
    return line


def tune_pitch(line: np.ndarray, audible: np.ndarray | None = None) -> float:
    """The median pitch of a song's tune by beats (over the `audible` ones); NaN with fewer than `MIN_BEATS`."""
    line = np.asarray(line, np.float64)
    ok = np.isfinite(line) if audible is None else np.isfinite(line) & np.asarray(audible, bool)
    return float(np.median(line[ok])) if ok.sum() >= MIN_BEATS else float("nan")
