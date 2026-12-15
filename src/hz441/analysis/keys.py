"""Keys: where each beat stands on the circle of fifths, and how long that holds.

A key and its relative minor use the same seven notes (C major and A minor: the white keys), and
estimating a key from audio confuses the two more than any other pair, so a beat is given one of
12 **places** on the circle of fifths (C = 0, G = 1, D = 2, ... F = 11), each a major key with its
relative minor: the places DJs use for *harmonic mixing*. Two neighbouring places share six notes.

**Evidence**: the beat's pitch-class shares averaged over `EVIDENCE_BEATS` beats around it (within
its song), correlated with the Krumhansl–Kessler profiles (Krumhansl & Kessler 1982) of the place's
major key and of its relative minor; the better of the two.

**The key track**: Viterbi decoding along each song of a hidden Markov model over the 12 places
(as Noland & Sandler 2006 follow keys): emissions `SHARPNESS` times the evidence (as log
probabilities); a place mostly stays, moves one step with probability `MOVE` a beat and anywhere
else with `JUMP` in all. Much of what it still follows is chord motion (tonic and dominant are
neighbours), which a tolerance of one step absorbs.

**Clarity** (0–1): the evidence of the beat's place over `CLARITY_BEATS` beats, from
`CLARITY_FLOOR` (0) to `CLARITY_FLOOR + CLARITY_RANGE` (1); 0 for a beat without notes or silent.
A beat is *clear* from `CLEAR` on.

**Hold**: the number of beats from a beat (itself included) before the first clear beat more than
one step from its place, a silent beat or its song's end; at most `HOLD_CAP`. Unclear beats (drums,
noise, chromatic runs) never break a hold.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from .state_names import MAJOR, MINOR

PLACES = 12
EVIDENCE_BEATS = 8      # beats of the evidence the track follows
CLARITY_BEATS = 16      # beats of the evidence the clarity is read from
SECTION_BEATS = 32      # a key at a section's scale: evidence and clarity over this many beats
MOVE = 0.002            # a beat's chance of moving one step either way
JUMP = 0.0005           # … and of moving further (spread over the 9 other places)
SHARPNESS = 12.0        # emission log-probabilities: this times the evidence
CLARITY_FLOOR = 0.5     # evidence at clarity 0
CLARITY_RANGE = 0.3     # evidence above the floor at clarity 1
CLEAR = 0.5             # a beat is clear from this clarity on
HOLD_CAP = 64           # beats a hold is counted to

TONICS = ["C", "G", "D", "A", "E", "B", "F♯", "D♭", "A♭", "E♭", "B♭", "F"]          # major key of each place
RELATIVES = ["A", "E", "B", "F♯", "C♯", "G♯", "D♯", "B♭", "F", "C", "G", "D"]       # its relative minor


def place_name(place: int) -> str:
    """'E♭ major / C minor'."""
    return f"{TONICS[place % 12]} major / {RELATIVES[place % 12]} minor"


def steps(a, b) -> np.ndarray:
    """Steps around the circle of fifths between places (0–6)."""
    d = np.abs(np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)) % PLACES
    return np.minimum(d, PLACES - d)


def _unit(v: np.ndarray) -> np.ndarray:
    v = v - v.mean()
    return v / np.linalg.norm(v)


def profiles() -> tuple[np.ndarray, np.ndarray]:
    """(12, 12) each place's major-key profile and (12, 12) its relative minor's, centred and of unit
    length (so a dot product with a centred unit vector is Pearson's correlation)."""
    major = np.array([_unit(np.roll(MAJOR, 7 * j % 12)) for j in range(PLACES)])
    minor = np.array([_unit(np.roll(MINOR, (7 * j - 3) % 12)) for j in range(PLACES)])
    return major, minor


def evidence(pitch_classes: np.ndarray, offsets: np.ndarray, beats: int) -> np.ndarray:
    """(N, 12) each beat's correlation with each place (the better of its major and relative minor),
    on the pitch-class shares averaged over `beats` beats centred on it within its song; 0 where the
    average has no notes."""
    p = np.asarray(pitch_classes, dtype=np.float64)
    major, minor = profiles()
    out = np.zeros((len(p), PLACES))
    for a, b in zip(offsets[:-1], offsets[1:]):
        if b <= a:
            continue
        x = uniform_filter1d(p[a:b], max(1, beats), axis=0, mode="nearest")
        x = x - x.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        x = np.where(norm > 1e-9, x / np.maximum(norm, 1e-12), 0.0)
        out[a:b] = np.maximum(x @ major.T, x @ minor.T)
    return out


def _transitions() -> np.ndarray:
    d = steps(np.arange(PLACES)[:, None], np.arange(PLACES)[None])
    a = np.where(d == 0, 1 - 2 * MOVE - JUMP, np.where(d == 1, MOVE, JUMP / (PLACES - 3)))
    return np.log(a)


def _viterbi(emissions: np.ndarray, log_a: np.ndarray) -> np.ndarray:
    n = len(emissions)
    back = np.zeros((n, PLACES), np.int8)
    score = emissions[0].copy()
    for i in range(1, n):
        m = score[:, None] + log_a
        back[i] = m.argmax(axis=0)
        score = m.max(axis=0) + emissions[i]
    path = np.zeros(n, np.int8)
    path[-1] = score.argmax()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def key_track(pitch_classes: np.ndarray, offsets: np.ndarray, silent: np.ndarray,
              evidence_beats: int = EVIDENCE_BEATS, clarity_beats: int = CLARITY_BEATS
              ) -> tuple[np.ndarray, np.ndarray]:
    """(N,) int8 each beat's place and (N,) float32 its clarity; with `evidence_beats` and
    `clarity_beats` both `SECTION_BEATS`, the key at a section's scale (it changes about a third as
    often, chords averaged out)."""
    p = np.array(pitch_classes, dtype=np.float64)
    quiet = np.asarray(silent, bool)
    p[quiet] = 0.0
    offsets = np.asarray(offsets, dtype=np.int64)
    follow = evidence(p, offsets, evidence_beats)
    log_a = _transitions()
    places = np.zeros(len(p), np.int8)
    for a, b in zip(offsets[:-1], offsets[1:]):
        if b > a:
            places[a:b] = _viterbi(SHARPNESS * follow[a:b], log_a)
    read = evidence(p, offsets, clarity_beats)[np.arange(len(p)), places]
    clarity = np.clip((read - CLARITY_FLOOR) / CLARITY_RANGE, 0.0, 1.0)
    clarity[quiet | (p.sum(axis=1) <= 0)] = 0.0
    return places, clarity.astype(np.float32)


def holds(places: np.ndarray, clarity: np.ndarray, offsets: np.ndarray, silent: np.ndarray,
          cap: int = HOLD_CAP) -> np.ndarray:
    """(N,) int16 beats from each beat (itself included) before a clear beat more than one step from
    its place, a silent beat or its song's end; at most `cap`."""
    n = len(places)
    song = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    quiet = np.asarray(silent, bool)
    breaks = (np.asarray(clarity) >= CLEAR)
    rows = np.arange(n)
    out = np.full(n, cap, np.int16)
    done = np.zeros(n, bool)
    for k in range(1, cap):
        j = rows + k
        inside = j < n
        jj = np.minimum(j, n - 1)
        stop = ~inside | (song[jj] != song) | quiet[jj] | (breaks[jj] & (steps(places[jj], places) > 1))
        new = stop & ~done
        out[new] = k
        done |= stop
        if done.all():
            break
    return out
