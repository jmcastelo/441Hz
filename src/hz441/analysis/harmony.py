"""The chords of a separated song (M44), beat by beat, from the notes of its rest, its voice and its bass.

(`analysis.chords` is another thing: the bands that join repeats in a portrait.)

Each of the three parts gives the shares of the twelve pitch classes at a beat, square-rooted (`VOICES`: which octaves of
each count): 36 numbers x_b. Counted from a root r instead of from C they are ρ_r(x_b), and a chord with that root scores

    s_b(r, q) = w_q · ρ_r(x_b) + β_q ,      q = major or minor,

with the same weights for the twelve roots: a chord known in one key is known in all. That no chord sounds has a score of
its own, from how strong the notes are beside the song's. The softmax of the scores gives the chances p_b of the 25
**chords**: 0–11 major on C, C♯ …, 12–23 minor, `NONE` = 24.

The weights are a logistic regression fitted once to 22 songs of the Beatles and Queen whose chords are published (New
ideas §13.9), in which a minor chord, four times rarer, counts double.

One beat says little, and a chord mostly outlasts it: the song's chords are the likeliest path through the beats when a
chord stays from one to the next with the chance `STAY` (Viterbi), and how sure each is, its chance given all the beats
under the same model (forward–backward).

Sevenths and sixths are read as the triad they are built on; diminished, augmented and suspended chords take the nearest
name. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..features.pitch import MIDI_LOW, NOTE_NAMES

VOICES = {"rest": (24, 96), "voice": (24, 96), "bass": (24, 60)}     # MIDI, from and up to (not included)
N_CHORDS, NONE = 25, 24
FLOOR = 0.05                # of a part's level: how much is added to a beat's total, so that a faint one has small shares
STAY = 0.2                  # small, as the notes of one beat already say much: 4.2 beats a chord, 4.1 in the published ones
SILENT = 1e-3               # of the song's level: with fewer notes there is no chord, whatever the scores
# From the root up in semitones: the root, the third (4 major, 3 minor) and the fifth (7) stand out.
MAJOR = np.array([
     4.7, -1.7,  0.4, -2.8,  3.8, -1.4, -1.5,  3.6, -1.6, -1.6,  0.1, -0.8,   # rest
     0.9, -0.8,  0.3, -0.9,  1.6, -0.6, -0.5,  1.5, -0.8, -0.2, -0.1,  0.2,   # voice
     1.7,  0.0, -0.4, -0.2,  0.4, -0.6, -0.1,  0.5, -0.7,  0.0, -0.3,  0.4,   # bass
])
MINOR = np.array([
     4.1, -2.7,  0.0,  3.5, -3.0, -0.2, -2.2,  2.8, -2.5, -1.1,  0.6, -1.3,   # rest
     1.4, -1.3,  0.1,  1.4, -1.2, -0.2, -0.3,  1.2, -1.5, -0.6,  0.1, -0.8,   # voice
     1.6, -0.5, -0.4,  0.9, -1.9, -0.5,  0.4,  0.6, -0.7, -0.9,  0.6,  0.6,   # bass
])
BIAS = np.array([-1.68, -1.12])           # of a major and a minor chord
NONE_WEIGHTS = np.array([2.80, -4.75])    # a constant, and the strength of the notes


def pitch_shares(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 3, 12): each part's square-rooted shares of the pitch classes at each beat, from its notes, (n, 84)."""
    out = []
    for part, (low, high) in VOICES.items():
        v = np.asarray(notes[part], np.float64)[:, low - MIDI_LOW:high - MIDI_LOW]
        v = v.reshape(len(v), (high - low) // 12, 12).sum(axis=1)       # (each range starts at a C)
        total = v.sum(axis=1, keepdims=True)
        level = np.percentile(total, 90) if len(total) else 0.0
        out.append(np.sqrt(v / np.maximum(total + FLOOR * level, 1e-12)))
    return np.stack(out, axis=1)


def strength(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n,): how strong the notes of the three parts are together, over the song's 90th percentile."""
    total = sum(np.asarray(notes[part], np.float64).sum(axis=1) for part in VOICES)
    level = np.percentile(total, 90) if len(total) else 0.0
    return total / level if level > 0 else np.zeros(len(total))


def from_roots(shares: np.ndarray) -> np.ndarray:
    """(n, 12, 36): `pitch_shares` counted from each of the twelve roots."""
    turned = np.stack([np.roll(shares, -r, axis=2) for r in range(12)], axis=1)
    return turned.reshape(len(shares), 12, 12 * len(VOICES))


def none_clues(strong: np.ndarray) -> np.ndarray:
    return np.stack([np.ones(len(strong)), np.sqrt(np.minimum(strong, 2.25))], axis=1)


def chances(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 25) the log chance of every chord at each beat, taken by itself."""
    x, strong = from_roots(pitch_shares(notes)), strength(notes)
    s = np.concatenate([x @ MAJOR + BIAS[0], x @ MINOR + BIAS[1], (none_clues(strong) @ NONE_WEIGHTS)[:, None]], axis=1)
    s[strong < SILENT, :NONE] = -50.0
    s -= s.max(axis=1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


@njit(cache=True)
def _path(logp: np.ndarray, stay: float) -> np.ndarray:
    """The likeliest path (Viterbi): from any chord to any other with the same chance."""
    n, k = logp.shape
    keep, change = np.log(stay), np.log((1 - stay) / (k - 1))
    best, back = logp[0].copy(), np.zeros((n, k), np.int64)
    for t in range(1, n):
        top = best.argmax()
        moved = best[top] + change                  # read before `best` is written over
        for c in range(k):
            stayed = best[c] + keep
            back[t, c] = c if stayed >= moved else top
            best[c] = max(stayed, moved) + logp[t, c]
    path = np.zeros(n, np.int64)
    path[-1] = best.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


@njit(cache=True)
def _posterior(p: np.ndarray, stay: float) -> np.ndarray:
    """The chance of each chord at each beat given all the beats (forward–backward)."""
    n, k = p.shape
    change = (1 - stay) / (k - 1)
    ahead, behind = np.empty((n, k)), np.ones((n, k))
    ahead[0] = p[0] / p[0].sum()
    for t in range(1, n):
        a = (change + (stay - change) * ahead[t - 1]) * p[t]          # (ahead[t − 1] adds up to 1)
        ahead[t] = a / a.sum()
    for t in range(n - 2, -1, -1):
        q = p[t + 1] * behind[t + 1]
        b = change * q.sum() + (stay - change) * q
        behind[t] = b / b.sum()
    out = ahead * behind
    for t in range(n):
        out[t] /= out[t].sum()
    return out


@dataclass(frozen=True)
class Chords:
    """A song's chords: at each beat, which (`NONE` for none), and the chance of every one, given the whole song."""
    chord: np.ndarray       # (n,)
    chances: np.ndarray     # (n, 25)

    @property
    def sure(self) -> np.ndarray:
        """(n,) the chance of the chord named."""
        return np.take_along_axis(self.chances, self.chord[:, None], axis=1)[:, 0]


def chords(notes: dict[str, np.ndarray]) -> Chords:
    """The chords from {part: (n, 84) notes} of the rest, the voice and the bass (`features.part_notes`)."""
    logp = chances(notes)
    if not len(logp):
        return Chords(np.zeros(0, np.int64), np.zeros((0, N_CHORDS)))
    return Chords(_path(logp, STAY), _posterior(np.exp(logp), STAY))


def chord_name(chord: int, short: bool = False) -> str:
    """"A minor", "E♭ major", "no chord"; `short`: "Am", "E♭", "–"."""
    if chord == NONE:
        return "–" if short else "no chord"
    root, minor = NOTE_NAMES[chord % 12], chord >= 12
    if short:
        return root + ("m" if minor else "")
    return f"{root} {'minor' if minor else 'major'}"
