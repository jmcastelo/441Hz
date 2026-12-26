"""Where a jump cuts a singer off (M52): the voice at the edges of a space's beats, for the walks (`walk.py`, *Singers finish*).

A jump leaves a song after one beat and lands on another. It cuts a singer off if the voice sounds on both sides of the place
where a song is left, or of the place where the next one is entered. For every beat r of the songs that have been separated:

- the **cut** ℓ(r): the quieter of the voice's mean levels in the `SIDE` seconds before the beat starts and in those after, in
  dB beside the song. The first beat of a song cuts nobody off, and so does leaving after its last;
- the share of its next `AHEAD` beats, within the song, that are **sung**: the voice over them is above `parts.PLAYS`. That
  is who leads (`analysis.lead`) in 99 % of the beats, for a fraction of the work.

A jump from beat a to beat c costs, from 0 to 1,

    ½ [ k(ℓ(a + 1)) + max( k(ℓ(c)), β (1 − sung(c)) ) ]

where k grows from 0 at `CUT_FROM` to 1 at `CUT_WHOLE`. Without its second part, a landing where nobody is about to sing, the
surest way to interrupt no singer would be to go where nobody sings: walks were then 13 % sung instead of 41 % (New ideas
§13.19.1). β depends on how long the pieces are (`unsung`), so that a walk has about as much singing with the cost as without. In
pieces of a single beat no phrase has room: whatever β, either singers are cut off or hardly anybody sings, and 1 keeps most of
the singing.
Of songs that are not separated nothing is known: they are left freely, and a landing there costs what one without singing does.
No Qt.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..parts import PARTS
from .parts import FLOOR, PLAYS, STEP, over_beats, relative_db, song_power

SIDE = 0.2                      # s on each side of a place where a song is cut
AHEAD = 8                       # beats after a landing that are asked for singing
CUT_FROM, CUT_WHOLE = -30.0, -15.0    # dB beside the song: a cut costs nothing below the first, the most above the second
HEARD = -25.0                   # dB beside the song: from here on, a cut is said to interrupt the singer
UNSUNG = ((0.5, 1.0), (2.0, 0.3), (4.0, 0.2))   # s of a piece → what a landing without singing costs; between, by the logarithm
VOICE = PARTS.index("voice")


class Singers(NamedTuple):
    """The voice in a space's beats (rows as the space's)."""
    cut: np.ndarray             # (beats + 1,) dB: leaving after row q cuts at `cut[q + 1]`, landing on row c at `cut[c]`
    sung: np.ndarray            # (beats,) 0–1: the share of the next beats that are sung
    known: np.ndarray           # (beats,) whether the beat's song has been separated


def cuts(levels: np.ndarray, times: np.ndarray) -> np.ndarray:
    """(beats,) ℓ of a song's beats, in dB beside the song, from its parts' `levels` (`PartsStore.levels`)."""
    edges = STEP * np.arange(levels.shape[1] + 1)
    total = np.concatenate([[0.0], np.cumsum(levels[VOICE].astype(np.float64)) * STEP])
    before, at, after = (np.interp(np.asarray(times, np.float64) + x, edges, total) for x in (-SIDE, 0.0, SIDE))
    out = relative_db(np.minimum(at - before, after - at) / SIDE, song_power(levels))
    out[:1] = FLOOR
    return out


def sung_ahead(levels: np.ndarray, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(beats,) the share of the next `AHEAD` beats, each beat the first of its own, in which the voice sounds."""
    on = over_beats(levels, times, durations)[VOICE] > PLAYS
    total, i = np.concatenate([[0], np.cumsum(on)]), np.arange(len(on))
    end = np.minimum(i + AHEAD, len(on))
    return ((total[end] - total[i]) / np.maximum(end - i, 1)).astype(np.float32)


def read_singers(parts, emb) -> Singers | None:
    """The voice in the beats of a space's songs (`emb`), from the store of their `parts`; None if none of them is separated."""
    n, there = int(emb.offsets[-1]), parts.ids()
    cut, sung, known = np.full(n + 1, FLOOR, np.float32), np.zeros(n, np.float32), np.zeros(n, bool)
    for i, t in enumerate(emb.track_ids):
        rows = slice(int(emb.offsets[i]), int(emb.offsets[i + 1]))
        if int(t) not in there:
            continue
        try:
            levels = parts.levels(int(t))
        except (OSError, ValueError):       # damaged, or removed meanwhile: as a song that is not separated
            continue
        cut[rows] = cuts(levels, emb.times[rows])
        sung[rows] = sung_ahead(levels, emb.times[rows], emb.durations[rows])
        known[rows] = True
    return Singers(cut, sung, known) if known.any() else None


def amount(level: np.ndarray) -> np.ndarray:
    """0–1: how much of a singer is cut off by a jump at a place of this ℓ."""
    return np.clip((np.asarray(level, np.float32) - CUT_FROM) / (CUT_WHOLE - CUT_FROM), 0.0, 1.0)


def unsung(piece: float) -> float:
    """β: what a landing where nobody is about to sing costs in a walk whose pieces last `piece` seconds."""
    lengths, costs = zip(*UNSUNG)
    return float(np.interp(np.log(piece), np.log(lengths), costs))


def cost(singers: Singers, q: int, c: np.ndarray, beta: float) -> np.ndarray:
    """0–1 for each landing c of a jump after row q."""
    land = np.maximum(amount(singers.cut[c]), beta * (1.0 - singers.sung[c]))
    return 0.5 * (float(amount(singers.cut[q + 1])) + land)


def interrupts(singers: Singers, q: int, c: int) -> tuple[bool | None, bool | None]:
    """Whether a jump from row q to row c cuts a singer off in the song it leaves, and in the one it enters; None where that song
    has not been separated."""
    return (bool(singers.cut[q + 1] > HEARD) if singers.known[q] else None,
            bool(singers.cut[c] > HEARD) if singers.known[c] else None)
