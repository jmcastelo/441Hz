"""Question and answer (M51): two sides of a band that take turns, one louder where the other falls silent, found from the levels
of its parts and instruments alone.

- The **level** of a side is that of its parts together (their powers added), in dB beside the song's loudness, not under
  `parts.PLAYS`, and smoothed over `SOFT` beats, or a breath would count as an answer.
- **Taking turns**, round each beat: minus the correlation of the two levels in a window of `WINDOW` beats, 1 where one goes up
  exactly as the other goes down; 0 where either of them hardly moves (a standard deviation under `MOVES` dB). Over `TURNS`
  they are said to take turns, and the share of the beats at which they do is the song's statistic *Turns*.
- The **sides** are searched for (`propose`): of every two parts that are often heard, the drums left out as they play nearly all
  the time, those that take turns most (the two loudest, if none do); then any other part joins the side that gains most by it, as
  long as one does. Or they are given, by hand.
- They are **drawn** as the streams of the river are (`analysis.river`), one side up from a line and the other down (`facing`),
  bright where they take turns and dim elsewhere (`brightness`).

No Qt.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from ..parts.pair import LEFT
from ..progress import Progress, report
from .parts import PLAYS, song_levels
from .river import ORDER, full_width, widths

WINDOW = 48                     # beats round each one in which the levels are compared
SOFT = 0.7                      # beats: the standard deviation of the smoothing
MOVES = 4.0                     # dB: a side whose level has a smaller standard deviation in the window does not answer
TURNS = 0.6                     # from there on they take turns
CLEAR = 0.1                     # of the song: with less, there are no clear turns (of sides shifted in time at random, 5 % have more)
HEARD, OFTEN = -20.0, 0.05      # a part is of a side if it is this loud (dB) in more than this share of the beats
GAIN = 1.02, 0.002              # a part joins a side if the score grows by this factor, and by this much more
DIM = 0.28                      # the brightness where they do not take turns, 1 where they do …
DAWN = 0.25, 0.6                # … and between these it grows …
SLOW = 4.0                      # … once averaged over so many beats (a standard deviation)


@dataclass(frozen=True)
class Sides:
    """Who is on each side of the line, each in the order of the river: from the line outwards."""
    above: tuple[str, ...] = ()
    below: tuple[str, ...] = ()

    @classmethod
    def of(cls, above: Iterable[str], below: Iterable[str]) -> Sides:
        return cls(*(tuple(sorted(side, key=ORDER.index)) for side in (above, below)))

    def within(self, names: Iterable[str]) -> Sides:
        """Those of them that are among these."""
        names = set(names)
        return Sides(*(tuple(name for name in side if name in names) for side in (self.above, self.below)))

    @property
    def streams(self) -> list[str]:
        """Everybody, from the foot of the picture up."""
        return [*self.below[::-1], *self.above]


@dataclass(frozen=True)
class Talk:
    """The two sides of a song, and how much they take turns round each beat (−1…1)."""
    sides: Sides
    turns: np.ndarray

    @property
    def share(self) -> float:
        """The share of the song in which they do."""
        return float((self.turns > TURNS).mean()) if len(self.turns) else 0.0

    @property
    def clear(self) -> bool:
        return self.share >= CLEAR


def side_level(level: Mapping[str, np.ndarray], names: Iterable[str]) -> np.ndarray:
    """(beats,) dB: how loud these parts are together. `level`: each one's, in dB beside the song."""
    n = len(next(iter(level.values())))
    power = sum((10 ** (np.nan_to_num(level[name], nan=-np.inf) / 10) for name in names), np.zeros(n))
    return gaussian_filter1d(np.maximum(10 * np.log10(np.maximum(power, 1e-12)), PLAYS), SOFT, mode="nearest")


def taking_turns(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(…, beats) how much two levels take turns round each beat, −1…1."""
    def mean(x: np.ndarray) -> np.ndarray:
        return uniform_filter1d(x, WINDOW, axis=-1, mode="nearest")

    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    ma, mb = mean(a), mean(b)
    sa, sb = np.sqrt(np.maximum(mean(a * a) - ma ** 2, 0)), np.sqrt(np.maximum(mean(b * b) - mb ** 2, 0))
    move = (sa > MOVES) & (sb > MOVES)
    return np.where(move, -(mean(a * b) - ma * mb) / np.where(move, sa * sb, 1), 0.0)


def score(turns: np.ndarray) -> np.ndarray:
    """How much two sides talk over the whole song: 1 if they alternate exactly all the time, 0 if they never do by half."""
    return np.maximum(2 * turns - 1, 0).mean(axis=-1)


def speakers(level: Mapping[str, np.ndarray]) -> list[str]:
    """The parts that may be on a side by themselves, from the foot of the river up."""
    return [name for name in ORDER if name in level and name != "drums" and not (name == "rest" and LEFT in level)
            and (np.nan_to_num(level[name], nan=-np.inf) > HEARD).mean() > OFTEN]


def propose(level: Mapping[str, np.ndarray]) -> Sides | None:
    """The two sides that talk most, or the two loudest parts if none do: above, the one with the part nearest the top of the
    river (the voice, if it is on one). None if fewer than two parts are often heard, or the song is shorter than two windows."""
    names = speakers(level)
    if len(names) < 2 or len(level[names[0]]) < 2 * WINDOW:
        return None
    alone = {name: side_level(level, [name]) for name in names}
    pairs = list(combinations(names, 2))
    found = score(taking_turns(np.stack([alone[a] for a, _ in pairs]), np.stack([alone[b] for _, b in pairs])))
    best, sides = float(found.max()), [[name] for name in pairs[int(found.argmax())]]
    if best <= 0:
        sides = [[name] for name in sorted(names, key=lambda name: np.nanmean(10 ** (level[name] / 10)))[-2:]]
    while others := [(name, k) for name in names if not any(name in side for side in sides) for k in (0, 1)]:
        now = [side_level(level, side) for side in sides]
        joined = np.stack([side_level(level, [*sides[k], name]) for name, k in others])
        found = score(taking_turns(joined, np.stack([now[1 - k] for _, k in others])))
        if found.max() < best * GAIN[0] + GAIN[1]:
            break
        best, (name, k) = float(found.max()), others[int(found.argmax())]
        sides[k].append(name)
    return Sides.of(*sorted(sides, key=lambda side: max(map(ORDER.index, side)), reverse=True))


def talk(level: Mapping[str, np.ndarray], sides: Sides | None = None) -> Talk | None:
    """The two sides of a song, those given or those proposed, and their turns; None where there is nobody (`why_nobody`)."""
    sides = sides.within(level) if sides is not None else propose(level)
    if sides is None or not sides.streams:
        return None
    return Talk(sides, taking_turns(side_level(level, sides.above), side_level(level, sides.below)))


def why_nobody(level: Mapping[str, np.ndarray], sides: Sides | None = None) -> str:
    """Why `talk` finds nobody."""
    if sides is not None:
        return "Nobody is on either side"
    return ("Hardly more than one part plays, so nobody answers" if len(speakers(level)) < 2 else
            "The song is too short to tell who answers whom")


def turns_of_songs(store, emb, track_ids: Iterable[int], progress: Progress | None = None) -> dict[int, float]:
    """The statistic *Turns* of those of these songs of a space that are separated: 0 where there is nobody to answer."""
    out, todo = {}, sorted(store.ids().intersection(int(t) for t in track_ids))
    for i, tid in enumerate(todo):
        report(progress, "Turns", i, len(todo))
        rows = emb.rows(tid)
        try:
            found = talk(dict(zip(*song_levels(store, tid, emb.times[rows], emb.durations[rows]))))
        except (OSError, ValueError):           # removed meanwhile, or damaged
            continue
        out[tid] = found.share if found is not None else 0.0
    return out


# --- the picture ---------------------------------------------------------------------------------


def side_widths(level: Mapping[str, np.ndarray], sides: Sides) -> np.ndarray:
    """(beats, streams) how wide each of `sides.streams` is, as in the river."""
    return np.stack([widths(level[name]) for name in sides.streams], axis=1)


def brightness(turns: np.ndarray) -> np.ndarray:
    """(beats,) from `DIM` to 1: how bright the sides are round each beat."""
    low, high = DAWN
    return DIM + (1 - DIM) * np.clip((gaussian_filter1d(turns, SLOW, mode="nearest") - low) / (high - low), 0, 1)


def full_side(width: np.ndarray, below: int) -> float:
    """The width that fills the height of a side, the same for both: that of the wider one. The first `below` streams are under
    the line."""
    return max(full_width(width[:, :below]), full_width(width[:, below:]))


def facing(width: np.ndarray, below: int, full: float) -> np.ndarray:
    """(streams + 1, moments) the edges of the streams from the foot up, in 0–1 of the height, the line at one half."""
    edges = np.concatenate([np.zeros((len(width), 1)), np.cumsum(width, axis=1)], axis=1)
    return (0.5 + np.clip((edges - edges[:, [below]]) / (2 * full), -0.5, 0.5)).T
