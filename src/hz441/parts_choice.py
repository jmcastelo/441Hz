"""What a walk that mixes parts chooses among, and what adds to the value of a piece: what `parts_walk` and `parts_returns` have in common. No Qt."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import reduce
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from .parts_walk import Material

KEY_COST = 0.015            # what each semitone that a piece is moved takes from its value


class Offer(NamedTuple):
    """The pieces a lane could play of one source."""
    source: str
    rows: np.ndarray                    # their first beats
    beat: np.ndarray                    # their mean beats (s)

    def only(self, which: np.ndarray) -> Offer:
        return Offer(self.source, self.rows[which], self.beat[which])

    def within(self, m: Material, before: int, beats: int) -> Offer:
        """Those for which the `beats` from `before` beats before them lie within their song."""
        a, song = self.rows - before, m.song[self.rows]
        return self.only((a >= m.offsets[song]) & (a + beats <= m.offsets[song + 1]))


class Choice(NamedTuple):
    row: int
    up: int                             # semitones
    agreement: float
    value: float
    source: str
    of: int = -1                        # a section that comes back: the walk's beat that comes again with it; −1: none
    like: float = math.nan              # and how much alike the notes are to those of then, 0–1; NaN: not known, or it has none (the drums)


Extra = Callable[[str, np.ndarray], np.ndarray]     # (source, rows): what is added to the value of a source's pieces from these rows
ByKey = Callable[[str, np.ndarray, int], np.ndarray]        # the same, if they are moved up by some semitones


def together(*costs: Extra | None) -> Extra | None:
    known = [cost for cost in costs if cost is not None]
    return (lambda source, rows: reduce(np.add, [cost(source, rows) for cost in known])) if known else None


def times(share: float, cost: Extra) -> Extra:
    return lambda source, rows: share * cost(source, rows)


def both(a: ByKey | None, b: ByKey | None) -> ByKey | None:
    """What two say of the same pieces, moved by some semitones, added up."""
    return (lambda source, rows, up: a(source, rows, up) + b(source, rows, up)) if a and b else a or b


def turned(chances: np.ndarray, up: int) -> np.ndarray:
    """Chances of chords, moved up by `up` semitones."""
    return np.concatenate([np.roll(chances[:, :12], up, 1), np.roll(chances[:, 12:24], up, 1), chances[:, 24:]], 1)
