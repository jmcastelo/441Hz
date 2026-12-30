"""How loud a song is from place to place, and which of its lanes rest there (M57).

A song gets softer in two ways: somebody falls silent, or those who play play softer. A walk that is like it is told both apart, so the loudness of a
place is that of the lanes that play there, beside what these are in the whole song:

    L = 10 · log₁₀( Σ Pₗ / Σ Uₗ )

with Pₗ the mean power of the lane l in the place, Uₗ its mean power where it plays in the song, and the sums over the lanes that play there. No Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .analysis.parts import PLAYS
from .parts import PARTS

if TYPE_CHECKING:
    from .parts_walk import Material

RESTS = 0.35                # a lane that plays in less of a place's beats rests,
SOFT = 14.0                 # or if it is so many dB softer than it usually is


class SongLevel:
    def __init__(self, m: Material, row: int, end: int):
        """Of the song's beats from `row` to `end`."""
        self.m = m
        found = {lane: 10 ** (level[level > PLAYS] / 10) for lane in PARTS for level in [m.level[lane][row:end]]}
        self.usual = {lane: float(power.mean()) for lane, power in found.items() if len(power)}        # the mean power of each lane that ever plays

    def rests(self, lane: str, row: int, beats: int) -> bool:
        level = self.m.level[lane][row:row + beats]
        level = level[level > PLAYS]
        if lane not in self.usual or len(level) < RESTS * beats:
            return True
        # (the quiet guitar of a verse is not silent because the chorus is that loud; nor are strings that are soft all along)
        return float(np.mean(10 ** (level / 10))) < min(self.usual[lane], 10 ** (self.m.usual_db[lane] / 10)) * 10 ** (-SOFT / 10)

    def db(self, row: int, beats: int) -> float | None:
        """L; None where nobody plays."""
        on = [lane for lane in PARTS if not self.rests(lane, row, beats)]
        if not on:
            return None
        here = sum(float(np.mean(10 ** (self.m.level[lane][row:row + beats] / 10))) for lane in on)
        return 10 * float(np.log10(here / sum(self.usual[lane] for lane in on)))
