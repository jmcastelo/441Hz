"""Where a patchwork (`parts_walk`) starts if it may start anywhere: where what is wished for its beginning (`parts_wishes`) is met best (M57).

A walk starts with a song played whole. The more is wished, the more it is worth to look for a good one. A place where the harmony could play for as
long as it does at first is worth, moved up by r semitones,

    2f · c + k − t − l − 0.2 · n − 0.015 · |r|

with f how much the wishes count (`Wishes.follow`), c the share of the chords asked for that it has, k what it is worth to lie in the key asked for,
t what its tempo costs, l what it costs in the mean of the lanes to be as busy and as loud as it is, all as for any piece of the walk; and n the
number of lanes that should play there and do not. It is moved only if chords or a key are asked for, by no more than any piece. One of the best
songs is taken, by the walk's own draw. Where nothing is wished, any place is as good as another in which all four play. No Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .parts_choice import KEY_COST, together, turned
from .wished_chords import on_them

if TYPE_CHECKING:
    from .parts_walk import PartsWalk

SILENT = 0.2                # what it costs that a lane which should play does not


def best_start(walk: PartsWalk, beats: int) -> tuple[int, int] | None:
    """The beat (a row) from which a walk that has not begun yet should start, and by how many semitones it is moved up, if the harmony plays for so
    many beats at first; None if its songs have no place for that."""
    m, guide = walk.material, walk.guide
    n = guide.room("rest", beats)
    rows = m.windows(n)[0]
    rows = np.random.default_rng(walk.options.seed).permutation(rows[walk.pool[m.song[rows]] & walk._able(rows, n, "rest", "rest")])      # (equals: any)
    players = guide.players("rest", 0)
    if players and "rest" not in players and (named := [walk._able(rows, n, "rest", name) for name in players if name in m.level]):
        rows = rows[np.any(named, axis=0)] if np.any(named) else rows
    if not len(rows):
        return None
    in_key, up = _in_the_best_key(walk, rows, n)
    k = walk.one_of(rows, in_key + _worth(walk, rows, n))
    return int(rows[k]), int(up[k])


def _in_the_best_key(walk: PartsWalk, rows: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """What the chords of the places from these beats are worth, if so many are heard, moved to where they fit best; and by how much that is."""
    guide, best, up = walk.guide, np.zeros(len(rows)), np.zeros(len(rows), int)
    asked, key = guide.chords.at(0, n), guide.key(0, n)
    for r in sorted(range(-walk.options.mix_keys, walk.options.mix_keys + 1), key=abs) if asked is not None or key is not None else ():
        value = np.full(len(rows), -KEY_COST * abs(r))
        if asked is not None:
            value += guide.strength * on_them(walk.material.chances, rows, turned(asked, -r))
        if key is not None:
            value += key("rest", rows, r)
        better = value > best if r else np.ones(len(rows), bool)
        best[better], up[better] = value[better], r
    return best, up


def _worth(walk: PartsWalk, rows: np.ndarray, n: int) -> np.ndarray:
    """And what else they are."""
    m, guide, value = walk.material, walk.guide, np.zeros(len(rows))
    bpm = guide.wanted("tempo", "", 0, n) or (60 / walk.options.mix_beat if walk.options.mix_steady and walk.options.mix_beat > 0 else None)
    if bpm is not None:
        value += guide.as_fast_as(bpm, n)("rest", rows)
    asked = {lane: guide.players(lane, 0) for lane, kind in walk.lanes.items() if kind.first}
    playing = [lane for lane, players in asked.items() if players is None or walk.lanes[lane].part in players]
    for lane in playing:
        value -= SILENT * (1 - m.plays(rows, n, walk.lanes[lane].part))
        if costs := together(*guide.costs(lane, 0, n)):
            value += costs(walk.lanes[lane].part, rows) / len(playing)
    return value
