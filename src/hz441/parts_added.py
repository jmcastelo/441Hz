"""The lanes of a patchwork (`parts_walk`) beside its first four: when each of them plays, whom it listens to, and its next piece (M58).

**Nobody above it minds.** The first four are planned as if there were no others, and each added lane as if there were none below it: it waits until those above
are known as far as it looks ahead (`waits_for`), goes by a draw of its own (`PartsWalk.by_itself`) and by the songs that it has played itself (`lately`), and no
other lane asks after it. So one more lane leaves all of the walk as it is.

**When** (`opens`), by its role (`lanes.ROLES`). *Company* and a *second* tune may play all the time. An *answer* comes where the tune rests for `PAUSE` beats or
more, and is over when the tune comes back; a solo of the harmony is a tune too. A lane that plays *with* another begins and ends with its pieces, and
rests where that one does for as long. A tune stops anywhere in a bar, so such a piece may start on any beat: on the same one of a bar of its own song.

**What it listens to.** Its chords are judged beside the harmony's, as in the bass and the tune, and its notes (`analysis.note_fit`) beside those of the harmony and,
as much again, of the tune and the added lanes above it, in the mean of those that play. Not the bass: what goes with the harmony goes with it too. With F
that fit, t how well it keeps time with the lane that it plays with (`analysis.in_time`), if any, and a, as in every lane, the agreement of the chords less
what stretching, moving and cutting cost, a piece is worth

    a + 0.25 · F(harmony) + 0.25 · F(the others) + t

**How long.** As long as it fits (`parts_draft`), for the price of the first four. Who plays with another changes twice as often: few songs keep the time of
another for long, and the change is covered by the one that goes on.

**Where nothing fits, nobody plays**: what agrees with the harmony by less than `Lane.least` is left out, as nobody would miss it. First songs that were
heard lately may come back, and a rest counts as so many pieces as would have been played in it: few songs have a trumpet, and those that have one should not
be shut out for the rest of the walk.

How it was tried: New ideas §13.23, and M58 in the development notes. No Qt.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from .analysis.in_time import in_time
from .analysis.note_fit import fits, moved
from .analysis.parts import PLAYS
from .lanes import heard_by
from .parts_choice import ByKey, Extra
from .parts_draft import BAR, RHYTHM, ahead_of, first_piece, places, worths
from .parts_returns import comes_back, due
from .parts_wishes import who_is_missing

if TYPE_CHECKING:
    from .parts_walk import PartPiece, PartsWalk

PAUSE = 3                   # beats that the tune rests, for somebody to answer
INSIDE = 0.5                # how long the pieces of who plays with another are, beside those of the others


# --- when ------------------------------------------------------------------------------------------


def last_beat(walk: PartsWalk) -> float:
    """The beat up to which the walk goes, as far as that is known."""
    return walk.limit if walk.limit is not None else walk.ends["rest"] if walk._closing else math.inf


def waits_for(walk: PartsWalk, lane: str) -> str | None:
    """Which lane above has to be planned before the next piece of an added one; none if all are known as far as it looks ahead. The first four take
    their turns as they do without it."""
    upto = min(walk.ends[lane] + ahead_of(mean_of(walk, lane)), last_beat(walk))
    behind = [key for key, kind in walk.lanes.items() if not kind.role and walk.ends[key] < upto]
    if behind:
        return walk.least_far(behind)
    above = list(walk.lanes)[:list(walk.lanes).index(lane)]
    first = next((key for key in above if walk.lanes[key].role and walk.ends[key] < upto), None)
    return None if first is None else waits_for(walk, first) or first


def mean_of(walk: PartsWalk, lane: str) -> float:
    """How many beats its pieces are to last on average."""
    return max(BAR, walk._mean(lane, walk.ends[lane]) * (INSIDE if walk.lanes[lane].partner else 1))


def opens(walk: PartsWalk, lane: str, until: int) -> tuple[int, int]:
    """For how many beats a lane has to rest from where it is planned to, and for how many it may play then; up to the beat `until`, as far as those above
    are known. What begins just before that is looked at again from there."""
    t, kind = walk.ends[lane], walk.lanes[lane]
    beats = until - t
    if kind.role == "answer":
        free = ~_sings(walk, t, beats)
        found = iter(_runs(free))
    elif kind.partner:
        plays, piece = _sounds(walk, kind.partner, t, beats), _pieces(walk, kind.partner, t, beats)
        for a, b in _runs(~plays):
            plays[a:b] = b - a < PAUSE                          # (it goes on through a breath)
        cuts = [0, *(np.flatnonzero(np.diff(piece)) + 1).tolist(), beats]
        found = ((a + i, a + j) for a, b in zip(cuts, cuts[1:]) for i, j in _runs(plays[a:b]))
    else:
        return 0, beats
    start, end = next(((a, b) for a, b in found if b - a >= PAUSE or 0 < a < b == beats), (beats, beats))
    return start, end - start


def _runs(there: np.ndarray) -> list[tuple[int, int]]:
    """From where to where it is so without a gap."""
    edges = np.flatnonzero(np.diff(np.r_[False, there, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _over(pieces: Iterable[PartPiece], lane: str, t: int, beats: int) -> Iterator[tuple[PartPiece, slice, slice]]:
    """The pieces of a lane in the `beats` from the walk's beat t: each with the beats of these in which it is, and its rows there."""
    for p in pieces:
        a, b = max(p.on, t), min(p.on + p.beats, t + beats)
        if p.lane == lane and b > a:
            yield p, slice(a - t, b - t), slice(p.row + a - p.on, p.row + b - p.on)


def _sounds(walk: PartsWalk, lane: str, t: int, beats: int) -> np.ndarray:
    """(beats,) whether a lane is heard in each."""
    out = np.zeros(beats, bool)
    for p, at, rows in _over(walk._late, lane, t, beats):
        out[at] = walk.material.level[p.source][rows] > PLAYS
    return out


def _sings(walk: PartsWalk, t: int, beats: int) -> np.ndarray:
    """(beats,) whether somebody has the tune in each: in its lane, or in that of the harmony."""
    return _sounds(walk, "voice", t, beats) | np.array([walk.guide.solo(t + k) for k in range(beats)], bool)


def _pieces(walk: PartsWalk, lane: str, t: int, beats: int) -> np.ndarray:
    """(beats,) on which beat of the walk the piece of a lane starts that is there; −1: none."""
    out = np.full(beats, -1)
    for p, at, _ in _over(walk._late, lane, t, beats):
        out[at] = p.on
    return out


def lately(walk: PartsWalk, lane: str, recent: int, t: int) -> list[int]:
    """The songs (`name`) that an added lane has played in the time of its last `recent` pieces before the walk's beat t. In time, as it may rest for long:
    else an instrument that few songs have would rest for ever."""
    m, since, found = walk.material, t - recent * mean_of(walk, lane), []
    for p in reversed(walk.laid):
        if p.lane == lane:
            if p.on + p.beats <= since:
                break
            found.append(int(m.name[m.song[p.row]]))
    return found


# --- what it listens to -------------------------------------------------------------------------------


def hears(walk: PartsWalk, lane: str, t: int, beats: int, pieces: Iterable[PartPiece], everybody: bool = False) -> ByKey | None:
    """How well the notes of a piece for a lane fit those of the lanes that it hears beside the harmony, in the `beats` from the walk's beat t, in the mean
    over the beats of each; none if they have none there. `everybody`: those below it too, which are there already."""
    m, pieces, played = walk.material, list(pieces), []
    for other in heard_by(walk.lanes, lane, everybody):
        notes = np.zeros(beats, np.int64)
        for p, at, rows in _over(pieces, other, t, beats):
            notes[at] = moved(m.sounding_notes(p.source)[rows], p.up)
        if notes.any():
            played.append((int(np.count_nonzero(notes)), notes))
    if not played:
        return None

    def fit(source: str, rows: np.ndarray, up: int) -> np.ndarray:
        if source not in m.notes:
            return np.zeros(len(rows), np.float32)
        return sum(count * fits(m.notes[source], rows, notes, np.zeros(1, int), beats, up) for count, notes in played) / sum(count for count, _ in played)
    return fit


def struck(walk: PartsWalk, lane: str, t: int, beats: int, pieces: Iterable[PartPiece]) -> np.ndarray | None:
    """(beats,) where the lane that this one plays with starts its notes (`in_time.strikes`); none if it plays with nobody."""
    if not (partner := walk.lanes[lane].partner):
        return None
    out = np.zeros(beats, np.uint16)
    for p, at, rows in _over(pieces, partner, t, beats):
        if p.source in walk.material.strikes:
            out[at] = walk.material.strikes[p.source][rows]
    return out


def keeps_time(walk: PartsWalk, lane: str, t: int, beats: int, pieces: Iterable[PartPiece]) -> Extra | None:
    """What it is worth to a piece to start its notes with the lane that it plays with."""
    other = struck(walk, lane, t, beats, pieces)
    if other is None or not other.any():
        return None
    known = walk.material.strikes
    return lambda source, rows: RHYTHM * in_time(known[source], rows, other, [beats])[:, 0] if source in known else np.zeros(len(rows), np.float32)


# --- its next piece -----------------------------------------------------------------------------------


def join(walk: PartsWalk, lane: str) -> list[PartPiece]:
    """The next piece of an added lane, once those above it are known; none if it rests."""
    t, kind, guide = walk.ends[lane], walk.lanes[lane], walk.guide
    until = int(min(t + ahead_of(mean_of(walk, lane)), last_beat(walk)))
    if until <= t:
        walk.ended = True
        return []
    (silent, room), was = opens(walk, lane, until), due(walk, lane)
    players = guide.players(lane, t)
    if silent:
        walk._rest(lane, silent)
        return []
    beats = guide.left(lane, min(room, was.beats) if was else room)
    if players == () or (was is not None and was.piece is None and players == guide.players(lane, was.first)):
        walk._rest(lane, beats)
        return []
    with walk.by_itself(lane):
        if was is None:
            beats, rests = _how_long(walk, lane, beats)
            if rests:
                if players:
                    guide.not_there(lane, t, who_is_missing(players, kind, True), there=True)
                walk._rest(lane, beats)
                return []
        meanwhile = walk._meanwhile(walk._late, lane, t, beats)
        found = comes_back(walk, lane, was, beats, meanwhile) if was else None
        found = found or walk.best(lane, beats, meanwhile)
        if found is None:
            walk._rest(lane, beats)
            return []
        return [walk._take(lane, found, beats)]


def _how_long(walk: PartsWalk, lane: str, room: int) -> tuple[int, bool]:
    """How many beats the next piece lasts, `room` at the most; or, if nothing fits from here on, how many pass before something does."""
    kind, t, usual = walk.lanes[lane], walk.ends[lane], int(walk.lanes[lane].long * walk.unit)
    if not kind.notes or not walk.options.mix_fit:
        return min(room, walk.guide.room(lane, usual)), False
    at, price, other = places(room, t % BAR), walk.price.of(mean_of(walk, lane)), struck(walk, lane, t, room, walk._late)
    later = [at[-1]]
    for players in dict.fromkeys((walk.guide.players(lane, t) or None, None)):      # those who are asked for; if none of them fits, all others
        for recent in walk.recents(players):                                        # and if no song does, those heard lately
            worth = worths(walk, lane, at, players, other, recent)
            if (beats := first_piece(worth, at, price)) is not None:
                return beats, False
            later += [k for k, row in zip(at, worth) if np.isfinite(row).any()]
    return min(later), True
