"""How long the next piece of a lane is, if the pieces of a patchwork (`parts_walk`) are as long as they fit (M58).

**The bass and the tune.** A piece agrees with what sounds for a while, and then its chords go elsewhere: the shorter the pieces, the better they agree. So a change has a
price. With w the worth of a piece and n its beats, the best way to cut the time that comes into pieces is the one with the greatest

    Σ (n · w − C)

where C is the price of one change, in beats of full worth. Worked out from the end: with V(t) the most that there is to have from a place t on,
V(t) = max over n of n · w(t, n) − C + V(t + n). That is a *draft*: only the first of its pieces is taken, and the rest is thought over at its end.

**How far ahead.** The draft goes on for `AHEAD` times the length that is asked for, or to where something else is asked for, and ends there with a
cut. A piece can be as long as all of it. More bars than `PLACES` are not cut at each of them but at every second, third …, so that it takes no longer.

**The price** gives the mean length. If the worth falls by b with each beat, w − C / n is greatest at n = √(C / b); in the library pieces last 8 · √C
beats on average, up to `FALLS`. Longer ones are hardly worth less the longer they are, as few songs go together for more than four bars: there a
little more of a price makes them much longer, C² beats. How varied a walk is, and who plays in it, changes that too. So what its pieces were in
truth, beside what the rule gave for them, corrects the rule as the walk goes on (`Price`).

**What it takes.** The worth is known in full only for the `JUDGED` places that agree best, which `agreements` finds for all lengths and keys in one
pass.

**The harmony and the drums** (`best_end`). Nobody in the walk goes before them, so there is nothing that they could fit for a while and then no longer. What
differs is how well others can go on from where they stop. So a piece that is to last n beats on average may end at any bar from n / 2 to 3 n / 2, and ends at the
one after which the best next piece is worth the most. To end where a phrase of its own song ends is worth a little too (`PHRASE`), a section's end more
(`SECTION`), and so it is to the harmony to begin with a phrase (`INTO`). In the drums of real songs only sections can be told.

How it was tried: New ideas §13.23, and M58 in the development notes. No Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from .analysis.in_time import in_time
from .analysis.same_chords import BRIEF
from .parts_choice import KEY_COST, Choice, Offer, turned

if TYPE_CHECKING:
    from .parts_walk import PartsWalk

BAR = 4
AHEAD = 2                   # so many times the length asked for a draft goes ahead, and a piece can last
LEAST_AHEAD = 4 * BAR       # … but no less than this
PLACES = 8                  # where a draft may be cut, at the most
FALLS = 16.0                # beats: for so long the worth of a piece falls with each beat
TRUST = 4                   # pieces: so many count for the rule beside those of the walk
JUDGED = 300                # so many places are judged in full, of each length
PHRASE, SECTION = 0.1, 0.1  # what it is worth to the harmony to end with a phrase of its song, and to it and the drums to end with a section, which is one too
INTO = 0.05                 # … to the harmony to begin with one
RHYTHM = 1.0                # … to a lane that plays with another: to start its notes with that one's
HOLD = 0.1                  # … to end half as long again as the mean, if the last `TRUST` pieces were half as long as it
NOWHERE = -1.0              # the worth of an end after which nothing can come


def price_of(mean: float) -> float:
    """What a change has to cost for pieces of so many beats on average."""
    return (FALLS / 4) * ((mean / FALLS) ** 2 if mean < FALLS else math.sqrt(mean / FALLS))


def mean_at(price: float) -> float:
    """How many beats pieces last on average if a change costs so much."""
    share = price / (FALLS / 4)
    return FALLS * (math.sqrt(share) if share < 1 else share ** 2)


class Price:
    """What a change costs in a walk: `had`, for each piece that had room for more, the beat it starts on and its length beside the rule's."""

    def __init__(self, had: list[tuple[int, float]] | None = None):
        self.had = had or []

    def upto(self, beat: int) -> Price:
        """As it was when the walk got to a beat."""
        return Price([(on, ratio) for on, ratio in self.had if on < beat])

    def of(self, mean: float) -> float:
        """What gives pieces of so many beats on average."""
        known = (TRUST + sum(ratio for _, ratio in self.had)) / (TRUST + len(self.had))
        return price_of(mean / known)

    def told(self, on: int, beats: float, price: float) -> None:
        self.had.append((on, beats / mean_at(price)))


def ahead_of(mean: float) -> int:
    """How many beats a draft goes ahead for pieces of so many on average."""
    return max(LEAST_AHEAD, math.ceil(AHEAD * mean / BAR) * BAR)


def places(room: int, late: int = 0) -> list[int]:
    """The beats at which a draft over so many may be cut, its start and its end among them; the others are bars. `late`: on which beat of a bar it starts."""
    step = math.ceil(room / BAR / PLACES) * BAR
    return [0, *range(-late % BAR or step, room, step), room]


def first_piece(worth: np.ndarray, at: list[int], price: float) -> int | None:
    """The beats of the first piece of the best draft; None if nothing can play from its start. `worth[i, j]`: of the best piece from `at[i]` to `at[j]`,
    −inf if there is none. Where no piece can start, nobody plays to the next place."""
    best, first = np.zeros(len(at)), None
    for i in range(len(at) - 2, -1, -1):
        value = np.full(len(at), -np.inf)
        value[i + 1:] = (np.asarray(at[i + 1:]) - at[i]) * worth[i, i + 1:] - price + best[i + 1:]
        j = int(value.argmax())
        first = j if np.isfinite(value[j]) else None
        best[i] = best[i + 1] if first is None else value[j]
    return None if first is None else at[first] - at[0]


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _agreements(chances, chord, starts, most, sounding, heard, ends, key_cost, out):
    """See `agreements`. `sounding[k]`: the chords that sound, for a piece in the k-th key; `most`: the beats that each start has in its song."""
    for i in range(len(starts)):
        a = starts[i]
        for k in range(len(sounding)):
            # Of either side: the chords that are over (their sum and weight), and the one that lasts (its sum, and for how long).
            x = y = wx = wy = px = py = np.float32(0)
            nx = ny = j = 0
            for b in range(min(most[i], ends[-1])):
                same = np.float32(0)
                for c in range(sounding.shape[2]):
                    same += chances[a + b, c] * sounding[k, b, c]
                if b and heard[b] != heard[b - 1]:
                    x, wx, px, nx = x + px / max(nx, BRIEF), wx + nx / max(nx, BRIEF), np.float32(0), 0
                if b and chord[a + b] != chord[a + b - 1]:
                    y, wy, py, ny = y + py / max(ny, BRIEF), wy + ny / max(ny, BRIEF), np.float32(0), 0
                px, py, nx, ny = px + same, py + same, nx + 1, ny + 1
                if b + 1 == ends[j]:
                    mx, my = max(nx, BRIEF), max(ny, BRIEF)
                    v = min((x + px / mx) / (wx + nx / mx), (y + py / my) / (wy + ny / my)) - key_cost[k]
                    if v > out[i, j]:
                        out[i, j] = v
                    j += 1


def agreements(chances: np.ndarray, chord: np.ndarray, starts: np.ndarray, most: np.ndarray, sounding: np.ndarray, ends: list[int], keys: int) -> np.ndarray:
    """(starts, ends): how well the chords of a piece from each start, of each of these numbers of beats, agree with what sounds, in its best key and less
    what that costs, as `PartsWalk._best_key` has it for one length; −inf where its song (`most` beats of it are left) is over before."""
    out = np.full((len(starts), len(ends)), -np.inf, np.float32)
    moves = range(-keys, keys + 1)
    _agreements(chances, chord, starts, most, np.stack([turned(sounding, -r) for r in moves]).astype(np.float32), sounding.argmax(1), np.asarray(ends),
                np.array([KEY_COST * abs(r) for r in moves], np.float32), out)
    return out


def best_of(offers: list[Offer], value: list[np.ndarray], count: int) -> list[Offer]:
    """Those `count` of these pieces that have the highest value."""
    if sum(map(len, value)) <= count:
        return offers
    least = np.partition(np.concatenate(value), -count)[-count]
    best = [x.only(v >= least) for x, v in zip(offers, value)]
    return [x for x in best if len(x.rows)]


def worths(walk: PartsWalk, lane: str, at: list[int], players: tuple[str, ...] | None, struck: np.ndarray | None = None, recent: int | None = None) -> np.ndarray:
    """(places, places) what the best piece of a lane is worth from each place `at` of a draft to each later one, by these `players` (or by those of the
    options); −inf where there is none. `struck`: where the lane that it plays with, if any, starts its notes (`in_time.strikes`). `recent`: as in
    `PartsWalk.could_play`."""
    m, t, worth, place = walk.material, walk.ends[lane], np.full((len(at), len(at)), -np.inf), np.zeros(len(walk.material.times), np.int64)
    for i, k in enumerate(at[:-1]):
        ends = [end - k for end in at[i + 1:]]
        found = [walk.could_play(lane, t + k, n, players, recent) for n in ends]
        rows = [x.rows for offers in found for x in offers]
        if not rows:
            continue
        on_offer = np.zeros(len(m.times), bool)
        on_offer[np.concatenate(rows)] = True
        starts = np.flatnonzero(on_offer)
        place[starts] = np.arange(len(starts))
        agree = agreements(m.chances, m.chord, starts, m.offsets[m.song[starts] + 1] - starts, walk.sounding[t + k:t + at[-1]], ends, walk.options.mix_keys)
        keeps = {x.source: RHYTHM * in_time(m.strikes[x.source], starts, struck[k:], ends) for offers in found for x in offers
                 if struck is not None and x.source in m.strikes}
        for j, (n, offers) in enumerate(zip(ends, found)):
            if offers:
                first = [agree[place[x.rows], j] + (keeps[x.source][place[x.rows], j] if x.source in keeps else 0) for x in offers]
                worth[i, i + 1 + j] = walk.best_worth(lane, t + k, n, best_of(offers, first, JUDGED))
    return worth


def as_it_fits(walk: PartsWalk, lane: str, room: int, mean: float) -> int | None:
    """How many beats the next piece of the bass or of the tune lasts, `room` at the most, if they are to last `mean` on average; None if nothing can play."""
    t, at, price, asked = walk.ends[lane], places(room), walk.price.of(mean), walk.guide.players(lane, walk.ends[lane])
    for players in dict.fromkeys((asked or None, None)):        # those who are asked for; if none of them can play from here on, all others
        if (beats := first_piece(worths(walk, lane, at, players), at, price)) is not None:
            break
    if beats is not None and room >= ahead_of(mean):            # (elsewhere it had no choice)
        walk.price.told(t, beats, price)
    return beats


def lengths(beats: int, left: int) -> list[int]:
    """How long a piece of the harmony or the drums may be that is to last `beats` on average, if something changes in `left` beats: from half to one and a
    half times that, and up to the change, or so that another piece still has room before it."""
    least, most = max(BAR, beats // 2 // BAR * BAR), beats * 3 // 2 // BAR * BAR
    return [n for n in range(least, min(most, left) + 1, BAR) if n == left or left - n >= least]


def best_end(walk: PartsWalk, lane: str, found: Choice, beats: int, mean: int, left: int, pace: float | None = None) -> int:
    """How many beats to take of what was `found` for the harmony or the drums. It was chosen for `beats`; they are to last `mean` on average, and something
    changes in `left` beats. `pace`: the beat (s) that it has to be near to, if not the walk's there."""
    able = np.array([n for n in lengths(mean, left) if walk.lasts(lane, found, n, pace)], int)
    if len(able) < 2:
        return int(able[0]) if len(able) else beats
    turn = walk.material.turn(found.row + able)
    short = np.mean([mean - piece.beats for piece in walk.laid if piece.lane == lane and piece.on > 0][-TRUST:] or [0]) / mean
    worth = walk.worth_after(lane, found, able.tolist(), beats) + SECTION * (turn == 2) + (PHRASE * (turn > 0) if lane == "rest" else 0)
    worth += 4 * HOLD * short * (able - mean) / mean            # (so the mean is held)
    return int(able[np.lexsort((np.abs(able - mean), -np.round(worth, 6)))[0]])         # (of those as good, the nearest to the mean)
