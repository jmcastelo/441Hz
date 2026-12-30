"""What a patchwork (`parts_walk`) plays where a section comes back (`sections`; M57).

A chorus is known again by what it was before. So a return is planned from its first time, lane by lane and piece by piece: each piece lasts
as long as the one that played there, and is chosen by `Wishes.back`:

    same        that piece again
    variation   the nearest to it among the other places of its song, which the walk has not played yet
    relative    the nearest to it in the other songs
    new         whatever fits, as anywhere else: only the marks come back

**Near** is alike in its notes (`analysis.alike`). With a the agreement of the chords, for the harmony with those of the first time and for the bass and
the tune with those that sound now, ℓ the likeness of the notes and u how unlike the two sound (`Material.unlike`), a piece is worth

    a + 0.5 · ℓ − 0.3 · u

beside what every piece is judged by: its notes with the harmony's, its stretch, its key, its edges, and the wishes. The drums have no notes: they
are judged by the distance of their groove, beat by beat, in the place of a and ℓ. It is always the first time that is compared with, not the last, or a
section would drift away. What is no nearer than `LEAST` is no return: then the first time is played again as it was. So is the bass, or the
tune, where the one that is near agrees with the harmony by more than `WORSE` less: the first one often fits the changed harmony better.

**When not.** The bass and the tune come back only over a harmony that does, or they would be the notes of other chords. Where a return
is asked for something else than its first time was (another player, tempo, busier, another key), it is chosen as everything is, by what is asked. No Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .analysis.alike import alike
from .parts_choice import Choice, together, turned

if TYPE_CHECKING:
    from .parts_walk import PartPiece, PartsWalk

LIKE = 0.5                  # what it is worth that all the notes are the same
UNLIKE = 0.3                # what it costs to sound as unlike as no two passages do
LEAST = {"bass": 0.35, "rest": 0.45, "voice": 0.3}      # ℓ: what has less is not heard as the same
APART = 0.75                # the drums: what is further from their groove, in typical distances, is not heard as the same
WORSE = 0.05                # so much less than the first time played again may a near piece agree with the harmony
KEYS = 2                    # semitones: so far a return in another key takes its pieces along, or as far as the options move any


class Due(NamedTuple):
    """What a lane played where the walk is again now."""
    piece: PartPiece | None             # none: nothing
    first: int                          # at that beat of the walk
    beats: int                          # and for how many it goes on


def due(walk: PartsWalk, lane: str) -> Due | None:
    """What comes again where a lane is planned to; None if nothing does."""
    back = walk.guide.back(walk.ends[lane])
    if back is None:
        return None
    first, left = back
    mine = [p for p in (walk.harmony if lane == "rest" else walk.laid) if p.lane == lane]
    piece = next((p for p in mine if p.on <= first < p.on + p.beats), None)
    if piece is None and lane == "rest":                        # (a saved walk in which nobody played it: it is not known how it went)
        return None
    end = piece.on + piece.beats if piece else min((p.on for p in mine if p.on > first), default=first + left)
    return Due(piece, first, walk.guide.left(lane, min(end - first, left)))


def comes_back(walk: PartsWalk, lane: str, was: Due, beats: int, meanwhile: list[PartPiece]) -> Choice | None:
    """What a lane plays for so many beats, `was.beats` or less, so that it comes back; None if it is to be chosen as anywhere else."""
    t, p, guide, m, first = walk.ends[lane], was.piece, walk.guide, walk.material, was.first
    if p is None or not guide.as_first(lane, t, first, beats, p.source):
        return None
    if lane in ("bass", "voice") and not _in_step(walk, t, first, beats):
        return None
    row, up = p.row + first - p.on, 0 if lane == "drums" else p.up + guide.moved(t, first)
    own = float(m.ends[row + beats - 1] - m.times[row]) / beats
    pace = own if lane == "rest" and walk.follows else walk._pace(t, beats)         # (the harmony's beats are the walk's)
    again = Choice(row, up, walk._agrees(row, up, walk.sounding[t:t + beats]) if lane in ("bass", "voice") else math.nan, 0.0, p.source, first, 1.0)
    stretched = abs(math.log2(own / pace)) > math.log2(1 + max(walk.options.mix_stretch, 0.0)) + 1e-2
    can = not stretched and abs(up) <= max(walk.options.mix_keys, KEYS) and p.track_id not in walk._taken(p.source, meanwhile)
    near = None if guide.asked.back == "same" else _nearest(walk, lane, again, beats, pace, meanwhile)
    if near and not (can and near.agreement < again.agreement - WORSE):
        return near
    if stretched and lane == "rest":                            # (the others are asked for beside it)
        guide.not_there("", t, "what played the first time cannot be stretched to this tempo", there=True, what="section")
    return again if can else None


def _in_step(walk: PartsWalk, t: int, first: int, beats: int) -> bool:
    """Whether the harmony comes back from the walk's beat t on, for so many beats."""
    return all(h.of >= 0 and h.on - h.of == t - first for h in walk.harmony if h.on < t + beats and h.on + h.beats > t)


def _nearest(walk: PartsWalk, lane: str, was: Choice, beats: int, pace: float, meanwhile: list[PartPiece]) -> Choice | None:
    """What is nearest to a piece of the first time; None if nothing is near enough."""
    m, t, rows, sounds = walk.material, walk.ends[lane], np.arange(was.row, was.row + beats), walk.material.roll(was.source)
    me, own = m.name[m.song[was.row]], walk.guide.asked.back == "variation"

    def like(_: str, starts: np.ndarray, up: int) -> np.ndarray:
        return alike(sounds[rows], sounds, starts, was.up - up)

    def near(starts: np.ndarray) -> np.ndarray:
        if lane == "drums":
            return m.groove_apart(was.row, starts, beats) <= APART
        keys = range(-walk.options.mix_keys, walk.options.mix_keys + 1)
        return np.max([like(was.source, starts, up) for up in keys], axis=0) >= LEAST[lane]
    offers = walk._offers(lane, beats, [], pace, meanwhile, (was.source,))
    if lane == "rest" and walk.guide.solo(was.of):              # (the tune is in it)
        offers = walk._led_by(walk.guide.brings(t), beats, offers)
    for keep in (lambda x: (m.name[m.song[x.rows]] == me) == own, lambda x: near(x.rows)):
        offers = [x.only(keep(x)) for x in offers]
    unlike = (lambda _, s: -UNLIKE * m.unlike(s, beats, rows)) if m.sound else None
    if lane == "drums":
        found, share = walk._like(lane, beats, pace, offers, together(unlike, lambda _, s: walk._groove_cost(was.row, s, beats))), math.nan
    else:
        chords = turned(m.chances[rows], was.up) if lane == "rest" else walk.sounding[t:t + beats]
        found = walk._like(lane, beats, pace, offers, unlike, chords, lambda *piece: LIKE * like(*piece))
        share = float(like(was.source, np.array([found.row]), found.up)[0]) if found else 0.0
        found = found if share >= LEAST[lane] else None
    return found and found._replace(of=was.of, like=share)
