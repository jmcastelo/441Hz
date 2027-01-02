"""How a patchwork (`parts_walk`) goes by what one wishes of it (`wishes`; M57).

The walk asks its `Guide` before each piece. Without wishes the guide has nothing to say, and the walk is what it was.

**When.** What changes comes on a bar, with a new piece: the pieces of the lanes that a mark concerns end there (`room`), and two pieces of
like length are made of what is left before it rather than one and a stump. In a walk whose beats are those of the harmony's song, how
many beats there are to a moment is known only once the harmony has got there. So the harmony decides on which beat its marks fall, from
the beats it has just played, and the other lanes, which are planned after it, change there too (`settle`). Glides cut nothing.

**What counts.** A wish adds to what a piece is worth beside the agreement of its chords, in the same units; `Wishes.follow` 0.5 is
once, 1 twice as much:

    key      + 0.4 · k          k: the share of its chords in the key's six triads (`Material.in_key`); of the harmony alone
    chords   + 1.0 · a          a: how well its chords agree with those asked for (`parts_walk`), 0–1; of the harmony alone
    tempo    − 0.4 · |log₂(d/d₀)| / log₂ 1.12        d, d₀: its beat and the one asked for; of the harmony, if the beats are its own
    busy     − 0.3 · |q − q₀|   q: how busy it is, as a rank among all places where that part plays (`Material.busy`)
    loudness − 0.04 · what l lacks to l₀    l, l₀: how loud the place is beside its song (`Material.swell`) and is to be, in dB. Where it is
                                            to be soft, a place that is softer still lacks nothing, and where loud, a louder one

The other lanes follow the harmony, so key, chords and tempo are asked of nobody else. What a piece lacks in loudness is turned up or down.

Which chords those are, and in which key, `wished_chords` says.

**Orders.** *Nobody* is always done. If it is the harmony that rests, it is chosen all the same and not heard: the others need its chords,
and the walk its beats. So is a tempo where the beat is steady: the walk's beats are then made from it, as fast or slow as
`AT_LEAST` songs can play (`reach`). A tempo that jumps further than pieces may be stretched is a wall: no lane plays across.

**Sections** that come back are written out beforehand (`sections.unfolded`), so all of this is done for a return as if every mark in it had been
put there; `Guide.wishes` are those, `Guide.asked` what was asked. Its marks fall as many beats after its start as they did the first time.
Which pieces come back: `parts_returns`.

**What came of it** (`tell`): on which beat each mark fell, and why it could not be met, in words. And what the walk did there, asked or not
(`Did`), to be seen beside it.

**Other wishes for a walk that is planned.** `older` says from which beat on each lane would have been another. A lane is concerned by its own
rows and by the loudness of the walk; the harmony by the key and the tempo too, and with it everybody, as they are chosen beside it. What
nobody asked to change stays (`PartsWalk.again`). No Qt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from .analysis.alike import PARTS_OF_A_BEAT
from .analysis.note_fit import moved
from .analysis.parts import label
from .lanes import heard_by
from .parts.instruments import INSTRUMENTS
from .sections import falls, times, unfolded
from .wishes import Row, Wishes, differences
from .wished_chords import WishedChords

if TYPE_CHECKING:
    from .lanes import Lane
    from .parts_walk import PartPiece, PartsPlan, PartsWalk

BAR = 4                     # beats, as everywhere in walks that mix parts
KEY_WORTH = 0.4             # what a piece all in the key asked for is worth to the harmony
CHORDS_WORTH = 1.0          # what a piece with all the chords asked for is worth to it
TEMPO_COST = 0.4            # what a beat 12 % longer or shorter than the one asked for costs it
BUSY_COST = 0.3             # what it costs a piece to be the calmest of all where the busiest was asked for
LOUD_COST = 0.04            # what each dB costs that a place is louder in its song than where it is to be soft, or softer than where loud,
SOFTEST, LOUDEST = 6.0, 2.0             # from so many dB under its song, or above it: few places are further from theirs
AT_LEAST = 5                # songs that can carry the harmony at the fastest and at the slowest steady tempo
SAME = 0.02                 # two wishes that differ by no more than this share of them are alike: what was chosen for one does for the other
# A mark was not met if, while it held, on the whole
KEY_LEAST = 0.6             # … less than this share of the harmony's chords was in the key,
CHORDS_LEAST = 0.5          # … the harmony agreed less with the chords asked for,
TEMPO_OFF = 0.06            # the tempo was further from the one asked for,
BUSY_OFF = 0.25             # the pieces were this much calmer or busier,
LOUD_OFF = 3.0              # or this many dB softer.


@dataclass(frozen=True)
class Told:
    """What came of a mark."""
    row: int                            # which one: its row in the wishes, sections written out, and its place in that
    mark: int
    at: float                           # s: where the change fell
    why: str = ""                       # why it could not be met; "": it was


@dataclass(frozen=True)
class Did:
    """What a walk does, whatever was wished."""
    keys: np.ndarray                    # (bars, 12) the share of the harmony's chords in each key, as `Material.in_key`
    busy: dict[str, tuple[tuple[float, float, float], ...]]     # lane -> (from s, to s, how busy) of each piece
    back: np.ndarray = field(default_factory=lambda: np.zeros(0))       # (bars,) where a section comes back: how much alike the notes are to those
                                        # of its first time (`alike`), 0–1; NaN elsewhere, and where neither has any
    fit: np.ndarray = field(default_factory=lambda: np.zeros(0))        # (bars,) how much of the harmony is on the chords asked for, 0–1; NaN where none are
    home: int | None = None             # the key (0–11) in which the chords sound where none is asked for, once it is known


def older(plan: PartsPlan, wishes: Wishes, ends: Mapping[str, int] | None = None) -> dict[str, int]:
    """{lane: the beat from which on it was planned by other wishes than these}, for each lane that these would change. `ends`: the beats
    each is planned for, if not those of its pieces."""
    was, new = unfolded(plan.wishes), unfolded(wishes)
    ends = ends or {lane: plan.beat_at(plan.end(lane)) for lane in plan.lanes}
    rows = was.wishes.rows
    fell = {rows[t.row].marks[t.mark].at: plan.beat_at(t.at) for t in plan.told if t.row < len(rows) and t.mark < len(rows[t.row].marks)}
    found: dict[str, int] = {}
    for what, lane, moments in differences(was.wishes, new.wishes, plan.band):
        beat = min(falls(t, fell, x.ties, plan.bar_at) for t in moments for x in (was, new))
        solos = (what, lane) == ("who", "voice") and any(
            mark.along for row in (was.wishes.row(what, lane), new.wishes.row(what, lane)) if row for mark in row.marks)
        for one in plan.lanes if lane == "" else (lane, "rest") if solos else (lane,):
            found[one] = min(beat, found.get(one, beat))
    if was.wishes.keeps != new.wishes.keeps:
        found = dict.fromkeys(plan.lanes, 0)
    if "rest" in found:
        found = {lane: min(found["rest"], found.get(lane, found["rest"])) for lane in plan.lanes}
    lanes = plan.kinds
    for lane in plan.lanes:                                     # (from top to bottom: an added one is chosen beside those above it)
        if lanes[lane].role and (heard := [found[other] for other in (*heard_by(lanes, lane), lanes[lane].partner) if other in found]):
            found[lane] = min(*heard, found.get(lane, heard[0]))
    return {lane: beat for lane, beat in found.items() if ends[lane] > beat}


def over(wishes: Wishes, seconds: float | None) -> Wishes:
    """Wishes as a walk of this length has them, or one without any."""
    return replace(wishes.over(seconds), length=seconds)


class Guide:
    """What a walk goes by. It reads the walk (its plan, how far its lanes are, its songs) and changes nothing of it but the beats of a
    steady one."""

    def __init__(self, walk: PartsWalk, wishes: Wishes):
        self.walk, self.asked = walk, over(wishes, walk.seconds)
        self.unfolded = unfolded(self.asked)
        self.wishes = self.unfolded.wishes
        self.strength = 2 * wishes.follow
        self.rows: dict[tuple[str, str], tuple[int, Row]] = {
            (row.what, row.lane): (i, row) for i, row in enumerate(self.wishes.rows) if row.marks and (not row.lane or row.lane in walk.lanes)}
        for (what, lane), (_, row) in self.rows.items():
            for k in range(len(row.marks)) if what == "who" else ():
                if strange := set(row.names(k)) - set(walk.lanes[lane].sources):
                    raise ValueError(f"the lane '{lane}' cannot play '{sorted(strange)[0]}'")
        self.fell: dict[float, int] = {}                        # the moment (s) of a mark -> the beat that the harmony gave it
        self.walls: set[int] = set()                            # beats that no lane plays across
        self.others: dict[tuple[int, int], str] = {}            # marks for which somebody else had to play, or something else, and why
        self.solos: dict[int, int] = {}                         # the harmony's pieces that hold the tune (`brings`): beat -> where it ends
        self._keys: dict[int, int | None] = {}                  # the key of each mark of its row, once it is known
        self.chords = WishedChords(self)
        self._pace: float | None = None                         # a steady walk: its beat (s) where its beats are known to
        self._ahead: float | None = None                        # the beat (s) at which the harmony is about to go on (`jump`)
        self.makes_beats = not walk.follows and (("tempo", "") in self.rows or bool(walk.own))      # whether the walk's beats are told one by one

    def take_over(self, was: Guide, cut: Mapping[str, int]) -> None:
        """What another guide of this walk knew, whose wishes were others. `cut`: the beat from which on each lane is planned anew, if it is."""
        self.makes_beats, self._pace = self.makes_beats or was.makes_beats, was._pace
        if "rest" not in cut or was.chords.asked(cut["rest"]):  # (what was played by them stays, and the others are to belong to it)
            self.chords.home = was.chords.home
        self.fell, self.walls, self.solos = dict(was.fell), set(was.walls), dict(was.solos)
        for (i, k), why in was.others.items():
            row = was.wishes.rows[i]
            if (row.what, row.lane) in self.rows and (row.lane not in cut or was.beat_of(i, k) < cut[row.lane]):
                j, mine = self.rows[row.what, row.lane]
                self.others.update({(j, n): why for n, mark in enumerate(mine.marks) if mark == row.marks[k]})
        if (end := cut.get("rest")) is not None:
            self.fell = {t: beat for t, beat in was.fell.items() if beat <= end}
            for row in self.wishes.rows:                        # (where the change is, as all the beats that were there tell)
                self.fell.update({mark.at: end for mark in row.marks if mark.at not in self.fell and mark.at not in self.unfolded.ties
                                  and was.walk.plan.bar_at(mark.at) == end})
            self.solos = {a: min(b, end) for a, b in was.solos.items() if a < end}

    def recall(self, plan: PartsPlan) -> None:
        """What the guide of a walk that was saved knew, as far as its plan tells."""
        for told in plan.told:
            row, beat = self.wishes.rows[told.row], plan.beat_at(told.at)
            self.fell[row.marks[told.mark].at] = beat
            if row.what == "who" and told.why:
                self.others[told.row, told.mark] = told.why
            if row.what in ("tempo", "section") and 2 * BAR <= beat <= self._known() - 2 * BAR and abs(math.log2(
                    self.walk._pace(beat, 2 * BAR) / self.walk._pace(beat - 2 * BAR, 2 * BAR))) > self._reach_of_stretch:
                self.walls.add(beat)
        self.solos = {plan.beat_at(a): plan.beat_at(b) for a, b, _ in plan.solos}
        self.chords.home = self.chords.home_played()

    def again_from(self, beat: int) -> None:
        """The walk's beats are made anew from this one on."""
        self._pace, self.walls = None, {wall for wall in self.walls if wall < beat}
        self.fell = {t: at for t, at in self.fell.items() if at <= beat}

    @property
    def beats_by(self) -> tuple[Row | None, Row | None]:
        """What the beats of a steady walk go by."""
        tempo = self.wishes.row("tempo")
        return tempo, self.wishes.row("section") if tempo else None

    # --- when -------------------------------------------------------------------------------

    def _known(self) -> int:
        """Up to which beat the walk's beats are known."""
        return len(self.walk.plan.grid or [0.0]) - 1

    def _time(self, beat: float) -> float:
        """When a beat of the walk starts (s); as far as its beats are not known yet, at the pace it has there."""
        plan = self.walk.plan
        if plan.grid is None:
            return beat * plan.beat
        known = self._known()
        return float(np.interp(beat, np.arange(known + 1), plan.grid)) if beat <= known else plan.grid[-1] + (beat - known) * self._now()

    def _now(self) -> float:
        """The walk's beat (s) where its beats are known to, or the one that it goes on with."""
        known = self._known()
        return self._ahead or self.walk._pace(known - 2 * BAR, 2 * BAR) if known else self.walk.plan.beat

    @cached_property
    def _start(self) -> np.ndarray:
        """When the beats of the starting song come, from where the walk starts in it (s)."""
        walk, m = self.walk, self.walk.material
        rows = np.arange(walk.row, walk.row + walk.run)
        return np.append(m.times[rows], m.ends[rows[-1]]) - m.times[walk.row]

    def beat_of(self, i: int, k: int) -> int:
        """The beat, a bar's first, on which mark k of row i falls; expected, as long as the walk's beats are not known that far."""
        return self._falls(self.wishes.rows[i].marks[k].at)     # (the marks of one moment fall together, whichever lanes they are for)

    def _falls(self, t: float) -> int:
        return falls(t, self.fell, self.unfolded.ties, self._nearest)

    def _nearest(self, t: float) -> int:
        """The first beat of the bar nearest to a moment (s)."""
        plan = self.walk.plan
        if plan.grid is None or t <= plan.grid[-1]:
            beat = float(plan.beat_at(t))
        elif self.walk.follows and not self._known() and t <= self._start[-1]:       # (before the first piece)
            beat = float(np.abs(self._start - t).argmin())
        else:
            beat = self._known() + (t - plan.grid[-1]) / self._now()
        return int(beat / BAR + 0.5) * BAR

    def beats_to(self, end: float, pace: float) -> float:
        """How many beats there are from where the walk's beats are known to a moment (s): at this pace (s), and from where another tempo is
        asked for at once, at that. (How far songs go along with a glide is not known: to count with it as asked is worse than without.)"""
        t, beats = (self.walk.plan.grid or [0.0])[-1], 0.0
        _, row = self.rows.get(("tempo", ""), (0, Row("tempo", ())))
        for k, mark in enumerate(row.marks):
            if t < mark.at < end and row.jumps(k) and (bpm := row.number(k)):
                beats, t, pace = beats + (mark.at - t) / pace, mark.at, self._playable(bpm)
        return beats + (end - t) / pace

    def _jumps(self, lane: str) -> list[tuple[int, int]]:
        """The marks, (row, mark), at which something changes at once for a lane, so that its pieces have to end there."""
        mine = {("section", ""), ("who", lane), ("busy", lane), ("loudness", lane), ("loudness", "")} | ({("key", ""), ("chords", ""), ("tempo", "")} if lane == "rest" else set())
        found = [(i, k) for name, (i, row) in self.rows.items() if name in mine for k in range(len(row.marks)) if row.jumps(k)]
        if lane == "rest" and ("who", "voice") in self.rows:    # a solo that brings its harmony along begins and ends with a piece of it
            i, row = self.rows["who", "voice"]
            found += [(i, k) for k in range(len(row.marks)) if row.jumps(k) and (row.marks[k].along or (k and row.marks[k - 1].along))]
        return found

    def room(self, lane: str, beats: int) -> int:
        """How long a lane's next piece may be, `beats` or less: to where something changes, and half of the way if that comes soon after."""
        if not self.rows:
            return beats
        beats = self.even(self.walk.ends[lane], beats)
        left = self.left(lane, 2 * beats)
        if left <= beats:
            return left
        return math.ceil(left / 2 / BAR) * BAR if left < 1.5 * beats else beats

    def left(self, lane: str, beats: int) -> int:
        """In how many beats, `beats` at the most, something changes for a lane."""
        t = self.walk.ends[lane]
        ends = [*(self.beat_of(*mark) for mark in self._jumps(lane)), *self.walls]
        if lane == "voice":
            ends += [*self.solos, *self.solos.values()]
        return min(beat for beat in (*ends, t + beats) if beat > t) - t

    def expected(self) -> dict[float, int]:
        """Where the marks that the harmony goes by are expected: {moment (s): beat}."""
        return {self.wishes.rows[i].marks[k].at: self.beat_of(i, k) for i, k in self._jumps("rest")} if self.walk.follows else {}

    def even(self, t: int, beats: int) -> int:
        """How many of these beats of a steady walk whose tempo glides are near enough to each other for one piece: it is stretched as a
        whole to their mean."""
        if not self.makes_beats or self.walk.own:
            return beats
        bars = np.log2(np.diff(np.asarray(self.walk.plan.grid)[t:t + beats + 1:BAR]))
        apart = np.maximum.accumulate(bars) - np.minimum.accumulate(bars) > 2 * self._reach_of_stretch
        return int(apart.argmax()) * BAR if apart.any() else beats

    def fitted(self, beats: int, before: dict[float, int], ends: np.ndarray) -> int:
        """How much to take of a piece that was chosen for the harmony, for `beats` beats: its own tell better where the next mark falls.
        `ends`: when each of its bars would end (s), with those that it could go on for."""
        start = self.walk.ends["rest"]
        coming = min((t for t, beat in before.items() if t not in self.fell and beat > start), default=None)
        if coming is None or coming in self.unfolded.ties:
            return beats
        nearest = (int(np.abs(ends - coming).argmin()) + 1) * BAR
        return nearest if nearest < beats or before[coming] <= start + beats else beats

    def settle(self, start: int, before: dict[float, int]) -> None:
        """The harmony has got from the beat `start` to its end: there fall the marks that it ended for (`expected` before its piece), and
        those that it has passed."""
        self._ahead, end = None, self.walk.ends["rest"]
        for t, beat in sorted(before.items()):
            if t in self.unfolded.ties:                         # (as many beats after another as it was the first time)
                if (beat := self._falls(t)) <= end:
                    self.fell.setdefault(t, beat)
            elif beat <= end or self._nearest(t) <= end:
                self.fell.setdefault(t, end if beat > start else beat)

    def in_force(self, what: str, lane: str, beat: int) -> tuple[int, Row, int] | None:
        """(i, the row, k) of the mark that holds for a piece from a beat on; None if there is none, or it leaves the walk free."""
        if (what, lane) not in self.rows:
            return None
        i, row = self.rows[what, lane]
        k = max((k for k in range(len(row.marks)) if self.beat_of(i, k) <= beat), default=-1)
        return None if k < 0 or row.marks[k].value is None else (i, row, k)

    def wanted(self, what: str, lane: str, beat: int, beats: int) -> float | None:
        """What is asked for in the middle of a piece; None: nothing."""
        found = self.in_force(what, lane, beat)
        return None if found is None else found[1].number(found[2], self._time(beat + beats / 2))

    # --- sections that come back ------------------------------------------------------------

    def comes_again(self, beat: int) -> tuple[int, int] | None:
        """In a section that comes back: which beat of its first time comes again at this one, and for how many beats that goes on."""
        for one in self.unfolded.sections:
            if one.first is None or self._falls(one.start) > beat:
                continue
            end = self._falls(one.end) if math.isfinite(one.end) else math.inf
            starts = [start for start in map(self._falls, times(one)) if start <= beat]
            begins, period = self._falls(one.first.start), self._falls(one.first.end) - self._falls(one.first.start)
            if beat < end and starts and period > 0:
                since = beat - starts[-1]
                if since >= period and math.isinf(end):
                    return None
                return begins + since % period, int(min(period - since % period, end - beat))       # (at another tempo it may take more beats)
        return None

    def back(self, beat: int) -> tuple[int, int] | None:
        """The same, if it is to come back with the pieces that it had, or with some like them."""
        return None if self.asked.back == "new" else self.comes_again(beat)

    def as_first(self, lane: str, beat: int, first: int, beats: int, source: str) -> bool:
        """Whether a lane is asked for the same in the `beats` from a beat on as from the beat `first` of the first time, or for what a piece
        of this source gives all the same."""
        def alike(what: str, whose: str) -> bool:
            a, b = (self.wanted(what, whose, x, beats) for x in (beat, first))
            return a == b or (a is not None and b is not None and abs(a - b) <= SAME * max(abs(b), 1))
        players = self.players(lane, beat)
        if players != self.players(lane, first) and players is not None and source not in players:
            return False
        return alike("busy", lane) and (lane != "rest" or (
            self.brings(beat) == self.brings(first) and self.chords.alike(beat, first, beats) and (not self.walk.follows or alike("tempo", ""))))

    def moved(self, beat: int, first: int) -> int:
        """How many semitones higher the key asked for at a beat is than it was in the first time."""
        a, b = self.key_at(beat), self.key_at(first)
        return 0 if a is None or b is None else (a - b + 5) % 12 - 5

    def last(self, beat: float) -> float:
        """The beat on which a walk of a set length ends, expected at `beat`: if a section comes back there, it comes back whole."""
        end = self.asked.length
        return self._falls(end) if end is not None and end in self.unfolded.ties else beat

    # --- who --------------------------------------------------------------------------------

    def players(self, lane: str, beat: int) -> tuple[str, ...] | None:
        """Who is asked for from a beat on: nobody, (), or None if nothing is wished."""
        found = self.in_force("who", lane, beat)
        return None if found is None else tuple(name for name in self.walk.lanes[lane].sources if name in found[1].names(found[2]))

    def brings(self, beat: int) -> tuple[str, ...]:
        """The instruments that are to come from a beat on with the harmony of the song in which they lead."""
        found = self.in_force("who", "voice", beat)
        return tuple(name for name in self.players("voice", beat) or () if name in INSTRUMENTS) if found and found[1].marks[found[2]].along else ()

    def solo(self, beat: int) -> bool:
        """Whether the harmony holds the tune there."""
        return any(start <= beat < end for start, end in self.solos.items())

    def not_there(self, lane: str, beat: int, why: str, there: bool = False, what: str = "who") -> None:
        """Nobody of those asked for from a beat on can play, and why. Or somebody is `there`, but not as asked for, which is said only if
        nothing worse happens under this mark. `what`: or it is something else that was asked for."""
        if found := self.in_force(what, lane, beat):
            mark = found[0], found[2]
            self.others[mark] = self.others.get(mark, why) if there else why

    def not_there_either(self, lane: str, beat: int, first: int) -> None:
        """What the first time played is played again: if somebody was not there then, so it is now."""
        if (found := self.in_force("who", lane, first)) and (why := self.others.get((found[0], found[2]))):
            self.not_there(lane, beat, why, there=True)

    # --- what counts ------------------------------------------------------------------------

    def costs(self, lane: str, beat: int, beats: int) -> list[Callable[[str, np.ndarray], np.ndarray]]:
        """What is added to the value of a piece (`parts_walk.Extra`): how busy and how loud it is, beside what is asked for."""
        m, out = self.walk.material, []
        busy, loud = self.wanted("busy", lane, beat, beats), self.wished_db(lane, beat, beats)
        if busy is not None:
            out.append(lambda source, s: -self.strength * BUSY_COST * np.abs(m.busy(s, beats, source) - busy))
        if loud is not None:
            side, wanted = np.sign(loud), min(max(loud, -SOFTEST), LOUDEST)
            out.append(lambda _, s: -self.strength * LOUD_COST * np.maximum(side * (wanted - m.swell(s, beats)), 0))
        return out

    def tempo(self, beat: int, beats: int) -> Callable[[str, np.ndarray], np.ndarray] | None:
        """The same for a piece of the harmony whose beats the walk takes: how fast it is."""
        bpm = self.wanted("tempo", "", beat, beats) if self.walk.follows else None
        return None if bpm is None else self.as_fast_as(bpm, beats)

    def as_fast_as(self, bpm: float, beats: int) -> Callable[[str, np.ndarray], np.ndarray]:
        """What it costs a piece of so many beats to be faster or slower than this."""
        m, cost = self.walk.material, self.strength * TEMPO_COST / np.log2(1.12)
        return lambda _, s: -cost * np.abs(np.log2((m.ends[s + beats - 1] - m.times[s]) / beats * bpm / 60))

    def key(self, beat: int, beats: int) -> Callable[[str, np.ndarray, int], np.ndarray] | None:
        """What it is worth to a piece of the harmony, moved up by some semitones, to lie in the key asked for."""
        key = self.key_at(beat)
        if key is None:
            return None
        return lambda _, s, up: self.strength * KEY_WORTH * self.walk.material.in_key(s, beats, key - up)

    def key_at(self, beat: int) -> int | None:
        found = self.in_force("key", "", beat)
        return None if found is None else self.key_of(*found)

    def key_of(self, i: int, row: Row, k: int) -> int | None:
        """The key of a mark (`Row.key`)."""
        if k not in self._keys:
            self._keys[k] = self.unfolded.key(row, k, lambda j: self._key_played(self.beat_of(i, j)))
        return self._keys[k]

    def _key_played(self, beat: int) -> int:
        """The key that holds most of the harmony's last chords before a beat; at the start, of its first."""
        return int(self.keys_played(beat).argmax())

    def keys_played(self, beat: int) -> np.ndarray:
        """(12,) how much of those chords lies in each key, 0–1."""
        lately = self.walk.sounding[max(0, beat - 16 * BAR):beat or 16 * BAR]
        return (lately @ IN_KEY).sum(0) / max(len(lately), 1)

    # --- how loud ---------------------------------------------------------------------------

    def sets_loudness(self, lane: str) -> bool:
        """Whether anything is asked of how loud a lane is."""
        return ("loudness", "") in self.rows or ("loudness", lane) in self.rows

    def wished_db(self, lane: str, beat: int, beats: int) -> float | None:
        """How much louder than usual (dB) a lane is asked to be in the middle of a piece."""
        asked = [v for v in (self.wanted("loudness", whose, beat, beats) for whose in ("", lane)) if v is not None]
        return sum(asked) if asked else None

    def loudness(self, lane: str, beat: int, beats: int) -> tuple[float, tuple[tuple[float, float], ...]]:
        """What is wished of a piece's loudness: by how much (dB) it is turned up on the whole, and beside that, where it glides, (s after
        its start, dB) from point to point."""
        curves = [self._curve(*self.rows["loudness", whose], beat, beats) for whose in ("", lane) if ("loudness", whose) in self.rows]
        if not curves:
            return 0.0, ()
        at = np.unique(np.concatenate([times for times, _ in curves]))
        db = sum(np.interp(at, times, values) for times, values in curves)
        mean = float(np.trapezoid(db, at) / (at[-1] - at[0]))
        if np.ptp(db) < 0.01:
            return mean, ()
        return mean, tuple(zip((at - at[0]).tolist(), (db - mean).tolist()))

    def _curve(self, i: int, row: Row, beat: int, beats: int) -> tuple[list[float], list[float]]:
        """A row of loudness over a piece: the moments (s) at which it bends, its ends among them, and the dB there."""
        a, b = self._time(beat), self._time(beat + beats)
        k = max((k for k in range(len(row.marks)) if self.beat_of(i, k) <= beat), default=-1)

        def number(t: float) -> float:
            return row.number(k, t) or 0.0 if k >= 0 else 0.0
        at, db = [a], [number(a)]
        while k + 1 < len(row.marks) and row.marks[k + 1].at < b and not row.jumps(k + 1):
            k += 1
            if row.marks[k].at > a:
                at.append(row.marks[k].at)
                db.append(number(at[-1]))
        return [*at, b], [*db, number(b)]

    # --- how fast ---------------------------------------------------------------------------

    def jump(self, beat: int) -> float | None:
        """The beat (s) at which the harmony goes on from here if a mark falls here that asks for one (as far as `AT_LEAST` songs can play
        it) that is further from the walk's than pieces may be stretched. Then nobody plays across."""
        found = self.in_force("tempo", "", beat) if self.walk.follows and beat else None
        bpm = self.wanted("tempo", "", beat, 0)
        if found is None or bpm is None or not found[1].jumps(found[2]) or self.beat_of(found[0], found[2]) != beat:
            return None
        asked = self._playable(bpm)
        return asked if self.goes_on(beat, asked) else None

    def goes_on(self, beat: int, pace: float) -> bool:
        """The harmony goes on from here with this beat (s). Whether that is further from the walk's than pieces may be stretched: then nobody
        plays across."""
        far = self.walk.follows and beat > 0 and abs(math.log2(pace / self._now())) > self._reach_of_stretch
        if far:
            self.walls.add(beat)
            self._ahead = pace
        return far

    def went_on(self, beat: int, was: float, pace: float) -> None:
        """The harmony goes on from here with this beat (s), after one of `was`. Where no song was near the tempo asked for, they are near enough, and
        pieces may play across after all."""
        if abs(math.log2(pace / was)) <= self._reach_of_stretch:
            self.walls.discard(beat)

    @property
    def _reach_of_stretch(self) -> float:
        return math.log2(1 + max(self.walk.options.mix_stretch, 0.0)) + 1e-3

    @cached_property
    def _slowest_and_fastest(self) -> tuple[float, float]:
        """The longest and the shortest beat (s) at which `AT_LEAST` songs can carry the harmony; fewer where there are not so many, or
        where they are too far apart to have a beat in common."""
        walk, n, stretch = self.walk, 2 * self.walk.unit, 2 ** self._reach_of_stretch
        s, beat = walk.material.windows(n)
        able = np.zeros(len(s), bool)
        for source in walk.band["rest"]:
            if source in walk.material.level:
                able |= walk._able(s, n, "rest", source)
        able &= walk.pool[walk.material.song[s]]
        song, beat = walk.material.song[s[able]], beat[able]
        ends = np.sort([[beat[song == i].min(), beat[song == i].max()] for i in np.unique(song)] or [[walk.plan.beat] * 2], axis=0)
        some = ((float(ends[-k, 1] * stretch), float(ends[k - 1, 0] / stretch)) for k in range(min(AT_LEAST, len(ends)), 0, -1))
        return next((slowest, fastest) for slowest, fastest in some if slowest >= fastest)

    def _playable(self, bpm: float) -> float:
        """The beat (s) nearest to a tempo at which `AT_LEAST` songs can carry the harmony."""
        slowest, fastest = self._slowest_and_fastest
        return min(max(60.0 / bpm, fastest), slowest)

    def reach(self, beat: int = 0, seconds: float = 0.0) -> None:
        """A steady walk whose tempo is asked for: its beats up to a beat, and to a moment. Those of a bar are alike; where it is free, it
        keeps the tempo that it has."""
        grid = self.walk.plan.grid
        if not self.makes_beats or grid is None:
            return
        ties = self.unfolded.ties
        _, row = self.rows.get(("tempo", ""), (0, Row("tempo", ())))
        _, letters = self.rows.get(("section", ""), (0, Row("section", ())))
        if self._pace is None and self._known():                # (it goes on from what is planned)
            self._pace = (grid[-1] - grid[-1 - BAR]) / BAR
        while self._known() < beat or grid[-1] < seconds:
            now = self.walk.plan.beat if self._pace is None else self._pace
            own = self.walk.beats[self._known():self._known() + BAR]
            here, middle = self._known(), grid[-1] + (float(own.sum()) if len(own) else now * BAR) / 2      # (so a mark falls on the bar nearest to it)
            for mark in (*row.marks, *letters.marks):
                if mark.at <= middle and mark.at not in ties:
                    self.fell.setdefault(mark.at, here)
            if len(own):                                        # (those of the song that plays itself, as they are)
                self._pace = float(own.mean())
                grid.extend((grid[-1] + np.cumsum(own)).tolist())
                continue
            k = max((k for k, mark in enumerate(row.marks) if (self._falls(mark.at) <= here if mark.at in ties else mark.at <= middle)), default=-1)
            bpm = row.number(k, middle) if k >= 0 else None
            first = self.back(here) if bpm is None else None    # (free, but as it was the first time)
            pace = self._playable(bpm) if bpm is not None else now if first is None else (grid[first[0] + BAR] - grid[first[0]]) / BAR
            if self._pace is not None and abs(math.log2(pace / now)) > self._reach_of_stretch:
                self.walls.add(self._known())
            self._pace = pace
            grid.extend([grid[-1] + pace * (b + 1) for b in range(BAR)])

    # --- what came of it --------------------------------------------------------------------

    def did(self, pieces: Iterable[PartPiece]) -> Did:
        """What the walk does, as far as every lane is planned."""
        pieces, m, n = list(pieces), self.walk.material, min(min(self.walk.ends.values()), len(self.walk.sounding)) // BAR
        chords = self.walk.sounding[:n * BAR].reshape(n, BAR, len(IN_KEY)).sum(1)
        busy: dict[str, list[tuple[float, float, float]]] = {}
        for p in pieces:
            busy.setdefault(p.lane, []).append((p.at, p.at + p.length, float(m.busy(np.array([p.row]), p.beats, p.source)[0])))
        return Did(chords @ IN_KEY / np.maximum(chords.sum(1), 1e-9)[:, None], {lane: tuple(sorted(found)) for lane, found in busy.items()},
                   self._how_alike(pieces, n), self.chords.fit(0, n), self.chords.home)

    def _how_alike(self, pieces: list[PartPiece], bars: int) -> np.ndarray:
        """`Did.back`: 2 · what both have / what each has (`alike`), over all lanes that have notes together."""
        out, first = np.full(bars, np.nan), {}
        for bar in range(bars) if any(one.first for one in self.unfolded.sections) else ():
            if found := self.comes_again(bar * BAR):
                first[bar] = found[0] // BAR
        if first:
            lanes = self.walk.lanes
            sounds, place = np.zeros((len(lanes), bars * BAR, PARTS_OF_A_BEAT), np.int64), {lane: k for k, lane in enumerate(lanes)}
            for p in pieces:
                if lanes[p.lane].notes and p.on < bars * BAR:
                    mask = moved(self.walk.material.roll(p.source)[p.row:p.row + min(p.beats, bars * BAR - p.on)].astype(np.int64), p.up)
                    sounds[place[p.lane], p.on:p.on + len(mask)] = mask
            here, then = (sounds.reshape(len(lanes), bars, -1)[:, list(x)] for x in (first, first.values()))
            both, each = np.bitwise_count(here & then).sum((0, 2)), np.bitwise_count(here).sum((0, 2)) + np.bitwise_count(then).sum((0, 2))
            out[list(first)] = np.where(each > 0, 2 * both / np.maximum(each, 1), np.nan)
        return out

    def who_brings(self) -> tuple[tuple[float, float, str], ...]:
        """Where the harmony holds the tune: (from s, to s, the instrument that leads there)."""
        m, plan, carried = self.walk.material, self.walk.plan, self.walk.carried
        return tuple((float(plan.when(a)), float(plan.when(b)), max(
            self.brings(a), key=lambda name: float(m.leading(carried[a:a + 1], b - a, name)[0]))) for a, b in sorted(self.solos.items()))

    def tell(self, pieces: Iterable[PartPiece]) -> tuple[Told, ...]:
        """What came of each mark that the walk has got to; `pieces`: all it plays."""
        out, pieces, end = [], list(pieces), min(self.walk.ends.values())
        for (what, lane), (i, row) in self.rows.items():
            fell = [*(self.beat_of(i, k) for k in range(len(row.marks))), end]
            for k, mark in enumerate(row.marks):
                a, b = fell[k], min(fell[k + 1], end)
                if a >= end or (b <= a and self.unfolded.origin(row, k).kind != "own"):
                    continue
                why = ""
                if mark.value is not None:
                    why = "the next mark falls on the same bar" if b <= a else getattr(self, f"_why_{what}")(i, row, k, a, b, [
                        p for p in pieces if (not lane or p.lane == lane) and a <= p.on < b])
                out.append(Told(i, k, float(self.walk.plan.when(a)), why))
        return tuple(out)

    def _why_key(self, i: int, row: Row, k: int, a: int, b: int, _pieces: list[PartPiece]) -> str:
        key = self.key_of(i, row, k)
        chords = self.walk.sounding[a:b]
        share = 1.0 if key is None or not chords.any() else float((chords @ IN_KEY[:, key]).sum() / chords.sum())
        return "" if share >= KEY_LEAST else f"only {100 * share:.0f} % of its chords are in this key"

    def _why_chords(self, _i: int, _row: Row, _k: int, a: int, b: int, _pieces: list[PartPiece]) -> str:
        fit = self.chords.fit(a // BAR, min(b, len(self.walk.sounding)) // BAR)
        fit = fit[~np.isnan(fit)]
        share = float(fit.mean()) if len(fit) else 1.0
        return "" if share >= CHORDS_LEAST else f"the harmony is on these chords for {100 * share:.0f} % of the time"

    def _why_tempo(self, _i: int, row: Row, k: int, a: int, b: int, _pieces: list[PartPiece]) -> str:
        plan, bars = self.walk.plan, np.arange(a, b - BAR + 1, BAR)
        got = 60.0 * BAR / (plan.when(bars + BAR) - plan.when(bars))
        asked = np.array([row.number(k, t) for t in plan.when(bars) + 1e-6])
        off = np.abs(np.log2(got / asked))
        near = int(off.argmin()) if not row.glides(k) else len(bars) - 1
        return "" if off[near] <= np.log2(1 + TEMPO_OFF) else f"the nearest is {got[near]:.0f} beats a minute"

    def _why_busy(self, _i: int, row: Row, k: int, _a: int, _b: int, pieces: list[PartPiece]) -> str:
        if not pieces:
            return ""
        m = self.walk.material
        off = [float(m.busy(np.array([p.row]), p.beats, p.source)[0]) - (row.number(k, p.at + p.length / 2) or 0) for p in pieces]
        mean = float(np.average(off, weights=[p.beats for p in pieces]))
        return "" if abs(mean) <= BUSY_OFF else f"what fits here is {'busier' if mean > 0 else 'calmer'}"

    def _why_loudness(self, _i: int, _row: Row, _k: int, _a: int, _b: int, pieces: list[PartPiece]) -> str:
        short = [self.walk.too_soft(p) for p in pieces]
        mean = float(np.average(short, weights=[p.beats for p in pieces])) if pieces else 0.0
        return "" if mean <= LOUD_OFF else f"{mean:.0f} dB softer: raised more, one would hear what the separation left of the others"

    def _why_who(self, i: int, _row: Row, k: int, _a: int, _b: int, _pieces: list[PartPiece]) -> str:
        return self.others.get((i, k), "")

    _why_section = _why_who


def who_is_missing(names: Iterable[str], lane: Lane, anywhere: bool) -> str:
    """Why those asked for do not play: no song has them, or none fits."""
    names = list(names)
    said = " or ".join(filter(None, [", ".join(label(name) for name in names[:-1]), label(names[-1])]))
    if lane.tune and any(name in INSTRUMENTS for name in names):
        said += " that leads" if len(names) == 1 else " that lead"
    return f"{said}: none that fits here" if anywhere else f"{said}: in no song of this walk"


def _chords_in_keys() -> np.ndarray:
    """(25, 12) 1 where a chord (0–11 major, 12–23 minor, 24 none) is one of the six triads of a major key and its relative minor: in C, C, F, G,
    Dm, Em and Am."""
    out = np.zeros((25, 12), np.float32)
    for key in range(12):
        out[[(key + d) % 12 for d in (0, 5, 7)], key] = 1
        out[[(key + d) % 12 + 12 for d in (2, 4, 9)], key] = 1
    return out


IN_KEY = _chords_in_keys()
