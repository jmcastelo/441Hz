"""How many songs of a mixed walk can do what is asked for (M57): said beside a mark, and seen behind the rows of the strip of wishes.

**A song can** if it has a place of four bars that a lane of the walk could play as it is asked to, moved by no more semitones than the options
allow. The place is good enough if the walk would call the mark met (`parts_wishes`):

    key       at least 0.6 of its chords lie in the key; harmony, bass and tune
    chords    its chords agree with those asked for by at least 0.5; the same three, moved by as much as for the key. A round longer than four
              bars is as hard as the four bars of it that fewest songs have
    tempo     harmony: no further than 6 % from the one asked for, as the walk takes its beats; else as far as a piece may be stretched
    loudness  as soft, or as loud, beside its song as the places are that the walk looks for: at −6 dB or less no more than −6. As the walk turns
              every piece up or down to what is asked for, the other rows do not count with it
    busy      no further than 0.25 from what is asked for
    who       one of those asked for plays there, or leads if it has the tune

The rows of the whole walk are the harmony's, which the other lanes follow. What the walk weighs beside that (whether a piece fits what sounds,
how much it is moved, whether its song was there just now) is not counted: this says what there is to choose from. Two versions of a song are
one. No Qt.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import cached_property
from typing import NamedTuple

import numpy as np

from .lanes import lanes_of
from .parts_choice import turned
from .parts_walk import BAR, Material, can_carry
from .parts_wishes import AT_LEAST, BUSY_OFF, CHORDS_LEAST, KEY_LEAST, LOUDEST, SOFTEST, TEMPO_OFF
from .walk import WalkOptions
from .wished_chords import BLOCKS, CERTAIN, LOOK, on_them
from .wishes import GLIDES, LIMITS, Row, Wishes
from .written_chords import by_the_beat

PLACE = 4 * BAR             # beats
GRID = {                    # the numbers of a row at which songs are counted
    "tempo": np.geomspace(*LIMITS["tempo"], 61), "loudness": np.arange(LIMITS["loudness"][0], LIMITS["loudness"][1] + 1), "busy": np.linspace(0, 1, 21)}
STEP = 6.0                  # s: while something glides it is looked at anew after so much
IN_KEYS = ("key", "chords")
MOST_KNOWN = 5000           # stretches that are remembered

Asked = Mapping[tuple[str, str], float | str]       # (what, lane) -> the value that is asked for; not in it: free


class Span(NamedTuple):
    """A stretch of a row in which nothing changes."""
    start: float                        # s
    end: float
    songs: int | None                   # that can do all that is asked for there; none: nobody is to play
    alone: int | None                   # … if nothing were asked for but what this row says; none if it says nothing
    over: np.ndarray | None = None      # as many, beside all that the other rows say, for each number of `GRID`; for each key
    without: tuple[tuple[str, str], int] | None = None      # with only a few songs, which other row keeps the most away, and how many there are without it


class WhoCan:
    def __init__(self, m: Material, options: WalkOptions, pool: Iterable[int] | None = None):
        s, beat = m.windows(PLACE)
        mine = m.songs(pool)[m.song[s]]
        self.material, self.options, self.lanes = m, options, lanes_of(options)
        self.starts, self.bpm = s[mine], 60.0 / beat[mine]
        _, self.song = np.unique(m.name[m.song[self.starts]], return_inverse=True)
        self.moves = range(-options.mix_keys, options.mix_keys + 1)
        self._plays: dict[tuple[str, str], np.ndarray] = {}
        self._busy: dict[str, np.ndarray] = {}
        self._fits: dict[str, list[np.ndarray]] = {}
        self._known: dict[tuple, tuple] = {}

    # --- how many --------------------------------------------------------------------------------

    def songs(self, lane: str, asked: Asked, home: int | None = None) -> int | None:
        """That can play a lane where this is asked for; none if nobody is to. `home`: the key in which chords sound where none is
        asked for; if that is not known, the one that most songs have them in."""
        if not self._players(lane, asked):
            return None
        able = self._able(lane, asked) & self._fast(lane, asked) & self._loud(lane, asked)
        return min(self._count(able & ok) for ok in self._sounds(lane, asked, home))

    def over(self, what: str, lane: str, asked: Asked, home: int | None = None) -> np.ndarray | None:
        """`songs` for each number of `GRID` that the row (what, lane) could ask for. The rows of the whole walk: `lane` is the harmony's."""
        lane, name = lane or "rest", (what, lane)
        others = {row: value for row, value in asked.items() if row != name}
        if not self._players(lane, others):
            return None
        tests = {"busy": self._able, "tempo": self._fast, "loudness": self._loud}
        able = np.logical_and.reduce([test(lane, others) for one, test in tests.items() if one != what])
        sounds = [able & ok for ok in self._sounds(lane, others, home)]
        return np.array([min(self._count(tests[what](lane, {**others, name: float(value)}) & ok) for ok in sounds) for value in GRID[what]])

    def without(self, name: tuple[str, str], asked: Asked, home: int | None = None) -> tuple[tuple[str, str], int] | None:
        """Which row beside this one leaves the most songs if it asks for nothing, and how many; none if that helps nobody."""
        lane = name[1] or "rest"
        now = self.songs(lane, asked, home) or 0
        found = [(self.songs(lane, {one: value for one, value in asked.items() if one != other}, None if other == ("key", "") else home) or 0, other)
                 for other in asked if other != name]               # (without a key the walk looks for the best one for its chords)
        best = max(found, key=lambda one: one[0], default=(0, name))
        return (best[1], best[0]) if best[0] > now else None

    def in_keys(self, asked: Asked) -> np.ndarray:
        """(12,) `songs` for the harmony in each key."""
        return np.array([self.songs("rest", {**asked, ("key", ""): key}) or 0 for key in range(12)])

    def _count(self, able: np.ndarray) -> int:
        return int(np.count_nonzero(np.bincount(self.song[able])))

    # --- which places ------------------------------------------------------------------------------

    def _players(self, lane: str, asked: Asked) -> tuple[str, ...]:
        """Who may play: those asked for, or whom the options say."""
        names = asked.get(("who", lane))
        return self.lanes[lane].players if names is None else tuple(filter(None, str(names).split(",")))

    def _able(self, lane: str, asked: Asked) -> np.ndarray:
        """One of them plays there, as busily as is asked for."""
        busy, out = asked.get(("busy", lane)), np.zeros(len(self.starts), bool)
        for source in self._players(lane, asked):
            if source not in self.material.level:
                continue
            if (lane, source) not in self._plays:
                self._plays[lane, source] = can_carry(self.material, self.starts, PLACE, self.lanes[lane], source)
            if busy is not None and source not in self._busy:
                self._busy[source] = self.material.busy(self.starts, PLACE, source)
            out |= self._plays[lane, source] if busy is None else self._plays[lane, source] & (np.abs(self._busy[source] - float(busy)) <= BUSY_OFF + 1e-9)
        return out

    def _fast(self, lane: str, asked: Asked) -> np.ndarray:
        bpm = asked.get(("tempo", ""))
        if bpm is None:
            return np.ones(len(self.starts), bool)
        off = TEMPO_OFF if lane == "rest" and not self.options.mix_steady else max(self.options.mix_stretch, 0.0)
        return np.abs(np.log2(self.bpm / float(bpm))) <= np.log2(1 + off) + 1e-9

    def _loud(self, lane: str, asked: Asked) -> np.ndarray:
        wanted = sum(float(asked.get(("loudness", whose), 0.0)) for whose in ("", lane))
        if abs(wanted) < 1e-9:
            return np.ones(len(self.starts), bool)
        return self._swell <= max(wanted, -SOFTEST) if wanted < 0 else self._swell >= min(wanted, LOUDEST)

    @cached_property
    def _swell(self) -> np.ndarray:
        return self.material.swell(self.starts, PLACE)

    @cached_property
    def _keys(self) -> np.ndarray:
        return self.material.keys(self.starts, self.starts + PLACE) >= KEY_LEAST - 1e-9

    def _sounds(self, lane: str, asked: Asked, home: int | None) -> list[np.ndarray]:
        """The places whose chords are right, for each four bars of what is asked for."""
        key, text = (asked.get((what, "")) if self.lanes[lane].notes else None for what in IN_KEYS)
        key = None if key is None else int(key)
        if text is None:
            return [np.ones(len(self.starts), bool) if key is None else np.any([self._keys[:, (key - up) % 12] for up in self.moves], axis=0)]
        fits, home = self._fit(str(text)), home if key is None else key
        homes = range(12) if home is None else (home,)
        found = [[np.any([fit[:, (k - up) % 12] & (key is None or self._keys[:, (key - up) % 12]) for up in self.moves], axis=0) for fit in fits] for k in homes]
        return max(found, key=lambda blocks: min(map(self._count, blocks)))

    def _fit(self, text: str) -> list[np.ndarray]:
        """For each four bars of a round (places, 12): whether they are heard there with their home on each note."""
        if text not in self._fits:
            chords = by_the_beat(text)
            self._fits[text] = [np.stack([on_them(self.material.chances, self.starts, turned(CERTAIN[chords[(start + np.arange(LOOK)) % len(chords)]], home))
                                          for home in range(12)], axis=1) >= CHORDS_LEAST for start in range(0, min(len(chords), BLOCKS * LOOK), LOOK)]
        return self._fits[text]

    # --- all along a walk --------------------------------------------------------------------------

    def along(self, wishes: Wishes, home: int | None, end: float) -> dict[tuple[str, str], list[Span]]:
        """What there is to choose from for each row but that of the sections, until a moment (s). `wishes`: the marks where they are seen, returns
        written out, and keys that go by steps as the keys they lead to (or as free)."""
        rows = [row for row in wishes.rows if row.what != "section"]
        cuts = sorted({0.0, *(mark.at for row in rows for mark in row.marks if mark.at < end), *(t for row in rows for t in _gliding(row, end))})
        stretches = [(a, b, _asked(rows, (a + b) / 2)) for a, b in zip(cuts, [*cuts[1:], end]) if b > a]

        def count(row: Row, asked: dict) -> tuple:
            lane, name = row.lane or "rest", (row.what, row.lane)
            asked = {one: value for one, value in asked.items() if one[1] in ("", lane) and (self.lanes[lane].notes or one[0] not in IN_KEYS) and (
                one[0] != "loudness" or row.what == "loudness")}
            what = (name, home, *asked.items())             # (a section that comes back asks for the same, and most of a row stays when one mark moves)
            if len(self._known) > MOST_KNOWN:
                self._known.clear()
            if what not in self._known:
                songs = self.songs(lane, asked, home)
                self._known[what] = (
                    songs, self.songs(lane, {name: asked[name]}, home) if name in asked else None,
                    self.over(row.what, row.lane, asked, home) if row.what in GLIDES else self.in_keys(asked) if row.what == "key" else None,
                    self.without(name, asked, home) if name in asked and songs is not None and songs < AT_LEAST else None)
            return self._known[what]
        return {(row.what, row.lane): [Span(a, b, *count(row, asked)) for a, b, asked in stretches] for row in rows}


def _asked(rows: Iterable[Row], t: float) -> dict[tuple[str, str], float | str]:
    """What the rows ask for at a moment."""
    out: dict[tuple[str, str], float | str] = {}
    for row in rows:
        k = row.before(t)
        if k >= 0 and (value := row.number(k, t) if row.what in GLIDES else row.marks[k].value) is not None:
            out[row.what, row.lane] = value
    return out


def _gliding(row: Row, end: float) -> Iterable[float]:
    """Moments between which a gliding number is as good as one."""
    for k, mark in enumerate(row.marks):
        if row.glides(k):
            until = min(row.marks[k + 1].at, end)
            yield from np.linspace(mark.at, until, max(2, round((until - mark.at) / STEP) + 1))[1:-1].tolist() if until > mark.at else ()
