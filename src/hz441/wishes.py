"""What one wishes of a walk that mixes parts, and when (M57).

`Wishes` are rows, each for one thing, of the whole walk (`OF_THE_WALK`) or of one of its lanes (`OF_A_LANE`); and a row has marks. A **mark** says what
holds from its moment on, until the next mark of its row. Before the first one, and after a mark without a value, the walk does as it
likes. A number can also glide to that of the next mark. The *sections* are stretches of the walk with a letter each; one that was there
before comes back, `Wishes.back` says how, and the marks inside come back with it (`sections`).

| Row | A mark's value |
|---|---|
| section | a letter |
| key | 0–11: C major or A minor, D♭ major or B♭ minor, …; or semitones up from the one before (`Mark.step`) |
| chords | a round that repeats until the next mark (`written_chords`), written as if in C major or A minor; the key says where it sounds |
| tempo | beats a minute |
| loudness, of the walk or of a lane | dB beside what is usual |
| busy, of a lane | 0–1: the share of the places of the songs where that part has fewer notes |
| who, of a lane | the parts and instruments that may play, joined by commas; none: nobody |

Moments are seconds of a walk that lasts `Wishes.length`: in a walk of another length each keeps its share of it (`over`). In one
without a length they stay where they are, and so they do where a song plays some lanes itself (`Like.keep`): they go with what it plays
then. How a walk goes by them: `parts_wishes`. Where two versions of them part: `differences`. No Qt.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass

from .lanes import ADDED, FOUR
from .parts import PARTS
from .written_chords import read

OF_THE_WALK, OF_A_LANE = ("section", "key", "chords", "tempo", "loudness"), ("who", "busy", "loudness")         # what can be wished
LIMITS = {"key": (0, 11), "tempo": (40.0, 240.0), "loudness": (-20.0, 6.0), "busy": (0.0, 1.0)}
STEPS = 11                  # semitones a key may lie above or below the one before
GLIDES = ("tempo", "loudness", "busy")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"      # of the sections
BACK = ("same", "variation", "relative", "new")     # how a section comes back: with the pieces that it had, with what is nearest to them in
                            # the same songs, or in others, or with whatever fits


def can_be_wished(lanes: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """(what, lane) of every row that there can be in a walk with these lanes, or else in any, in their order: first those of the whole walk, whose lane is
    "", then lane by lane."""
    return [*((what, "") for what in OF_THE_WALK), *((what, lane) for lane in ((*FOUR, *ADDED) if lanes is None else lanes) for what in OF_A_LANE)]


@dataclass(frozen=True)
class Mark:
    at: float                           # s
    value: float | str | None = None    # none: from here on the walk is free
    glide: bool = False                 # it moves on, evenly, to the value of the next mark
    step: bool = False                  # a key: so many semitones above the one before
    along: bool = False                 # instruments asked for the tune: the harmony of the song in which they lead comes with them
    here: bool = False                  # inside a section: it does not come back with it, and ends where the section does


@dataclass(frozen=True)
class Row:
    what: str
    marks: tuple[Mark, ...]
    lane: str = ""

    def __post_init__(self):
        if self.what not in (OF_A_LANE if self.lane in FOUR or self.lane in ADDED else () if self.lane else OF_THE_WALK):
            raise ValueError(f"there is no wish '{self.what}' for '{self.lane or 'the walk'}'")
        object.__setattr__(self, "marks", tuple(sorted(self.marks, key=lambda mark: mark.at)))
        for mark in self.marks:
            self._check(mark)

    def _check(self, mark: Mark) -> None:
        if not (math.isfinite(mark.at) and mark.at >= 0):
            raise ValueError(f"a mark cannot be at {mark.at} s")
        if (mark.glide and self.what not in GLIDES) or (mark.step and self.what != "key"):
            raise ValueError(f"a mark for '{self.what}' cannot {'glide' if mark.glide else 'go by steps'}")
        if mark.along and (self.what, self.lane) != ("who", "voice"):
            raise ValueError("only who plays the tune can bring a harmony along")
        if mark.here and self.what == "section":
            raise ValueError("a section is always here only")
        if mark.value is None:
            return
        if self.what == "section":
            if mark.value not in tuple(LETTERS):
                raise ValueError(f"'{mark.value}' is no letter of a section")
            return
        if self.what == "who":
            if not isinstance(mark.value, str):
                raise ValueError(f"'{mark.value}' cannot play")
            return
        if self.what == "chords":
            read(str(mark.value))
            return
        low, high = (-STEPS, STEPS) if mark.step else LIMITS[self.what]
        if isinstance(mark.value, (str, bool)) or not low <= mark.value <= high or (self.what == "key" and mark.value != int(mark.value)):
            raise ValueError(f"'{self.what}' cannot be {mark.value}")

    def before(self, t: float) -> int:
        """Which mark holds at a time (s): the last one that is not later; −1: none yet."""
        return bisect.bisect_right([mark.at for mark in self.marks], t) - 1

    def glides(self, k: int) -> bool:
        """Whether mark k moves on to the next one: there has to be one, with a value."""
        return self.marks[k].glide and k + 1 < len(self.marks) and self.marks[k].value is not None and self.marks[k + 1].value is not None

    def number(self, k: int, t: float = 0.0) -> float | None:
        """What mark k says at a time (s) while it holds; none if it leaves the walk free. A tempo glides by equal shares: from 80 to 125
        it is at 100 half-way."""
        mark, a = self.marks[k], _number(self.marks[k].value)
        b = _number(self.marks[k + 1].value) if self.glides(k) else None
        if a is None or b is None:
            return a
        share = min(max((t - mark.at) / max(self.marks[k + 1].at - mark.at, 1e-9), 0.0), 1.0)
        return a * (b / a) ** share if self.what == "tempo" else a + (b - a) * share

    def names(self, k: int) -> tuple[str, ...]:
        """Who may play from mark k on (*who*)."""
        return tuple(name for name in str(self.marks[k].value or "").split(",") if name)

    def jumps(self, k: int) -> bool:
        """Whether something changes at once where mark k begins, rather than going on or arriving there."""
        mark, before = self.marks[k], self.marks[k - 1] if k else Mark(0)
        if mark.value is not None and (mark.step or self.what in ("section", "chords")):       # (a section can come back right after itself,
                                                                                               # and a round begins anew)
            return True
        same = mark.value == before.value or (self.what == "loudness" and (mark.value or 0) == (before.value or 0))    # (free: as usual)
        return not (k and self.glides(k - 1)) and not (same and mark.along == before.along)

    def changes(self, k: int) -> bool:
        """Whether mark k says anything that would not be so without it."""
        return self.jumps(k) or self.glides(k) or (k > 0 and self.glides(k - 1))

    def key(self, k: int, before: Callable[[int], int | None]) -> int | None:
        """The key (0–11) that mark k asks for (*key*); none if it leaves the walk free, or it is not known. One that goes by steps counts
        from the mark before, or, if that asks for none, from the key in which the walk was when mark k fell: `before(k)`."""
        value = self.number(k)
        if value is not None and self.marks[k].step:
            last = self.key(k - 1, before) if k else None
            last = before(k) if last is None else last
            value = None if last is None else value + last
        return None if value is None else int(value) % 12

    def room(self, before: int, after: int, length: float | None = None) -> tuple[float, float]:
        """Between which moments (s) a mark can stand that comes after mark `before` (−1: it is the first) and before mark `after`: a second
        from both, and from the end of a walk of this length."""
        low = self.marks[before].at + 1 if before >= 0 else 0.0
        high = min(self.marks[after].at - 1 if after < len(self.marks) else math.inf, max(low, length - 1) if length else math.inf)
        return (low, high) if low <= high else ((low + high) / 2, (low + high) / 2)

    def replaced(self, k: int, mark: Mark | None) -> Row:
        """The row with another mark in the place of mark k, or without it."""
        return dataclasses.replace(self, marks=(*self.marks[:k], *(() if mark is None else (mark,)), *self.marks[k + 1:]))


def _number(value: float | str | None) -> float | None:
    return None if value is None or isinstance(value, str) else float(value)


@dataclass(frozen=True)
class Like:
    """The song that the walk is to be like (`like_song`). Its marks say how; the song itself is not heard, but for what it keeps."""
    track_id: int
    start: float = 0.0                  # s: where in the song the walk begins,
    keep: tuple[str, ...] = ()          # and its parts that are heard, each in its lane, all along. The walk has its beats then

    def __post_init__(self):
        object.__setattr__(self, "keep", tuple(lane for lane in PARTS if lane in self.keep))


@dataclass(frozen=True)
class Wishes:
    rows: tuple[Row, ...] = ()
    length: float | None = None         # s: of the walk that they were made for
    follow: float = 0.5                 # 0–1: how much they count against what fits; at 0.5 as much as was tried (New ideas §13.22.2)
    back: str = "variation"             # how a section comes back (`BACK`)
    like: Like | None = None            # the song it is to be like

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        named = [(row.what, row.lane) for row in self.rows]
        if len(set(named)) < len(named):
            raise ValueError("two rows for the same wish")
        if not 0 <= self.follow <= 1:
            raise ValueError(f"the wishes cannot be followed by {self.follow}")
        if self.back not in BACK:
            raise ValueError(f"a section cannot come back as '{self.back}'")

    def __bool__(self) -> bool:
        return any(row.marks for row in self.rows)

    def row(self, what: str, lane: str = "") -> Row | None:
        return next((row for row in self.rows if (row.what, row.lane) == (what, lane)), None)

    def put(self, row: Row) -> Wishes:
        """With this row, in the place of the one for the same if there is one. Those of the whole walk come first, then lane by lane."""
        others = [other for other in self.rows if (other.what, other.lane) != (row.what, row.lane)]
        order = can_be_wished()
        return dataclasses.replace(self, rows=tuple(sorted((*others, row), key=lambda row: order.index((row.what, row.lane)))))

    def without(self, what: str, lane: str = "") -> Wishes:
        return dataclasses.replace(self, rows=tuple(row for row in self.rows if (row.what, row.lane) != (what, lane)))

    @property
    def keeps(self) -> Like | None:
        """The song that plays some lanes itself, if one does."""
        return self.like if self.like and self.like.keep else None

    def heeds(self, what: str, lane: str = "") -> bool:
        """Whether a walk by these would go by such a row. The beats are not to be asked for where a song plays a lane itself, nor how busy
        that lane is, nor, if it is the harmony, its key and its chords."""
        own = self.keeps.keep if self.keeps else ()
        return not ((own and what == "tempo") or ("rest" in own and what in ("key", "chords")) or (lane in own and what == "busy"))

    @property
    def louder(self) -> bool:
        """Whether something is to be louder than usual at some moment."""
        return any(row.what == "loudness" and (row.number(k) or 0) > 0 for row in self.rows for k in range(len(row.marks)))

    def over(self, length: float | None) -> Wishes:
        """The same for a walk of another length: each mark at its share of it. Where a song plays some lanes itself, all stay at their moments
        of the song, also those that a shorter walk does not get to."""
        if not length or not self.length or length == self.length or self.keeps:
            return dataclasses.replace(self, length=length or self.length)
        k = length / self.length
        rows = (dataclasses.replace(row, marks=tuple(dataclasses.replace(mark, at=mark.at * k) for mark in row.marks)) for row in self.rows)
        return dataclasses.replace(self, rows=tuple(rows), length=length)

    def to_data(self) -> dict:
        """As JSON-ready data."""
        return {"length": self.length, "follow": self.follow, "back": self.back, "rows": [
            {"what": row.what, "lane": row.lane, "marks": [dataclasses.asdict(mark) for mark in row.marks]} for row in self.rows]} | (
            {"like": dataclasses.asdict(self.like)} if self.like else {})


def differences(a: Wishes, b: Wishes, band: Mapping[str, Iterable[str]] | None = None) -> Iterator[tuple[str, str, tuple[float, ...]]]:
    """Where two versions of the wishes of one walk part: (what, lane, moments) for each row that says something else from some moment on.
    That is the earlier of the moments (s) at which `a` and `b` have their first mark that the other has not; both, if there are two. Where a
    glide leads there, it is where the glide begins. `band`: who plays in each lane where nobody is asked for; to ask for them is to ask for
    nothing. What comes back is to be written out in both (`sections.unfolded`)."""
    for what, lane in can_be_wished():
        usual = ",".join(sorted((band or {}).get(lane, ()))) if what == "who" else ""
        old, new = (tuple(_sections(wishes) if what == "section" else _telling(wishes.row(what, lane), usual)) for wishes in (a, b))
        k = next((k for k, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new)))
        if a.follow != b.follow and what != "section":
            k = 0
        elif k and old[k - 1].glide:
            k -= 1
        if at := tuple(sorted({marks[k].at for marks in (old, new) if k < len(marks)})):
            yield what, lane, at


def _sections(wishes: Wishes) -> Iterator[Mark]:
    """The marks of the sections for what they mean, whatever their letters: one that is new, or which of those before comes back, and how.
    That the walk starts with a new one says nothing."""
    row, seen = wishes.row("section"), []
    if row is None:
        return
    for k, mark in enumerate(row.marks):
        came = None if mark.value is None else "new" if mark.value not in seen else f"{seen.index(mark.value)} {wishes.back}"
        if came == "new":
            seen.append(mark.value)
        if row.changes(k) and (mark.at > 0 or came != "new"):
            yield Mark(mark.at, came)


def _telling(row: Row | None, usual: str) -> Iterator[Mark]:
    """The marks of a row that say something (`Row.changes`), those that mean the same written alike."""
    if row is None:
        return
    if row.what == "who":
        marks = (dataclasses.replace(mark, value=",".join(sorted(row.names(k))) if mark.value is not None else None) for k, mark in enumerate(row.marks))
        row = dataclasses.replace(row, marks=tuple(dataclasses.replace(m, value=None) if usual and m.value == usual and not m.along else m for m in marks))
    for k, mark in enumerate(row.marks):
        if row.changes(k):
            yield dataclasses.replace(mark, here=False, glide=row.glides(k), value=mark.value or 0 if row.what == "loudness" else mark.value)


def from_data(data: Mapping | None) -> Wishes:
    """`Wishes.to_data` read again; none from nothing. What a later version may have added is left out, a value that cannot be is an
    error (`ValueError`)."""
    if not data:
        return Wishes()
    length = data.get("length")
    like = data.get("like")
    return Wishes(tuple(_rows(data.get("rows") or [])), None if length is None else float(length), float(data.get("follow", 0.5)),
                  str(data.get("back", "variation")), Like(int(like["track_id"]), float(like.get("start", 0.0)), tuple(like.get("keep", ()))) if like else None)


def _rows(rows: Iterable[Mapping]) -> Iterable[Row]:
    known = {f.name for f in dataclasses.fields(Mark)}
    for row in rows:
        if row.get("what") in (*OF_THE_WALK, *OF_A_LANE):
            marks = tuple(Mark(**{name: value for name, value in mark.items() if name in known}) for mark in row.get("marks") or [])
            yield Row(row["what"], marks, row.get("lane", ""))
