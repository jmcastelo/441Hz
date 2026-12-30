"""A mark of the wishes where one sees it, and what a hand does to it there (M57).

A mark inside a section comes back with it (`sections`), so it is seen at more places than the one at which it is written. A `Place` is one
of them. What is done there is done to the mark as it is written, and so in all of them at once: moved by so much, given another value,
taken away. Two things need more than that:

- `put`: a new mark where a section comes back is written into the section's first time, as long after its start.
- `Place.alone`: a mark holds *here only*. It becomes a mark of its own where it is seen, and the others stay what they are; or the other way
  round, what holds here is to hold each time.

The start of a section takes along the marks that stand exactly there, and near a border between sections a hand means the border
(`snapped`). No Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .sections import NEAR, Section, sections, times, unfolded
from .wishes import LETTERS, Mark, Row, Wishes, differences

SAME = 1e-6                 # s


@dataclass(frozen=True)
class Place:
    wishes: Wishes
    what: str
    lane: str
    k: int                  # which mark of its row, as it is written
    shift: float = 0.0      # s from where it is written to where it is seen

    @property
    def row(self) -> Row:
        row = self.wishes.row(self.what, self.lane)
        if row is None:
            raise ValueError(f"there is no row '{self.what}'")
        return row

    @property
    def mark(self) -> Mark:
        return self.row.marks[self.k]

    @property
    def at(self) -> float:
        """Where it is seen (s)."""
        return self.mark.at + self.shift

    @property
    def section(self) -> Section | None:
        """The one in which it is seen."""
        return next((one for one in sections(self.wishes) if one.start - SAME <= self.at < one.end - SAME), None)

    @property
    def others(self) -> tuple[Section, ...]:
        """The other times of that section; a section's own mark has none."""
        here = None if self.what == "section" else self.section
        return () if here is None else tuple(one for one in sections(self.wishes) if one.letter == here.letter and one != here)

    @property
    def only(self) -> bool:
        """Whether it holds in this section only."""
        return bool(unfolded(self.wishes).only.get((self.what, self.lane), (False,) * (self.k + 1))[self.k])

    @property
    def room(self) -> tuple[float, float]:
        """Between which moments (s) it can be seen."""
        low, high = self.row.room(self.k - 1, self.k + 1, self.wishes.length)
        if self.shift and (here := _came(self.wishes, self.at)):         # (moved out of the first time, it would no longer be here)
            low, high = _within((low, high), here[1])
        return low + self.shift, high + self.shift

    @property
    def says(self) -> bool:
        """Whether anything would be otherwise without it."""
        return self.what == "section" or any(True for _ in differences(unfolded(self.removed()).wishes, unfolded(self.wishes).wishes))

    # --- what a hand does ---------------------------------------------------------------------

    def moved(self, t: float) -> Place:
        """Seen at another moment (s), or as near to it as there is room."""
        low, high = self.room
        old, at = self.mark.at, min(max(t, low), high) - self.shift
        wishes = self.wishes.put(self.row.replaced(self.k, replace(self.mark, at=at)))
        if self.what == "section":
            for row in self.wishes.rows:
                for k, mark in enumerate(row.marks):
                    if row.what != "section" and abs(mark.at - old) < SAME:
                        a, b = row.room(k - 1, k + 1, wishes.length)
                        wishes = wishes.put(row.replaced(k, replace(mark, at=min(max(at, a), b))))
        return replace(self, wishes=wishes)

    def replaced(self, mark: Mark) -> Place:
        """It asks for something else."""
        return replace(self, wishes=self.wishes.put(self.row.replaced(self.k, replace(mark, at=self.mark.at))))

    def removed(self) -> Wishes:
        return self.wishes.put(self.row.replaced(self.k, None))

    def alone(self, on: bool, new: bool = False) -> Place:
        """It holds here only, or each time that the section comes. `new`: it was put here just now, so that nothing of it stays elsewhere."""
        if on:
            if not self.shift:
                return self.replaced(replace(self.mark, here=True))
            return _added(self.removed() if new else self.wishes, self.row, replace(self.mark, at=self.at, here=True))
        plain = self.replaced(replace(self.mark, here=False))
        came = _came(plain.wishes, self.at) if plain.only else None
        if came is None:
            return plain
        shift, first = came
        at = self.at - shift
        row = replace(self.row, marks=tuple(mark for k, mark in enumerate(plain.row.marks) if k != self.k and not (
            abs(mark.at - at) < NEAR and first.start <= mark.at < first.end)))              # (what it was made from, if it was)
        low, high = _within(row.room(row.before(at), row.before(at) + 1, self.wishes.length), first)
        return _added(self.wishes.put(row), row, replace(plain.mark, at=min(max(at, low), high)), shift)


def put(wishes: Wishes, what: str, lane: str, t: float, value: float | str | None) -> Place:
    """A new mark that is seen at a moment (s), or as near to it as there is room."""
    row = wishes.row(what, lane) or Row(what, (), lane)
    shift, first = (None if what == "section" else _came(wishes, t)) or (0.0, None)
    k = row.before(t - shift)
    room = row.room(k, k + 1, wishes.length)
    low, high = room if first is None else _within(room, first)
    return _added(wishes, row, Mark(min(max(t - shift, low), high), value, glide=k >= 0 and row.glides(k)), shift)


def snapped(wishes: Wishes, what: str, t: float, reach: float, k: int | None = None) -> float:
    """The moment (s) that a hand means which is at `t`: a border between sections, if there is one so near; for the border itself (mark
    `k` of its row, none: a new one) where it makes the section before it as long as it was another time; else a whole second."""
    found = sections(wishes)
    if what != "section":
        there = [x for one in found for x in (one.start, one.end)]
    else:
        before = next((one for one in found if (one.start < t < one.end if k is None else one.mark == k - 1)), None)
        there = [before.start + one.end - one.start for one in found if before and one.letter == before.letter and one.mark not in (before.mark, k)]
    near = min((x for x in there if math.isfinite(x)), key=lambda x: abs(x - t), default=None)
    return near if near is not None and abs(near - t) <= reach else float(round(t))


def letters(wishes: Wishes, k: int) -> tuple[list[str], str | None]:
    """What section mark `k` can be: the letters of the others, in their order, and the one that would be new; none if all are taken."""
    row = wishes.row("section")
    others = list(dict.fromkeys(str(mark.value) for i, mark in enumerate(row.marks if row else ()) if i != k and mark.value is not None))
    return others, next((letter for letter in LETTERS if letter not in others), None)


def _came(wishes: Wishes, t: float) -> tuple[float, Section] | None:
    """How long (s) before a moment the same was there first, and the first time of the section; none if it is no return."""
    for one in sections(wishes):
        if one.first is not None and one.start - SAME <= t < one.end - SAME:
            base = max((x for x in times(one) if x <= t + SAME), default=one.start)
            shift = base - one.first.start
            return (shift, one.first) if t - shift < one.first.end - SAME else None
    return None


def _within(room: tuple[float, float], one: Section) -> tuple[float, float]:
    """What of a mark's room lies in a section."""
    low, high = max(room[0], one.start), min(room[1], max(one.start, one.end - NEAR))
    if low > high:
        low = high = min(max(room[0], one.start), one.end)
    return low, high


def _added(wishes: Wishes, row: Row, mark: Mark, shift: float = 0.0) -> Place:
    row = wishes.row(row.what, row.lane) or row
    row = replace(row, marks=(*row.marks, mark))
    return Place(wishes.put(row), row.what, row.lane, row.marks.index(mark), shift)
