"""The sections of a walk that mixes parts, and what comes back with them (M57).

The row *section* of the wishes (`wishes`) names stretches of the walk by letters. A letter that was there before comes back, and with it
what was wished in its **first time**: a chorus that is asked to be loud is loud each time. So the marks of the other rows are written
once and mean more than they say. `unfolded` writes them out:

- Where a section returns, every row says what it said when the letter's first time began, and its marks inside that first time come again,
  as long after the start. A return that lasts longer than the first time begins it anew.
- A mark that is stored inside a return, or that says `here`, holds in that section only: at its end the row goes back to what it would
  say without it.
- After a return, in a section that is new, things go on as they are, as after any other mark.
- A glide that runs across a border between sections belongs to the whole walk: nothing is written into it.

**On which beat.** A return with the pieces of the first time, or some like them, is to be as long as that, to the beat, or the chorus would
lose a bar because its moment was rounded otherwise. (Not if another tempo is asked for: then it is as long in seconds.) `ties` say so: the moment t falls as many beats after another as two earlier ones lie apart (`falls`). The pieces that come
back: `parts_returns`. No Qt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import NamedTuple

from .wishes import Mark, Row, Wishes

NEAR = 1.0          # s: two marks of a row are no nearer than this, and a return that differs by less is as long as the first time
OFTEN = 8.0         # s: a return that begins its first time anew again and again does so on the beat once for each so many of its length
EPS = 1e-3          # s: so much before a border something can end that begins otherwise after it


@dataclass(frozen=True)
class Section:
    letter: str
    start: float                        # s
    end: float                          # s; infinite: nothing says where it ends
    mark: int                           # which mark of the row begins it
    first: Section | None = None        # the first time of its letter; none: this is it


class Tie(NamedTuple):
    """A moment falls as long after `base`, in beats, as `at` after `start`."""
    base: float
    at: float
    start: float


class Origin(NamedTuple):
    """Where a mark of an unfolded row comes from."""
    mark: int                           # which mark of the row as it was written; −1: from none, the walk is free there
    kind: str                           # own: it is that mark; copy: the same in a return; set: what that mark says is said again


@dataclass(frozen=True)
class Unfolded:
    """Wishes in which every return is written out."""
    wishes: Wishes
    sections: tuple[Section, ...] = ()
    ties: Mapping[float, Tie] = field(default_factory=dict)             # moment (s) -> what it goes by
    origins: Mapping[tuple[str, str], tuple[Origin, ...]] = field(default_factory=dict)        # of each mark of each row
    only: Mapping[tuple[str, str], tuple[bool, ...]] = field(default_factory=dict)      # which marks of each row, as written, stay in their section

    def origin(self, row: Row, k: int) -> Origin:
        """Where mark k of one of these rows comes from."""
        return self.origins[row.what, row.lane][k] if (row.what, row.lane) in self.origins else Origin(k, "own")

    def key(self, row: Row, k: int, before: Callable[[int], int | None]) -> int | None:
        """`Row.key`; one that comes back is the one that it was, whatever comes before it now."""
        own = self._own(row, k)
        if own != k:
            return self.key(row, own, before) if own >= 0 else None
        value = row.number(k)
        if value is not None and row.marks[k].step:
            last = self.key(row, k - 1, before) if k else None
            last = before(k) if last is None else last
            value = None if last is None else value + last
        return None if value is None else int(value) % 12

    def _own(self, row: Row, k: int) -> int:
        """The mark of an unfolded row that mark k repeats; itself if it repeats none."""
        mark, kind = self.origin(row, k)
        if kind == "own" or mark < 0:
            return k if kind == "own" else -1
        return next((i for i in range(len(row.marks)) if self.origin(row, i) == (mark, "own")), -1)


def sections(wishes: Wishes) -> tuple[Section, ...]:
    row, first, out = wishes.row("section"), {}, []
    marks = row.marks if row is not None else ()
    for k, mark in enumerate(marks):
        if mark.value is not None:
            end = marks[k + 1].at if k + 1 < len(marks) else wishes.length or math.inf
            letter = str(mark.value)
            one = Section(letter, mark.at, max(end, mark.at), k, first.get(letter))
            first.setdefault(letter, one)
            out.append(one)
    return tuple(out)


def times(one: Section) -> list[float]:
    """When a return begins its first time (s): at its start, and again after as long as that lasted, if there is so much left. In a walk
    without an end the last one comes once."""
    first = one.first
    if first is None or first.end <= first.start:
        return []
    period, out = first.end - first.start, [one.start]
    while math.isfinite(one.end) and one.end - out[-1] - period > NEAR:
        out.append(out[-1] + period)
    return out


def falls(t: float, fell: Mapping[float, int], ties: Mapping[float, Tie], nearest: Callable[[float], int]) -> int:
    """The beat on which a moment (s) falls: where it fell, or as its tie says, or the nearest."""
    if t in fell:
        return fell[t]
    if t not in ties:
        return nearest(t)
    base, at, start = (falls(x, fell, ties, nearest) for x in ties[t])
    return base + at - start


@lru_cache(64)
def unfolded(wishes: Wishes) -> Unfolded:
    found = sections(wishes)
    if not found:
        return Unfolded(wishes)
    ties: dict[float, Tie] = {}
    rows, origins, only = [], {}, {}
    for row in wishes.rows:
        if row.what != "section" and row.marks:
            home = [next((one for one in found if one.start <= mark.at < one.end), None) for mark in row.marks]
            only[row.what, row.lane] = tuple(_only(row, home))
            marks, origins[row.what, row.lane] = _written_out(row, found, ties, home, only[row.what, row.lane], wishes.length)
            row = replace(row, marks=marks)
        rows.append(row)
    out = replace(wishes, rows=tuple(rows))
    for one in found:
        starts, tied, first = times(one), 0, one.first or one
        length = first.end - first.start
        for a, b in zip(starts, [*starts[1:], one.end]):
            if wishes.back == "new" or not _as_fast(out.row("tempo"), a, first.start, min(length, b - a)):
                ties = {t: tie for t, tie in ties.items() if tie.base != a}
            elif abs(a + length - b) <= NEAR and tied < max(1, length // OFTEN):
                ties[b], tied = Tie(a, first.end, first.start), tied + 1
            else:                                               # (by the clock again: what a bar's rounding adds must not pile up)
                tied = 0
    return Unfolded(out, found, ties, origins, only)


def _written_out(row: Row, found: tuple[Section, ...], ties: dict[float, Tie], home: list[Section | None], only: tuple[bool, ...],
                 length: float | None) -> tuple[tuple[Mark, ...], tuple[Origin, ...]]:
    """The marks of a row with those that come back among them, and where each is from. `home`: the section of each, `only`: whether it
    stays there, `length`: the walk's."""
    out = {mark.at: (mark, Origin(k, "own")) for k, mark in enumerate(row.marks) if not only[k]}
    usual = replace(row, marks=tuple(mark for mark, _ in out.values()))
    through = [(a.at, b.at) for k, (a, b) in enumerate(zip(usual.marks, usual.marks[1:])) if usual.glides(k) and any(a.at < one.start < b.at for one in found)]

    def write(at: float, mark: Mark, came: Origin) -> None:
        if at not in out and not any(a < at < b for a, b in through):
            out[at] = replace(mark, at=at), came

    def arrive(at: float, mark: Mark, came: Origin) -> None:
        """A glide ends where a return does: there, or just before if what comes next begins otherwise."""
        if at not in out:
            out[at] = replace(mark, at=at, glide=False), came
        elif out[at][0].value != mark.value:
            out[at - EPS] = replace(mark, at=at - EPS, glide=False), came
            ties[at - EPS] = Tie(at, 0.0, 0.0)

    # In their order: what a return says is what its first time said, which may follow a return itself.
    returns = [(base, min(one.end, base + first.end - first.start), first) for one in found for first in [one.first or one] for base in times(one)]
    arrival = None
    for (base, end, first), after in zip(returns, [*(base for base, _, _ in returns[1:]), None]):
        write(base, *_state(row, out, first.start))
        if arrival:
            arrive(base, *arrival)
        for at, (mark, came) in list(out.items()):
            here = base + (at - first.start)
            if first.start < at < first.end and here < end - EPS / 2:              # (what would come just as it ends, does not)
                write(here, mark, came._replace(kind="copy"))
                ties.setdefault(here, Tie(base, at, first.start))
        # (a glide goes on to the end of the first time, or to where this one is cut short)
        mark, came = out[max(at for at in out if at < end)]
        arrival = _state(row, out, first.start + (end - base), arriving=True) if mark.glide and mark.at >= base and came.kind != "own" else None
        if arrival and after != end:
            arrival = arrive(end, *arrival)
    plain = dict(out)
    for k, (mark, there) in enumerate(zip(row.marks, home)):
        if there is not None and only[k]:
            for at in [at for at, (_, came) in out.items() if abs(at - mark.at) < NEAR and there.start <= at < there.end and came.kind != "own"]:
                del out[at]
            out[mark.at] = mark, Origin(k, "own")
    for one in found:
        last = max((at for at in out if one.start <= at < one.end), default=None)
        if last is not None and one.end not in out and one.end < (length or math.inf) and out[last][1].kind == "own" and only[out[last][1].mark]:
            out[one.end] = _state(row, plain, one.end)
    kept: list[tuple[Mark, Origin]] = []
    for at in sorted(out):
        (mark, came), (last, was) = out[at], kept[-1] if kept else (Mark(0.0), Origin(-1, "own"))
        same = (mark.value, mark.along, mark.step, mark.glide) == (last.value, last.along, last.step, False)
        # (a round goes on in a return where it did in the first time, not where it has got to)
        anew = row.what == "chords" and mark.value is not None and any(one.first and one.start <= at < one.end for one in found)
        if came.kind == "own" or last.glide or not same or anew or (mark.step and came.mark != was.mark):
            kept.append((mark, came))
    return tuple(mark for mark, _ in kept), tuple(came for _, came in kept)


def _only(row: Row, home: list[Section | None]) -> list[bool]:
    """Which marks hold in their section only: those that say so, and those in a return, unless a glide comes in from another section
    or goes out to one."""
    out = [one is not None and (mark.here or one.first is not None) for mark, one in zip(row.marks, home)]
    rest = [k for k, mark in enumerate(row.marks) if not (out[k] and mark.here)]
    plain = replace(row, marks=tuple(row.marks[k] for k in rest))
    for i, (k, after) in enumerate(zip(rest, rest[1:])):
        if plain.glides(i) and home[k] != home[after]:
            out[k] = out[after] = False
    return out


def _as_fast(row: Row | None, a: float, b: float, length: float) -> bool:
    """Whether the tempo asked for is the same for so long (s) from two moments on."""
    if row is None:
        return True
    # Just after each mark: how long after its start one lies in a return is only as exact as numbers are.
    changes = {mark.at - start for start in (a, b) for mark in row.marks if start < mark.at < start + length - EPS / 2}
    probes = [0.0, *(t + 0.6 * EPS for t in changes), length - 2 * EPS]
    there = [[None if k < 0 else row.number(k, start + t) for t in probes for k in [row.before(start + t)]] for start in (a, b)]
    return all(x == y or (x and y and abs(x / y - 1) < 0.01) for x, y in zip(*there))


def _state(row: Row, out: Mapping[float, tuple[Mark, Origin]], t: float, arriving: bool = False) -> tuple[Mark, Origin]:
    """What a row with these marks says at a moment, as a mark that says it from there on; or what it was about to say, `arriving` there."""
    at = sorted(out)
    row = replace(row, marks=tuple(out[x][0] for x in at))
    k = row.before(t - (1e-6 if arriving else 0.0))
    if k < 0:
        return Mark(t), Origin(-1, "set")
    mark = row.marks[k]
    return replace(mark, at=t, value=row.number(k, t) if row.glides(k) else mark.value, glide=row.glides(k)), Origin(
        out[at[k]][1].mark, "copy" if mark.at == t else "set")
