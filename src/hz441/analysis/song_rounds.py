"""Which chords the songs play again and again, and those of a section, as one writes them (`written_chords`; M57).

**A round** is two, four or eight bars whose chords come twice running; each bar has the chord that is there on most of its beats. It is told in C
major or A minor, from the key in which most of the chords around it lie. Where it begins says little, as it goes round, and so does
the key: C F in C major is G C in F major. So those that are the same but for that are one (`_known`). It is written so that as many of its chords as can be
belong to C major or A minor, and if that leaves a choice, as most places have it; and it begins with its home chord if that is in it.

**The chords of a section** (`of_bars`) are written by the half bar. What repeats is written once, also if one chord in ten is otherwise: the
networks that hear the chords miss some, and players vary them. No Qt.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..written_chords import BAR, MOST, written
from .harmony import N_CHORDS, NONE

if TYPE_CHECKING:
    from ..parts_walk import Material

LENGTHS = (2, 4, 8)         # bars
AROUND = 8 * BAR            # beats before the start of a round and after it that tell its key
ALIKE = 0.9                 # what repeats: the share of the half bars that are the same each time
REPEATS = (1, 2, 4, 8, 16)  # bars that something repeats after
HOMES = (0, 21)             # C and Am
OWN = {0: 1.0, 5: 1.0, 7: 1.0, 14: 1.0, 16: 1.0, 21: 1.0, 4: 0.5}      # the chords of C major and A minor, and E, which leads to Am as G does to C


class Round(NamedTuple):
    text: str
    bars: int
    songs: int              # that play it
    places: tuple[int, ...]         # the row at which each of them does so for the first time


def rounds(m: Material, pool: np.ndarray) -> list[Round]:
    """The rounds of the songs in the pool (songs,), those of most songs first."""
    chord, found = most(m.chord), {}
    for bars in LENGTHS:
        rows = np.flatnonzero(m.first & pool[m.song])
        rows = rows[rows + 2 * bars * BAR <= m.offsets[m.song[rows] + 1]]
        seen = chord[rows[:, None] + np.arange(2 * bars) * BAR]
        twice = (seen[:, :bars] == seen[:, bars:]).all(1) & (seen != NONE).all(1)
        for part in range(bars // 2, 0, -1):         # (that of fewer bars is counted there, and one chord alone is none)
            if bars % part == 0:
                twice &= (seen[:, :bars] != np.roll(seen[:, :bars], part, 1)).any(1)
        rows, seen = rows[twice], seen[twice, :bars]
        after = 0
        for row, chords, key in zip(rows.tolist(), seen.tolist(), key_around(m, rows).tolist()):
            if row >= after:
                name = tuple(_moved(c, -key) for c in chords)
                found.setdefault(_known(name), []).append((row, name))
                after = row + bars * BAR
    out = []
    for places in found.values():
        name = _named([name for _, name in places])
        songs: dict[int, int] = {}
        for row, _ in places:
            songs.setdefault(int(m.name[m.song[row]]), row)
        out.append((Round(written([[c] for c in name]), len(name), len(songs), tuple(songs.values())), len(places)))
    return [one for one, _ in sorted(out, key=lambda x: (-x[0].songs, -x[1], x[0].text))]


def most(chord: np.ndarray) -> np.ndarray:
    """(beats,) for the bar that would start at each: the chord on most of its beats, the first of those that are on as many; none only where there is
    no other."""
    at = np.minimum(np.arange(len(chord))[:, None] + np.arange(BAR), max(len(chord) - 1, 0))
    four = np.asarray(chord)[at]
    count = np.where(four == NONE, 0, (four[:, :, None] == four[:, None, :]).sum(2))
    return four[np.arange(len(four)), count.argmax(1)]


def key_around(m: Material, rows: np.ndarray) -> np.ndarray:
    """(rows,) the major key, 0–11, in which most of the chords around each lie."""
    song = m.song[rows]
    a, b = np.maximum(rows - AROUND, m.offsets[song]), np.minimum(rows + AROUND, m.offsets[song + 1])
    return m.keys(a, b).argmax(1)


def _moved(chord: int, up: int) -> int:
    return chord if chord == NONE else (chord % 12 + up) % 12 + chord // 12 * 12


def _known(chords: tuple[int, ...]) -> tuple[int, ...]:
    """The same for all rounds that differ only in where they begin and in their key."""
    turns = (chords[k:] + chords[:k] for k in range(len(chords)))
    return min(tuple(_moved(c, -turn[0] % 12) for c in turn) for turn in turns)


def _named(places: list[tuple[int, ...]]) -> tuple[int, ...]:
    """How a round is written that songs have so."""
    there = Counter(map(_from_home, places))
    written_so = {_from_home(tuple(_moved(c, up) for c in places[0])) for up in range(12)}
    return max(sorted(written_so), key=lambda name: (sum(OWN.get(c, 0.0) for c in name), there[name]))


def _from_home(chords: tuple[int, ...]) -> tuple[int, ...]:
    """The round begun with its home chord, C or else A minor, where that comes from another and stays longest; or as it is."""
    turns = [chords[k:] + chords[:k] for k in range(len(chords))]
    home = next((home for home in HOMES if home in chords), None)
    turns = [turn for turn in turns if turn[0] == home != turn[-1]] or [chords]
    return max(turns, key=lambda turn: (next((k for k, c in enumerate(turn) if c != turn[0]), len(turn)), tuple(-c for c in turn)))


def of_bars(chords: np.ndarray) -> str | None:
    """What is written for some bars of a song (bars, beats): None if they have no chord."""
    halves = np.array([[_half(bar[:BAR // 2]), _half(bar[BAR // 2:])] for bar in np.asarray(chords)[:MOST].tolist()], np.int64).reshape(-1, 2)
    if (halves == NONE).all():
        return None
    for n in REPEATS:
        if 2 * n <= len(halves):
            usual = np.array([[_half(halves[k::n, half].tolist()) for half in (0, 1)] for k in range(n)])
            if (usual[np.arange(len(halves)) % n] == halves).mean() >= ALIKE:
                halves = usual
                break
    return written([_bar(bar) for bar in halves.tolist()])


def _half(chords: Iterable[int]) -> int:
    known = [c for c in chords if c != NONE]
    return max(known, key=known.count) if known else NONE


def _bar(halves: Sequence[int]) -> tuple[int, ...]:
    """One chord if both halves have the same, or if one of them has none."""
    known = [c for c in halves if c != NONE] or [NONE]
    return (known[0],) if len(set(known)) == 1 else tuple(halves)


class Stretch(NamedTuple):
    """A section of a song."""
    letter: str
    start: float            # s
    end: float
    text: str               # its chords, as if in C major or A minor


def of_sections(m: Material, i: int, parts: Iterable[tuple[str, int, int]]) -> tuple[int, list[Stretch]]:
    """The key of song i, 0–11, and the chords of its sections, (letter, first beat, beats) each; without those that have none, or no whole bar of
    four beats."""
    o, end = int(m.offsets[i]), int(m.offsets[i + 1])
    key, out = int(m.keys(np.array([o]), np.array([end]))[0].argmax()), []
    for letter, start, beats in parts:
        rows = np.arange(o + start, min(o + start + beats, end - BAR + 1))
        bars = rows[(m.place[rows] == 0) & (m.group[rows] == BAR)]
        text = of_bars(_all_moved(m.chord[bars[:, None] + np.arange(BAR)], -key))
        if text is not None:
            out.append(Stretch(letter, float(m.times[o + start]), float(m.ends[o + start + beats - 1]), text))
    return key, out


def _all_moved(chords: np.ndarray, up: int) -> np.ndarray:
    return np.array([_moved(c, up) for c in range(N_CHORDS)])[chords]
