"""A song as what one wishes of a walk that mixes parts: *Like a song…* (M57).

The walk is then as long as the song, and does what the song does, played by others. All of it is marks (`wishes`), which can be changed by hand.
`TAKES` says what can be taken over. Everything is read from bar to bar, in blocks of four bars from the start of each section (`Outline`):

    sections    a mark for each, with its letter
    chords      as they are written (`song_rounds.of_bars`), one mark a section, or one for each 64 bars of it
    key         one mark: the key in which most of its chords lie
    tempo       the song's, and a mark where it is 4 % faster or slower
    loudness    of the whole walk: that of the lanes that play in the block (`song_level`); a mark where it is 2 dB away
    rests       nobody, for a lane that plays in less than 35 % of the block's beats, or 14 dB softer than it usually does in this song and in others
    busy        its rank among all places where that part plays (`Material.busy`); a mark where it is 0.15 away
    who         the instrument that leads, for the tune; for the harmony the one that is heard over the others
    ending      not a mark but the walk's *Fade out*: for how many bars the song fades

**What comes back** (`sections`) brings its marks along, so inside a return only what differs from the first time is written. For its chords that is
so if they would be right in 10 % more of the beats.

**How well a song can be followed** (`how_well`) is told beforehand, for all songs at once: with s_b the mean, over the five other songs that do it best,
of how much of a place of theirs is on the chords of block b, moved by a few semitones at the most, and w the share of the song's beats at which the
chords are written right,

    h = w · (Σ_b n_b s_b) / Σ_b n_b ,

n_b: the half bars of the block that have a chord. It foretells for how much of the time the walk's harmony has the song's chord. No Qt.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
from numba import njit

from .analysis.harmony import NONE
from .analysis.song_rounds import of_bars
from .lanes import FOUR
from .parts import PARTS
from .parts.instruments import INSTRUMENTS
from .parts_choice import KEY_COST
from .parts_walk import Material
from .sections import EPS
from .sections import NEAR as AS_LONG
from .song_level import SongLevel
from .wishes import LIMITS, Like, Mark, Row, Wishes
from .written_chords import BAR, MOST, by_the_beat

TAKES = ("section", "chords", "key", "tempo", "loudness", "rests", "busy", "who", "ending")
BLOCK = 4 * BAR             # beats that are told as one
LOUD_STEP, BUSY_STEP, TEMPO_STEP = 1.0, 0.15, 0.04      # a mark is written where the one that holds is further off
BETTER = 0.1                # the share of the beats that chords of its own must have right beyond those of the first time, for a return to have them
OVER = 6.0                  # dB: an instrument that is no softer than the whole harmony by more is heard over the others
HEARD = 0.65                # … if it plays in so much of a block
FADED = (0, 2, 4, 8, 16)    # bars: what a walk can fade over
QUIET = 9.0                 # dB: from the last bar on that is not so much softer than the song, it fades
SONGS = 5                   # `how_well`: so many songs should be able to do it
FOLLOW = 1.0                # how much the marks count at first (`Wishes.follow`): as much as they can


class Passage(NamedTuple):
    """A section, from bar to bar."""
    letter: str
    row: int
    beats: int


@dataclass(frozen=True)
class Outline:
    m: Material
    song: int                           # its number there
    passages: tuple[Passage, ...]

    @property
    def row(self) -> int:
        """Where the walk that is like it begins."""
        return self.passages[0].row

    @property
    def end(self) -> int:
        last = self.passages[-1]
        return last.row + last.beats

    @property
    def seconds(self) -> float:
        return self.at(self.end)

    @property
    def track_id(self) -> int:
        return int(self.m.track_ids[self.song])

    def at(self, row: int) -> float:
        """When a beat comes, in the walk (s)."""
        t = self.m.times[row] if row < self.end else self.m.ends[row - 1]
        return round(float(t - self.m.times[self.row]), 3)

    @cached_property
    def key(self) -> int:
        """0–11, of the whole song."""
        a, b = (self.m.offsets[self.song + k:self.song + k + 1].astype(int) for k in (0, 1))
        return int(self.m.keys(a, b)[0].argmax())

    @cached_property
    def blocks(self) -> list[list[tuple[int, int]]]:
        """(row, beats) of each block of each passage. The last one is longer or shorter, but never a stump."""
        out = []
        for _, row, beats in self.passages:
            starts = [row + BLOCK * k for k in range(max(1, round(beats / BLOCK)))]
            out.append([(a, b - a) for a, b in zip(starts, [*starts[1:], row + beats])])
        return out

    @cached_property
    def level(self) -> SongLevel:
        return SongLevel(self.m, self.row, self.end)


def outline(m: Material, song: int, parts: Iterable[tuple[str, int, int]]) -> Outline | None:
    """The sections of a song, given as (letter, first beat in the song, beats): from bar to bar, each up to the next. None if it has no two bars
    of four beats that are heard."""
    o, end = int(m.offsets[song]), int(m.offsets[song + 1])
    bars = o + np.flatnonzero((m.place[o:end] == 0) & (m.group[o:end] == BAR) & m.audible[o:end])
    bars = bars[bars + BAR <= end]
    found = [(letter, inside) for letter, start, beats in parts for inside in [bars[(bars >= o + start) & (bars < o + start + beats)]] if len(inside) > 1]
    if not found:
        return None
    ends = [*(int(inside[0]) for _, inside in found[1:]), int(found[-1][1][-1]) + BAR]
    return Outline(m, song, tuple(Passage(letter, int(inside[0]), b - int(inside[0])) for (letter, inside), b in zip(found, ends)))


# --- as marks -----------------------------------------------------------------------------------

def as_wishes(o: Outline, take: Collection[str] = TAKES, keep: Collection[str] = (), back: str = "variation") -> Wishes:
    """What the song does, as marks. `keep`: the lanes that it plays itself, which need none; the walk then has its beats, and its key."""
    whole = "rest" in keep                                      # (its own harmony: nothing is to be asked of it)
    rows = [_sections(o) if "section" in take else None,
            Row("key", (Mark(0.0, o.key),)) if ("key" in take or (keep and "chords" in take)) and not whole else None,
            _chords(o, "section" in take) if "chords" in take and not whole else None]
    write = _Writer(o, "section" in take)
    if "tempo" in take and not keep:
        rows.append(write.row("tempo", "", lambda a, n: _tempo(o, a, n), TEMPO_STEP))
    if "loudness" in take:
        fading = o.end - fades(o) * BAR if "ending" in take else o.end
        rows.append(write.row("loudness", "", lambda a, n: _loudness(o, a, n), LOUD_STEP, 0.0, before=fading))
    for lane in PARTS:
        if lane in keep:
            continue
        if "rests" in take or "who" in take:
            rows.append(write.row("who", lane, lambda a, n, lane=lane: _who(o, lane, a, n, "rests" in take, "who" in take)))
        if "busy" in take and lane in o.m.begins:
            rows.append(write.row("busy", lane, lambda a, n, lane=lane: None if o.level.rests(lane, a, n) else round(
                float(o.m.busy(np.array([a]), n, lane)[0]), 2), BUSY_STEP))
    out = Wishes((), o.seconds, FOLLOW, back, Like(o.track_id, round(float(o.m.times[o.row]), 3), tuple(lane for lane in PARTS if lane in keep)))
    for row in rows:
        if row is not None and row.marks:
            out = out.put(row)
    return out


def _within(what: str, value: float) -> float:
    low, high = LIMITS[what]
    return float(min(max(value, low), high))


def _sections(o: Outline) -> Row:
    return Row("section", tuple(Mark(o.at(p.row), p.letter) for p in o.passages))


def _tempo(o: Outline, row: int, beats: int) -> float:
    """In whole beats a minute: the song's, where it is no further from it than `TEMPO_STEP`. (That of its first bars would be off by some, and a
    walk that is 3 % slower has a bar less in each section.)"""
    here, song = (60 * n / float(o.m.ends[a + n - 1] - o.m.times[a]) for a, n in ((row, beats), (o.row, o.end - o.row)))
    return _within("tempo", round(song if _near("tempo", here, song, TEMPO_STEP) else here))


def _loudness(o: Outline, row: int, beats: int) -> float | None:
    """In whole dB; None where nobody plays."""
    db = o.level.db(row, beats)
    return None if db is None else _within("loudness", round(db))


def _who(o: Outline, lane: str, row: int, beats: int, rests: bool, names: bool) -> str | None:
    """Who plays a lane in a block: "" nobody, None: it is not said."""
    if names and lane == "voice" and (leads := max(o.m.leads, key=lambda name: float(o.m.leading(np.array([row]), beats, name)[0]), default=None)):
        if float(o.m.leading(np.array([row]), beats, leads)[0]) >= 0.5:
            return leads
    if o.level.rests(lane, row, beats):
        return "" if rests else None
    if not names or lane not in ("rest", "voice"):
        return None
    return lane if lane == "voice" else _over_the_others(o, row, beats)


def _over_the_others(o: Outline, row: int, beats: int) -> str | None:
    m, at = o.m, np.array([row])
    there = {name: m.part_db(row, beats, name) for name in INSTRUMENTS if name != "percussion" and name in m.level and m.plays(at, beats, name)[0] >= HEARD}
    best = max(there, key=lambda name: there[name], default=None)
    return best if best is not None and there[best] >= m.part_db(row, beats, "rest") - OVER else None


class _Writer:
    """Writes a row from what each block is to say. What a return says by itself, as its first time did, is not written again; and what is written in
    one holds to its end only (`sections`)."""

    def __init__(self, o: Outline, returns: bool):
        self.o, self.returns = o, returns

    def row(self, what: str, lane: str, value, step: float = 0.0, free: float | None = None, before: int | None = None) -> Row:
        """`value(row, beats)`: what a block says; `step`: how far it may be from what holds already; `free`: what the row says without a mark;
        `before`: from this beat of the song on nothing is written."""
        o, marks, plain = self.o, [], free                      # (what the row says without the marks written in returns)
        firsts: dict[str, tuple[float, list[tuple[float, float | str | None]]]] = {}       # letter -> (its first time's s, [(s from its start, what it says)])
        for passage, blocks in zip(o.passages, o.blocks):
            start, first = o.at(passage.row), firsts.get(passage.letter) if self.returns else None
            said: list[tuple[float, float | str | None]] = []
            now, came = plain, None
            for row, beats in blocks:
                if before is not None and row >= before:
                    break
                t, here = o.at(row), value(row, beats)
                if first is not None:                           # (a return that lasts longer begins the first time anew)
                    times, since = divmod(t - start + NEAR, first[0]) if first[0] > 0 else (0, 0.0)
                    k = max((k for k, (at, _) in enumerate(first[1]) if at <= since), default=0)
                    if (times, k) != came and first[1]:
                        came, now = (times, k), first[1][k][1]
                        plain = now
                if not _near(what, here, now, step):
                    marks.append(Mark(t, here))
                    now, plain = here, here if first is None else plain
                if not said or said[-1][1] != now:
                    said.append((t - start, now))
            lasts = o.at(passage.row + passage.beats) - start
            if first is not None and first[1]:                  # (a change of the first time that comes just before the return ends holds on)
                times, since = divmod(lasts, first[0])
                since = first[0] if times and since < AS_LONG else since
                plain = [value for at, value in first[1] if at < since - EPS / 2 or not at][-1]
            firsts.setdefault(passage.letter, (lasts, said))
        return Row(what, tuple(marks), lane)


NEAR = 0.7                  # s: so near the marks of a return are to those of its first time, as the beats of a song are not all alike


def _near(what: str, a: float | str | None, b: float | str | None, step: float) -> bool:
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(float(np.log2(a / b))) <= np.log2(1 + step) if what == "tempo" else abs(a - b) <= step


# --- its chords ---------------------------------------------------------------------------------

Texts = list[tuple[int, str | None]]                            # [(beats from the start of a stretch, the chords from there on)]


def _written(o: Outline, returns: bool = True) -> Iterator[tuple[int, int, Texts, bool]]:
    """The song from stretch to stretch: (row, beats, its chords as the marks say them, whether they have to be said there)."""
    first: dict[str, tuple[Texts, int]] = {}
    for letter, row, beats in o.passages:
        if letter not in first or not returns:
            first[letter] = _texts(o, row, beats), beats
            yield row, beats, first[letter][0], True
            continue
        said, period = first[letter]
        for at in range(0, beats, period):                      # (it begins the first time anew if it lasts longer)
            n = min(period, beats - at)
            own = _texts(o, row + at, n) if n >= 2 * BAR else said
            better = _right(o, own, row + at, n) > _right(o, said, row + at, n) + BETTER
            yield row + at, n, own if better else said, better


def _chords(o: Outline, returns: bool = True) -> Row | None:
    marks = [Mark(o.at(row + at), text) for row, _, texts, new in _written(o, returns) if new for at, text in texts]
    return Row("chords", tuple(marks)) if any(mark.value for mark in marks) else None


def _texts(o: Outline, row: int, beats: int) -> Texts:
    """The chords of a passage, as if in C major or A minor, a text for each `MOST` bars; None where there are none."""
    most = MOST * BAR
    starts = [at for at in range(0, beats, most) if at == 0 or beats - at >= 2 * BAR]
    out = []
    for at, end in zip(starts, [*starts[1:], beats]):
        chords = _moved(o.m.chord[row + at:row + at + (end - at) // BAR * BAR], -o.key)
        out.append((at, of_bars(chords.reshape(-1, BAR))))
    return out


def _moved(chords: np.ndarray, up: int) -> np.ndarray:
    return np.where(chords == NONE, NONE, (chords % 12 + up) % 12 + chords // 12 * 12)


def _said(o: Outline, texts: Texts, beats: int) -> np.ndarray:
    """(beats,) the chords of such texts, as they sound in the song."""
    out = np.full(beats, NONE)
    for at, text in texts:
        if at < beats:
            chords = by_the_beat(text) if text else np.array([NONE])
            out[at:] = chords[np.arange(beats - at) % len(chords)]
    return _moved(out, o.key)


def _right(o: Outline, texts: Texts, row: int, beats: int) -> float:
    """The share of the beats with a chord at which these texts have it."""
    chords = o.m.chord[row:row + beats]
    known = chords != NONE
    return float((_said(o, texts, beats) == chords)[known].mean()) if known.any() else 1.0


def written_right(o: Outline) -> float:
    """The same for the whole song and its marks; 0 if it has none."""
    found = [(int((o.m.chord[row:row + beats] != NONE).sum()), _right(o, texts, row, beats)) for row, beats, texts, _ in _written(o)]
    known = sum(count for count, _ in found)
    return sum(count * right for count, right in found) / known if known else 0.0


# --- how it ends --------------------------------------------------------------------------------

def fades(o: Outline) -> int:
    """For how many bars the song fades at its end, as near as a walk can."""
    power = o.m._mean("power", "", np.arange(o.row, o.end - BAR + 1, BAR), BAR)
    loud = np.flatnonzero(power >= power.mean() * 10 ** (-QUIET / 10))
    bars = len(power) - 1 - int(loud[-1]) if len(loud) else 0
    return min(FADED, key=lambda n: abs(n - bars))


# --- how well it can be followed ----------------------------------------------------------------

def how_well(m: Material, pool: np.ndarray, outlines: Mapping[int, Outline], keys: int = 2) -> dict[int, float]:
    """{song: h} for some songs, followed by those of the pool (songs,), each moved by up to `keys` semitones; NaN for one without chords."""
    if not outlines:
        return {}
    halves = np.arange(0, BLOCK, BAR // 2)
    starts, _ = m.windows(BLOCK)
    starts = starts[pool[m.song[starts]] & (m.plays(starts, BLOCK, "rest") >= FOUR["rest"].needs[0])]
    rows, whose = [], []
    for song, o in outlines.items():
        mine = [row for passage in o.passages for row in range(passage.row, passage.row + passage.beats - BLOCK + 1, BLOCK)] or [o.row]
        rows += [row for row in mine if row + BLOCK <= m.offsets[song + 1]]
        whose += [song] * (len(rows) - len(whose))
    rows, whose = np.array(rows, int), np.array(whose, int)
    if not len(rows) or not len(starts):
        return dict.fromkeys(outlines, float("nan"))
    chances = m.chances[:, :NONE]
    both = (chances + np.concatenate([chances[1:], chances[-1:]])) / 2                     # (of half a bar that begins there)
    theirs = both[starts[:, None] + halves].reshape(len(starts), -1).astype(np.float32)
    asked = np.eye(NONE + 1, dtype=np.float32)[m.chord[rows[:, None] + halves]][:, :, :NONE]
    known = asked.sum((1, 2))
    asked /= np.maximum(known, 1)[:, None, None]
    best = np.zeros(len(rows), np.float32)
    for up in range(-keys, keys + 1):
        turned = np.concatenate([np.roll(asked[..., :12], up, -1), np.roll(asked[..., 12:], up, -1)], -1).reshape(len(rows), -1)
        for k in range(0, len(rows), MANY):
            found = _of_the_best(theirs @ turned[k:k + MANY].T, m.song[starts], m.name, m.name[whose[k:k + MANY]], SONGS)
            best[k:k + MANY] = np.maximum(best[k:k + MANY], found - KEY_COST * abs(up))
    total, count = (np.bincount(whose, x, len(m.track_ids)) for x in (best * known, known))
    return {song: written_right(o) * float(total[song] / count[song]) if count[song] else float("nan") for song, o in outlines.items()}


MANY = 1024                 # blocks looked for at once


@njit(cache=True, nogil=True)
def _of_the_best(on, song, name, own, songs):
    """(blocks,) the mean over the `songs` songs that do it best of what their best place has; `on`: (places, blocks), the places song by song (`song`),
    `name`: of each song; `own`: that of the song each block is of, which does not count."""
    places, blocks = on.shape
    best, here = np.zeros((blocks, songs), np.float32), np.zeros(blocks, np.float32)
    for i in range(places):
        for q in range(blocks):
            here[q] = max(here[q], on[i, q])
        if i + 1 < places and song[i + 1] == song[i]:
            continue
        for q in range(blocks):                                 # (that song is done)
            value, here[q] = here[q], 0.0
            if name[song[i]] == own[q]:
                continue
            for k in range(songs):
                if value > best[q, k]:
                    value, best[q, k] = best[q, k], value
    out = np.zeros(blocks, np.float32)
    for q in range(blocks):
        out[q] = best[q].mean()
    return out
