"""What is known of the songs that a mixed walk could be like (`like_song`; M57): their sections, and how well the others can follow each.

Found in the thread in which walks are planned, `SLICE` songs at a time, and a slice is only asked for once the one before is done: so a walk that plays
is planned on in between, however many songs there are. What was found is kept until the walk has other songs, or they were heard again.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..like_song import Outline, as_wishes, fades, how_well, outline
from ..wishes import Wishes

SLICE = 10                  # songs: a third of a second among some 300, seven times as long among 2000


class LikeSong(NamedTuple):
    track_id: int
    artist: str
    title: str
    seconds: float
    well: float                                 # for how much of the time its harmony can be had (`how_well`); NaN: it has none
    passages: tuple[tuple[str, float], ...]     # its sections: the letter, how long it lasts (s)


class LikeSongs(QObject):
    changed = Signal()                          # more songs are known
    written = Signal(int, object, int)          # what was asked for with `write`: the song, its wishes (None: it cannot be had), the bars it fades over

    def __init__(self, planner, walk: Callable[[], tuple | None], keys: Callable[[], int], parent=None):
        """`planner.ask` and its `answered`, as in `walks_panel`; `walk()`: the space of the walk's songs, all tracks, and the ids of those that may
        play (None: all); `keys()`: by how many semitones a piece may be moved."""
        super().__init__(parent)
        self.planner, self._walk, self._keys = planner, walk, keys
        self.songs: list[LikeSong] = []
        self.left: list[int] | None = None      # the songs (track ids) that are not known yet; none: not even which there are
        self._key: tuple | None = None
        self._asked = self._wanted = False
        planner.answered.connect(self._answer)

    def begin(self) -> None:
        """Find out about the songs, or go on with it."""
        walk = self._walk()
        if walk is None:
            return
        emb, _, pool = walk
        key = id(emb), None if pool is None else frozenset(pool), self.planner.read, self._keys()
        if key != self._key:
            self._key, self.songs, self.left, self._asked = key, [], None, False
        self._wanted = True
        self._go_on()

    def rest(self) -> None:
        """Nobody looks: no more is asked for."""
        self._wanted = False

    def _go_on(self) -> None:
        walk = self._walk()
        if self._asked or not self._wanted or self.left == [] or walk is None:
            return
        emb, tracks, pool = walk
        some, keys, self._asked = self.left and self.left[:SLICE], self._keys(), True
        self.planner.ask((self, self._key, some and tuple(some)), emb, tracks, (lambda m: _which(m, tracks, pool)) if some is None else (
            lambda m: _about(m, emb, tracks, pool, some, keys)))

    def write(self, track_id: int, take: Collection[str], keep: Collection[str], back: str) -> None:
        """Ask for what this song does as wishes (`written` follows)."""
        if walk := self._walk():
            emb, tracks, _ = walk
            self.planner.ask((self, None, track_id), emb, tracks, lambda m: _written(m, emb, track_id, take, keep, back))

    def _answer(self, what, answer) -> None:
        who, key, about = what if isinstance(what, tuple) and len(what) == 3 else (None, None, None)
        if who is not self:
            return
        if key is None:
            self.written.emit(about, *(answer or (None, 0)))
        elif key == self._key:                                  # (else: other songs by now)
            self._asked = False
            if self.left is None:
                self.left = answer or []
            else:
                self.left = self.left[len(about or ()):]
                self.songs += answer or []
            self.changed.emit()
            self._go_on()


def _outline(m, emb, i: int) -> Outline | None:
    from ..analysis.structure import track_structure
    return outline(m, i, [(part.label, int(part.start), int(part.beats)) for part in track_structure(emb, int(m.track_ids[i])).parts])


def _which(m, tracks, pool: Iterable[int] | None) -> list[int]:
    """The songs (track ids) a walk could be like, as people are used to see them."""
    ids = [int(tid) for tid in m.track_ids[m.songs(pool)] if int(tid) in tracks]
    return sorted(ids, key=lambda tid: ((tracks[tid].artist or "").casefold(), (tracks[tid].title or "").casefold()))


def _about(m, emb, tracks, pool: Iterable[int] | None, some: Iterable[int], keys: int) -> list[LikeSong]:
    found = {i: o for i in (int(np.flatnonzero(m.track_ids == tid)[0]) for tid in some) if (o := _outline(m, emb, i)) is not None}
    well, out = how_well(m, m.songs(pool), found, keys), []
    for i, o in found.items():
        track = tracks[o.track_id]
        out.append(LikeSong(o.track_id, track.artist or "", track.title or "", o.seconds, well[i], tuple(
            (p.letter, o.at(p.row + p.beats) - o.at(p.row)) for p in o.passages)))
    return out


def _written(m, emb, track_id: int, take: Collection[str], keep: Collection[str], back: str) -> tuple[Wishes, int] | None:
    o = _outline(m, emb, int(np.flatnonzero(m.track_ids == track_id)[0]))
    return None if o is None else (as_wishes(o, take, keep, back), fades(o) if "ending" in take else 0)
