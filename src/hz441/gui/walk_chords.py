"""What the songs of a mixed walk play, for who writes chords for it (`chords_editor`; M57): the rounds that they go through again and again, and the
chords of one song's sections. Both are found in the thread in which walks are planned, which knows the songs already, or reads them now.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..analysis.song_rounds import Round, Stretch, of_sections, rounds


class SongName(NamedTuple):
    track_id: int
    artist: str
    title: str


class SongChords(NamedTuple):
    rounds: list[Round]
    sections: list[Stretch]


class WalkChords(QObject):
    changed = Signal()              # something that was asked for is known now

    def __init__(self, planner=None, walk: Callable[[], tuple | None] = lambda: None, parent=None):
        """`planner.ask` and its `answered`, as in `walks_panel`; `walk()`: the space of the walk's songs, all tracks, and the ids of those that may
        play (None: all)."""
        super().__init__(parent)
        self.planner, self._walk = planner, walk
        self.rounds: list[Round] | None = []            # none: they are being read
        self.songs: list[SongName] = []
        self._of: dict[int, SongChords | None] = {}     # what is known of single songs; none: it is being read
        self._key: tuple | None = None
        if planner is not None:
            planner.answered.connect(self._answer)

    def refresh(self) -> None:
        """Ask for the rounds of the walk's songs, unless they are known."""
        walk = self._walk()
        if walk is None or self.planner is None:
            return
        emb, tracks, pool = walk
        key = id(emb), None if pool is None else frozenset(pool), self.planner.read
        if key != self._key:
            self._key, self.rounds, self.songs, self._of = key, None, [], {}
            self.planner.ask((self, key, None), emb, tracks, lambda m: _of_all(m, tracks, pool))

    def song(self, track_id: int) -> SongChords | None:
        """The chords of a song; None if they are not known yet (`changed` follows)."""
        walk = self._walk()
        if track_id not in self._of and walk is not None and self.planner is not None:
            emb, tracks, _ = walk
            self._of[track_id] = None
            self.planner.ask((self, self._key, track_id), emb, tracks, lambda m: _of_one(m, emb, track_id))
        return self._of.get(track_id)

    def _answer(self, what, answer) -> None:
        who, key, track_id = what
        if who is not self or key != self._key:                 # (other songs by now)
            return
        if track_id is None:
            self.rounds, self.songs = answer or ([], [])
        else:
            self._of[track_id] = answer or SongChords([], [])
        self.changed.emit()


def _of_all(m, tracks, pool) -> tuple[list[Round], list[SongName]]:
    some = m.songs(pool)
    ids = [int(tid) for tid in m.track_ids[some] if int(tid) in tracks]
    return rounds(m, some), sorted((SongName(tid, tracks[tid].artist or "", tracks[tid].title or "") for tid in ids), key=lambda one: (
        one.artist.casefold(), one.title.casefold()))


def _of_one(m, emb, track_id: int) -> SongChords:
    from ..analysis.structure import track_structure
    i = int(np.flatnonzero(m.track_ids == track_id)[0])
    only = np.arange(len(m.track_ids)) == i
    return SongChords(rounds(m, only), of_sections(m, i, [(part.label, int(part.start), int(part.beats)) for part in track_structure(emb, track_id).parts])[1])
