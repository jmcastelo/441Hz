"""Folders, files and playlists that were dropped on the program: which songs of the collection they are, and what is not in it yet.
No Qt here."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .collection import Collection
from .config import AUDIO_EXTENSIONS
from .music_files import under
from .playlist import PLAYLISTS, Entry, read_playlist

SAME_LENGTH = 3.0           # seconds: a playlist rounds, and other files of a song are cut a little differently


@dataclass
class Dropped:
    """What was dropped."""

    folders: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    entries: list[Entry] = field(default_factory=list)              # of the playlists
    unusable: list[tuple[str, str]] = field(default_factory=list)   # (path, why)

    @property
    def paths(self) -> list[str]:
        """The folders and files, and those files of the playlists that are there."""
        return [*self.folders, *self.files, *dict.fromkeys(e.path for e in self.entries if os.path.isfile(e.path))]


def sort_out(paths: Iterable[str]) -> Dropped:
    """What these paths are. Playlists are read."""
    d = Dropped()
    for path in dict.fromkeys(os.path.realpath(p) for p in paths):
        ending = os.path.splitext(path)[1].lower()
        if os.path.isdir(path):
            d.folders.append(path)
        elif ending in AUDIO_EXTENSIONS:
            d.files.append(path)
        elif ending in PLAYLISTS:
            try:
                entries = read_playlist(path)
            except ValueError as exc:
                d.unusable.append((path, str(exc)))
            else:
                for e in entries:
                    e.path = os.path.realpath(e.path) if os.path.exists(e.path) else e.path
                d.entries += entries
                if not entries:
                    d.unusable.append((path, "There are no songs in this playlist"))
        else:
            d.unusable.append((path, "This is neither a folder, nor a playlist, nor a sound file that 441Hz can read"))
    return d


def outside(paths: Iterable[str], sources: Sequence[str]) -> list[str]:
    """Those that are in no music folder."""
    return [p for p in paths if not any(under(p, s) for s in sources)]


def around(paths: Iterable[str]) -> list[str]:
    """The folders that these files are in, without those inside others of them."""
    folders = sorted({p if os.path.isdir(p) else os.path.dirname(p) for p in paths})
    return [f for f in folders if not any(f != o and under(f, o) for o in folders)]


def _title(text: str) -> str:
    return text.replace(" – ", " - ").casefold()


class Finder:
    """The songs of a collection that a playlist means. Its files may have other places here: it may come from another computer,
    or the files have been moved since."""

    def __init__(self, collection: Collection):
        self.songs = collection.songs
        self._at = {path: song for song, places in collection.places.items() for path in places}
        self._named: dict[str, list[tuple[str, int]]] = {}
        for path, song in self._at.items():
            self._named.setdefault(os.path.basename(path).casefold(), []).append((path, song))
        self._titled: dict[str, set[int]] | None = None

    def at(self, path: str) -> int | None:
        return self._at.get(path)

    def find(self, entry: Entry) -> int | None:
        """The song in this place; or else the only one whose place ends most like it, or that has its title."""
        if (song := self.at(entry.path)) is not None:
            return song
        alike = self._alike(entry)
        if alike is not None:
            return alike
        if self._titled is None:
            self._titled = {}
            for t in self.songs.values():
                self._titled.setdefault(_title(t.label), set()).add(t.id)
        same = [s for s in self._titled.get(_title(entry.title), ()) if self._as_long(s, entry)]
        return same[0] if len(same) == 1 else None

    def _as_long(self, song: int, entry: Entry) -> bool:
        length = self.songs[song].duration or -1.0
        return entry.duration <= 0 or length <= 0 or abs(length - entry.duration) <= SAME_LENGTH

    def _alike(self, entry: Entry) -> int | None:
        def common(path: str) -> int:
            n = 0
            for a, b in zip(reversed(path.casefold().split("/")), reversed(entry.path.casefold().split("/"))):
                if a != b:
                    break
                n += 1
            return n

        here = [(common(p), song) for p, song in self._named.get(os.path.basename(entry.path).casefold(), ()) if self._as_long(song, entry)]
        most = max((n for n, _ in here), default=0)
        best = {song for n, song in here if n == most}
        return best.pop() if len(best) == 1 else None


def find_songs(dropped: Dropped, collection: Collection) -> tuple[set[int], list[tuple[str, str]]]:
    """The songs of what was dropped, but for its folders, and (name, why) of what is not in the collection."""
    finder = Finder(collection)
    songs, missing = set(), []
    for path in dropped.files:
        if (song := finder.at(path)) is None:
            missing.append((path, "It is not in your music folders"))
        else:
            songs.add(song)
    for entry in dropped.entries:
        if (song := finder.find(entry)) is None:
            missing.append((entry.title or entry.path, "It is not in your music folders" if os.path.isfile(entry.path) else
                            f"Neither the file of the playlist is there, {entry.path}, nor another that is surely this song"))
        else:
            songs.add(song)
    return songs, missing


__all__ = ["Dropped", "Finder", "around", "find_songs", "outside", "sort_out"]
