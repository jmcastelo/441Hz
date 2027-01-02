"""The collection as the Library window shows it: every song with its places, its tick and its work; the rows of a tree of them, by
folder, artist, album, genre or decade; and ticks that wait, until their user means them (`Draft`).

What a tick means is told in `library.py`. A draft follows the same rules on a copy, so that the window can say what would come
of it, and then has the project do the same. No Qt here.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain

from .analysis.songmap import MISSING
from .library import Track, tick_of
from .music_files import under
from .song_tree import song_tree

VIEWS = {"folder": "Folder", "artist": "Artist", "album": "Album", "genre": "Genre", "decade": "Decade"}
ANALYSED, CHORDS, PARTS, INSTRUMENTS, NOTES = "analysed", "chords", "parts", "instruments", "notes"
WORK = {ANALYSED: "Analysed", CHORDS: "Chords", PARTS: "Parts"}
SHOW = {"all": "Everything", "library": "In the library", "outside": "Not in the library", "new": "New", "lost": "Not found",
        "aside": "Set aside", "no analysis": "Not analysed", "no chords": "Without chords", "no parts": "Without parts",
        "news": "New or lost at the last look", "dropped": "Dropped here", "selection": "In the current selection",
        "checked": "Checked in Songs"}
MARKED = ("news", "dropped", "selection", "checked")        # which songs these are is said from outside (`Collection.marked`)
# `Collection.can`:
ANALYSE, HEAR, SEPARATE, READ, AGAIN, DELETE, FORGET = "analyse", "hear", "separate", "read", "again", "delete", "forget"


@dataclass
class Collection:
    """What the catalogue knew when it was read (`Project.collection`)."""

    songs: dict[int, Track]
    places: dict[int, list[str]]                        # the files each lies in, or where it was last
    sources: list[str] = field(default_factory=list)    # the music folders
    choices: dict[str, bool] = field(default_factory=dict)          # the folders' ticks (`Library.choices`)
    work: dict[str, set[int]] = field(default_factory=lambda: {w: set() for w in WORK})
    worked: set[int] = field(default_factory=set)       # those with any work at all, also from another version
    new: set[int] = field(default_factory=set)          # those that came lately (`Library.new`)
    better: set[int] = field(default_factory=set)       # those whose chords the second network has heard too
    no_lowest: set[int] = field(default_factory=set)    # of these, those that it heard before it was asked for the lowest notes
    instruments: set[int] = field(default_factory=set)  # those separated into instruments too
    voices: set[int] = field(default_factory=set)       # of these, those in which backing voices were looked for
    notes: set[int] = field(default_factory=set)        # those in whose parts Dettato has heard the notes
    failed: dict[int, str] = field(default_factory=dict)            # those that could not be analysed, and why
    older: set[int] = field(default_factory=set)        # those that another version of librosa analysed
    marked: dict[str, set[int]] = field(default_factory=dict)       # the songs of `MARKED`

    def __post_init__(self):
        self.sources = [s for s in self.sources if not any(s != o and under(s, o) for o in self.sources)]
        self._words: dict[int, str] = {}

    def folder_of(self, path: str) -> str:
        """The music folder that a file is in, "" for none."""
        return next((s for s in self.sources if under(path, s)), "")

    def songs_in(self, folder: str) -> set[int]:
        """The songs with a file in a folder, or that had their last one there."""
        return {song for song, places in self.places.items() if any(under(p, folder) for p in places)}

    def words(self, song: int) -> str:
        """What a search looks in: the tags, and the file from its music folder on."""
        if song not in self._words:
            t = self.songs[song]
            files = (p[len(self.folder_of(p)):] for p in self.places.get(song, ()))
            self._words[song] = " ".join(str(x) for x in (t.artist, t.title, t.album, t.genre, t.year, *files) if x).casefold()
        return self._words[song]

    def shown(self, show: str) -> set[int]:
        """The songs of one of the lists in `SHOW`."""
        songs = self.songs.values()
        match show:
            case "all": return set(self.songs)
            case "library": return {t.id for t in songs if t.chosen}
            case "outside": return {t.id for t in songs if not t.chosen}
            case "new": return self.new & self.songs.keys()
            case "lost": return {t.id for t in songs if not t.found}
            case "aside": return {t.id for t in songs if not t.chosen and t.id in self.worked}
            case _ if show in MARKED: return self.marked.get(show, set()) & self.songs.keys()
        return {t.id for t in songs if t.chosen} - self.work[{"no analysis": ANALYSED, "no chords": CHORDS, "no parts": PARTS}[show]]

    def found(self, text: str, among: Iterable[int]) -> set[int]:
        """Those of these songs that have every word of a search."""
        words = text.casefold().split()
        return {s for s in among if all(w in self.words(s) for w in words)}

    def can(self, songs: Iterable[int]) -> dict[str, list[int]]:
        """What can be done with these songs, and for which of them. Only the library is worked on, and only what is there."""
        ids = [s for s in songs if s in self.songs]
        ours = [s for s in ids if self.songs[s].chosen and self.songs[s].found]
        chords, parts = self.work[CHORDS], self.work[PARTS]
        return {ANALYSE: [s for s in ours if s not in self.work[ANALYSED] and s not in self.failed],
                HEAR: [s for s in ours if s in self.work[ANALYSED] and not (s in chords and s in self.better - self.no_lowest)],
                SEPARATE: [s for s in ours if not (s in parts and s in self.voices)],
                READ: [s for s in ids if self.songs[s].chosen and s in parts and s not in self.notes],       # (its music file is not needed)
                AGAIN: [s for s in ours if s in self.failed or s in self.older],
                DELETE: [s for s in ids if s in chords or s in self.better or s in parts
                         or (s in self.work[ANALYSED] and not self.songs[s].chosen)],
                FORGET: [s for s in ids if not self.songs[s].found]}


# --- the rows of the tree -------------------------------------------------------------------------

class Row:
    """A song, or a group of them, which may be a folder. (A song can be in several rows: of several genres, or files.)

    The rows in a group are made when they are first asked for: of a large collection, nobody opens more than a few."""

    __slots__ = ("name", "folder", "song", "around", "at", "_inside", "_all", "_rows", "_songs")

    def __init__(self, name: str, inside: Callable[[], list[Row]] | None = None, song: int | None = None, folder: str = "",
                 songs: Callable[[], Iterable[int]] = tuple):
        """`inside`: makes the rows in it, in their order; `songs`: all those in it, however deep, in any order and any number of times."""
        self.name, self.song, self.folder = name, song, folder
        self.around: Row | None = None
        self.at = 0                                                         # its number among those around it
        self._inside, self._all = inside or list, songs
        self._rows: Sequence[Row] | None = () if inside is None else None
        self._songs: tuple[int, ...] | None = None if song is None else (song,)

    @property
    def made(self) -> bool:
        """Whether the rows in it have been asked for."""
        return self._rows is not None

    @property
    def rows(self) -> Sequence[Row]:
        if self._rows is None:
            self._rows = placed(self._inside(), self)
        return self._rows

    @property
    def songs(self) -> tuple[int, ...]:
        """All those in it, each once, in no particular order."""
        if self._songs is None:
            self._songs = tuple(dict.fromkeys(self._all()))
        return self._songs

    @property
    def key(self) -> str:
        """Its place in the tree, as long as the names stay."""
        return f"{self.around.key if self.around is not None else ''}/{self.name}"


def placed(rows: list[Row], around: Row | None = None) -> list[Row]:
    """The same rows, which know their place now."""
    for i, row in enumerate(rows):
        row.around, row.at = around, i
    return rows


def on_the_way(keys: Iterable[str]) -> set[str]:
    """The keys of rows, and those of all the rows around them."""
    return {key[:i] for key in keys for i in (*(m.start() for m in re.finditer("/", key)), len(key))}


def rows(view: str, collection: Collection, songs: Iterable[int], empty: bool = False) -> list[Row]:
    """The tree of these songs. `empty`: music folders without any are listed too."""
    return placed(_by_folder(collection, songs, empty) if view == "folder" else _by_tags(view, collection.songs, list(songs)))


def _natural(name: str) -> list:
    """Names in the order of the numbers in them: 2 before 10."""
    return [int(x) if i % 2 else x for i, x in enumerate(re.split(r"(\d+)", name.casefold()))]


def short_path(path: str) -> str:
    """With "~" for the home folder."""
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if under(path, home) else path


class _Folder:
    """What is in a folder, as it is found."""

    __slots__ = ("folders", "files")

    def __init__(self):
        self.folders: list[Row] = []
        self.files: list[tuple[str, int]] = []          # (name, song)

    def row(self, name: str, path: str) -> Row:
        return Row(name, self.rows, folder=path, songs=self.songs)

    def rows(self) -> list[Row]:
        return [*sorted(self.folders, key=lambda r: _natural(r.name)),
                *(Row(name, song=song) for name, song in sorted(self.files, key=lambda f: _natural(f[0])))]

    def songs(self) -> Iterable[int]:
        return chain(*(f.songs for f in self.folders), (song for _, song in self.files))


def _by_folder(collection: Collection, songs: Iterable[int], empty: bool) -> list[Row]:
    sources = set(collection.sources)
    top: dict[str, Row] = {}
    made: dict[str, _Folder | None] = {}                # None: in no music folder

    def folder(path: str) -> _Folder | None:
        if path not in made:
            new, around = _Folder(), os.path.dirname(path)
            if path in sources:
                top[path] = new.row(short_path(path), path)
            elif around != path and (outer := folder(around)) is not None:
                outer.folders.append(new.row(os.path.basename(path), path))
            else:
                new = None
            made[path] = new
        return made[path]

    if empty:
        for source in collection.sources:
            folder(source)
    alone: list[Row] = []           # music "folders" that are a single file
    for song in songs:
        for path in collection.places.get(song, ()):
            if path in sources:
                top.pop(path, None)
                alone.append(Row(os.path.basename(path), song=song))
                continue
            around, _, name = path.rpartition("/")
            inside = made[around] if around in made else folder(around or "/")
            if inside is not None:
                inside.files.append((name, song))
    return [top[s] for s in collection.sources if s in top] + alone


def _by_tags(view: str, songs: Mapping[int, Track], ids: list[int]) -> list[Row]:
    def years(name: str, inside: list) -> str:
        found = {songs[i].year for i in inside}
        return f"{name}  ({year})" if name != MISSING["album"] and len(found) == 1 and (year := found.pop()) else name

    def ids_in(inside: list) -> Iterable[int]:
        return chain(*(ids_in(x[1]) for x in inside)) if inside and isinstance(inside[0], tuple) else inside

    def row(item, album: bool) -> Row:
        if isinstance(item, tuple):
            name, inside = item
            leaves = bool(inside) and not isinstance(inside[0], tuple)
            return Row(years(name, inside) if leaves and album else name, lambda: [row(x, album) for x in inside], songs=lambda: ids_in(inside))
        t = songs[item]
        number = f"{t.tracknumber:02d}  " if t.tracknumber else ""
        title = t.title or os.path.splitext(os.path.basename(t.path))[0]
        return Row(f"{number}{title}", song=item)

    if view == "album":
        return [row(x, True) for x in song_tree("album", songs, ids)]
    if view == "artist":
        return [row(x, True) for x in song_tree("artist_album", songs, ids)]
    return [row((name, song_tree("artist_album", songs, inside)), True) for name, inside in song_tree(view, songs, ids)]


# --- ticks that wait ------------------------------------------------------------------------------

@dataclass
class Count:
    """What a row says of its songs."""

    songs: int
    inside: int                 # those in the library, once the ticks that wait are applied …
    added: int                  # … which add these
    aside: int                  # … and set these aside
    seconds: float              # of music
    done: dict[str, float | None]           # by kind of work, the share of the library's songs that have it; None: there is none


class Draft:
    """Ticks set and taken away, and what they would make of the library."""

    def __init__(self, collection: Collection):
        self._steps: list[tuple[str | frozenset[int], bool]] = []
        self.start(collection)

    def start(self, collection: Collection) -> None:
        """Go on from what the catalogue says now: the ticks that wait are set once more on it."""
        self.collection = collection
        self.now = {t.id for t in collection.songs.values() if t.chosen}
        self.wanted, self.choices = set(self.now), dict(collection.choices)
        for what, on in self._steps:
            self._set(what, on)

    def choose(self, songs: Iterable[int], on: bool) -> None:
        self._step(frozenset(songs), on)

    def choose_folder(self, folder: str, on: bool) -> None:
        """A folder with all its songs, and the files that will come to it."""
        self._step(folder, on)

    def _step(self, what: str | frozenset[int], on: bool) -> None:
        self._steps.append((what, on))
        self._set(what, on)
        if not self.waiting:                # all as it was
            self._steps.clear()

    def _set(self, what: str | frozenset[int], on: bool) -> None:
        if isinstance(what, str):
            for inside in [f for f in self.choices if under(f, what)]:
                del self.choices[inside]
            if tick_of(what, self.choices) != on:
                self.choices[what] = on
            songs = self.collection.songs_in(what)
        else:
            songs = what & self.collection.songs.keys()
        self.wanted = self.wanted | songs if on else self.wanted - songs

    def undo(self) -> None:
        self._steps.clear()
        self.start(self.collection)

    def apply(self, project) -> None:
        """Have the project do what was done here."""
        for what, on in self._steps:
            if isinstance(what, str):
                project.choose_folder(what, on)
            else:
                project.choose(sorted(what), on)
        self._steps.clear()

    # --- what would come of it ---

    @property
    def added(self) -> list[int]:
        return sorted(self.wanted - self.now)

    @property
    def aside(self) -> list[int]:
        return sorted(self.now - self.wanted)

    @property
    def rules(self) -> dict[str, bool]:
        """{folder: whether new files will join the library} of the folders for which this changes."""
        before = self.collection.choices
        return {f: on for f in sorted(before.keys() | self.choices.keys())
                if (on := tick_of(f, self.choices)) != tick_of(f, before)}

    @property
    def waiting(self) -> bool:
        return self.wanted != self.now or bool(self.rules)

    @property
    def to_analyse(self) -> list[int]:
        """The songs that would be added and have not been analysed, but could be."""
        songs, analysed = self.collection.songs, self.collection.work[ANALYSED]
        return [s for s in self.added if s not in analysed and songs[s].found]

    def joins(self, folder: str) -> bool:
        """Whether a new file in this folder will join the library."""
        return tick_of(folder, self.choices)

    def count(self, songs: Sequence[int]) -> Count:
        ids = set(songs)
        now, wanted = ids & self.now, ids & self.wanted
        of = now if len(ids) != 1 else now | (ids & self.collection.worked)         # a song set aside still says what it has
        return Count(len(ids), len(wanted), len(wanted - now), len(now - wanted),
                     sum(max(self.collection.songs[s].duration or 0.0, 0.0) for s in ids),
                     {w: len(of & have) / len(of) if of else None for w, have in self.collection.work.items()})


def analysis_seconds(lengths: Sequence[float], workers: int, speed: float) -> float:
    """How long it takes to analyse songs of these lengths, each by one worker, which is `speed` times faster than the music."""
    return max(sum(lengths) / max(workers, 1), max(lengths)) / speed if lengths else 0.0


__all__ = ["AGAIN", "ANALYSE", "ANALYSED", "CHORDS", "DELETE", "FORGET", "HEAR",
           "INSTRUMENTS", "MARKED", "NOTES", "PARTS", "READ", "SEPARATE", "SHOW", "VIEWS", "WORK", "Collection", "Count", "Draft", "Row",
           "analysis_seconds", "on_the_way", "placed", "rows", "short_path"]
