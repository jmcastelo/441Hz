"""A look at the music folders: what is on the disk, against what the catalogue knows.

The catalogue (`library.py`) has songs, and the files they lie in. A song is known by its `fingerprint`, so what happens to a
file changes where its song lies, and never what was worked out about it:

- a file that was **moved or renamed** is the same song in another place, and a **copy** of it a second place;
- one whose **tags** were edited is the same song with other tags;
- one with **another sound** is another song, although it has the old name;
- a song none of whose files is there is **not found**. It stays, with all its work, and when a file of it comes back, so does it.

A fingerprint takes reading a file to its end. So only the songs of the library get one, and with them the new files that their
folder's tick puts there. The rest of the collection is **listed**, with its tags. When a song of the library is not found, those
listed that could be it are asked: the ones with its size and date, and then those with its title or file name that are as long.

Nothing is ever removed here, but for a song that turns out to be another one, and has no work. No Qt here.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

from . import fingerprint
from .music_files import fill_from_path, iter_audio_files, read_tags, root_of, under
from .progress import Progress, report

RECENT = 2.0            # seconds: a file written to so lately may still be being copied …
WAIT = 0.2              # … which shows in this time
TRIED = 3               # songs of each kind of file whose fingerprints are made again to try another version of ffmpeg
SAME_LENGTH = 0.05      # seconds: where fingerprints cannot be compared, a file that kept its name and length kept its sound
LISTED = 200            # files listed at a time: what is done is kept when a look is cancelled

Stamp = tuple[int, float]       # a file's size, and when it was last written to


@dataclass
class ScanResult:
    """What a look found, in songs: those of the library, but for `listed`."""

    added: int = 0
    listed: int = 0             # new in the collection, and not in the library
    moved: int = 0              # in another place than before
    back: int = 0               # had not been found for a while
    retagged: int = 0
    unchanged: int = 0
    guessed: int = 0            # given tags guessed from their path
    waiting: int = 0            # files that were still being written: left for the next look
    new: list[int] = field(default_factory=list)        # those of `added` and `listed` that nobody knew before
    lost: list[int] = field(default_factory=list)       # songs that were there before, and are not found now
    away: list[str] = field(default_factory=list)       # music folders that had songs and have none now

    @property
    def changed(self) -> bool:
        return bool(self.added or self.listed or self.moved or self.back or self.retagged or self.lost)


def _stamp(path: str | Path) -> Stamp | None:
    try:
        s = os.stat(path)
    except OSError:
        return None
    return s.st_size, s.st_mtime


class Look:
    """One look. `complete`: these are all the music folders, so a song that is not there is not found. `has_work`: whether
    anything has been worked out about a song."""

    def __init__(self, library, roots: Sequence[Path], complete: bool, progress: Progress | None, has_work: Callable[[int], bool]):
        self.library, self.db = library, library.db
        self.roots, self.complete, self.progress, self.has_work = roots, complete, progress, has_work
        self.maker = fingerprint.maker()
        self.choices = library.choices()
        self.result = ScanResult()

    def run(self) -> ScanResult:
        there = self._list()
        known = {r["path"]: r for r in self.db.execute("SELECT path, size, mtime, song, here FROM files")}
        self.before = before = self._places()
        same = [p for p, stamp in there.items() if p in known and (known[p]["size"], known[p]["mtime"]) == stamp]
        self.changed = (there.keys() & known.keys()).difference(same)
        if self.complete:
            self._mark_gone(there, known)
        self._here_again([p for p in same if not known[p]["here"]])
        alike = set(same)
        self._refresh_sounds(alike)
        self._complete_tags(same)
        new = [p for p in there if p not in alike]
        if any(there[p][1] > time.time() - RECENT for p in new):
            time.sleep(WAIT)                            # one that is still being copied shows it by then (`_take_in`)
        self.gone = self._gone()
        library = self._of_the_library(new, known)
        self._take_in([p for p in new if p in library], there)
        self._list_only([p for p in new if p not in library], there)
        self._name_the_rest(there)
        self._recognise()

        self.result.unchanged = len(same)
        self._compare(before, self._places())
        if self.complete:
            self.result.away = self._away(there)
        return self.result

    def _places(self) -> dict[int, tuple[bool, str]]:
        """Of each song, whether it is in the library, and where it lies, "" if it is not found."""
        return {r["id"]: (bool(r["chosen"]), r["path"] if r["found"] else "")
                for r in self.db.execute("SELECT id, path, found, chosen FROM tracks")}

    def _compare(self, before: dict[int, tuple[bool, str]], now: dict[int, tuple[bool, str]]) -> None:
        """What became of the songs."""
        r = self.result
        for song, (chosen, place) in now.items():
            was_chosen, was = before.get(song, (False, ""))
            if song not in before:
                r.new.append(song)
            if not chosen:
                r.listed += song not in before
            elif not was_chosen:
                r.added += 1
            elif was and not place:
                r.lost.append(song)
            elif was != place:
                r.moved += bool(was)
                r.back += not was
        r.lost.sort()
        r.new.sort()

    def _of_the_library(self, paths: list[str], known: dict) -> set[str]:
        """Those of these files, new or changed, whose fingerprint is needed: of the library's songs, and of those that were in it;
        and new ones that their folder's tick puts there."""
        ours = {r[0] for r in self.db.execute("SELECT id FROM tracks WHERE chosen OR sound IS NOT NULL")}
        return {p for p in paths if (known[p]["song"] in ours if p in known else self.library.chosen_in(p, self.choices))}

    # --- the disk ---------------------------------------------------------------------------

    def _list(self) -> dict[str, Stamp]:
        """The audio files there are, in name order."""
        there = {}
        for n, path in enumerate(iter_audio_files(self.roots), 1):
            if n % 50 == 0:
                report(self.progress, "Scanning", n, 0)
            stamp = _stamp(path)
            if stamp is not None:                       # (gone since it was listed)
                there[str(path)] = stamp
        return there

    def _away(self, there: dict[str, Stamp]) -> list[str]:
        """The music folders without a single file that had some."""
        lost = [r[0] for r in self.db.execute("SELECT path FROM tracks WHERE NOT found")]
        return [str(r) for r in self.roots if any(under(p, str(r)) for p in lost) and not any(under(p, str(r)) for p in there)]

    # --- songs that lose or regain their files ------------------------------------------------

    def _mark_gone(self, there: dict[str, Stamp], known: dict) -> None:
        """Files that are no longer on the disk."""
        gone = [p for p, r in known.items() if r["here"] and p not in there and _stamp(p) is None]
        with self.db:
            self.db.executemany("UPDATE files SET here = 0 WHERE path = ?", [(p,) for p in gone])
            self._settle({known[p]["song"] for p in gone})

    def _here_again(self, paths: list[str]) -> None:
        if paths:
            with self.db:
                self.db.executemany("UPDATE files SET here = 1 WHERE path = ?", [(p,) for p in paths])
                self._settle(self._songs_in(paths))

    def _songs_in(self, paths: Iterable[str]) -> set[int]:
        rows = (self.db.execute("SELECT song FROM files WHERE path = ?", (p,)).fetchone() for p in paths)
        return {r[0] for r in rows if r is not None}

    def _song(self, song: int):
        return self.db.execute("SELECT path, found, sound, sound_by, duration, chosen FROM tracks WHERE id = ?", (song,)).fetchone()

    def _settle(self, songs: Iterable[int], retagged: Iterable[str] = ()) -> None:
        """After their files changed: whether these songs are found, and where each lies. One with several places keeps the one it
        has while that is there; it is the one whose tags it wears. A file that has changed may be another song's by now, and gives
        no tags before it has been taken in."""
        retagged = set(retagged)
        for song in sorted(songs):
            places = [r[0] for r in self.db.execute("SELECT path FROM files WHERE song = ? AND here ORDER BY path", (song,))]
            if not places:                              # (its path stays: where it was last)
                self.db.execute("UPDATE tracks SET found = 0 WHERE id = ?", (song,))
                continue
            r = self._song(song)
            before = r["path"]
            path = before if before in places else places[0]
            self.db.execute("UPDATE tracks SET found = 1, path = ? WHERE id = ?", (path, song))
            self.db.execute("DELETE FROM files WHERE song = ? AND NOT here", (song,))
            if path in retagged or (path != before and path not in self.changed):
                self.result.retagged += self._read_tags(song, path) and path == before and r["chosen"]

    # --- tags -----------------------------------------------------------------------------------

    def _tags(self, path: str) -> dict:
        return fill_from_path(read_tags(Path(path)), path, root_of(Path(path), self.roots))

    def _read_tags(self, song: int, path: str) -> bool:
        """A song gets its file's tags. Whether they are others than it had."""
        tags = self._tags(path)
        self.result.guessed += bool(tags["guessed"])
        return self.library.set_tags(song, tags)

    def _complete_tags(self, paths: list[str]) -> None:
        """Songs catalogued before tags were extended, or guessed: they are read once more."""
        wanting = {r["path"]: r["id"] for r in
                   self.db.execute("SELECT id, path FROM tracks WHERE duration IS NULL OR guessed IS NULL")}
        if wanting:
            with self.db:
                for path in paths:
                    if path in wanting:
                        self._read_tags(wanting[path], path)

    # --- fingerprints ----------------------------------------------------------------------------

    def _refresh_sounds(self, same: set[str]) -> None:
        """Fingerprints for the songs of the library that have none, as when they were just chosen, and for all that have one from
        another version of ffmpeg. Only of those whose files are as they were: one that has changed may have another sound."""
        if not self.maker:
            return
        rows = self.db.execute("SELECT id, path, found, sound, sound_by, chosen FROM tracks WHERE sound_by IS NOT ?",
                               (self.maker,)).fetchall()
        # (Where a song that is not found was last, another one may lie now.)
        there_as_before = {r["id"] for r in rows if r["found"] and r["path"] in same}
        due = [r for r in rows if r["id"] in there_as_before and not r["sound"] and r["chosen"]]
        old: dict[str, list] = {}                       # by kind of file
        for r in rows:
            if r["sound"]:
                old.setdefault(Path(r["path"]).suffix.lower(), []).append(r)
        for songs in old.values():
            there = [r for r in songs if r["id"] in there_as_before]
            tried = there[:TRIED]
            if tried and all(fingerprint.fingerprint(r["path"]) == r["sound"] for r in tried):
                with self.db:                           # this version cuts such files into the same packets
                    self.db.executemany("UPDATE tracks SET sound_by = ? WHERE id = ?", [(self.maker, r["id"]) for r in songs])
            else:
                due += there
        self._make_sounds({r["path"]: r["id"] for r in due})

    def _name_the_rest(self, there: dict[str, Stamp]) -> None:
        """Fingerprints for the songs that were ticked since the last look, and whose files were moved or changed since then too."""
        if self.maker:
            rows = self.db.execute("SELECT t.id, t.path, f.size, f.mtime FROM tracks t JOIN files f ON f.path = t.path "
                                   "WHERE t.chosen AND t.found AND t.sound IS NULL").fetchall()
            self._make_sounds({r["path"]: r["id"] for r in rows if there.get(r["path"]) == (r["size"], r["mtime"])})

    def _make_sounds(self, songs: dict[str, int]) -> None:
        """The fingerprints of songs ({path: song}). One that turns out to be the same as another becomes that one."""
        done = 0
        for batch in fingerprint.fingerprints(songs):
            with self.db:
                for path, sound in batch:
                    self.db.execute("UPDATE tracks SET sound = ?, sound_by = ? WHERE id = ?", (sound, self.maker, songs[path]))
                    if sound:
                        self._make_one(songs[path], sound)
            done += len(batch)
            report(self.progress, "Recognising songs by their sound", done, len(songs))

    def _make_one(self, song: int, sound: str) -> None:
        """If there is another song with this sound, make them one, with both their files: the one that has work, and otherwise the
        one that was there first. (Two that both have work, from before songs were known by their sound, stay two.)"""
        row = self.db.execute("SELECT id FROM tracks WHERE sound = ? AND id != ? ORDER BY found, id LIMIT 1", (sound, song)).fetchone()
        if row is None:
            return
        stays, goes = row[0], song
        if self.has_work(goes):
            stays, goes = goes, stays
            if self.has_work(goes):
                return
        self.db.execute("UPDATE files SET song = ? WHERE song = ?", (stays, goes))
        self.db.execute("INSERT OR IGNORE INTO selection_tracks (selection_id, track_id) "
                        "SELECT selection_id, ? FROM selection_tracks WHERE track_id = ?", (stays, goes))
        self.db.execute("UPDATE tracks SET chosen = 1 WHERE id = ? AND (SELECT chosen FROM tracks WHERE id = ?)", (stays, goes))
        self.db.execute("DELETE FROM tracks WHERE id = ?", (goes,))
        self._settle([stays])

    def _recognise(self) -> None:
        """Songs that are not found may lie in files that were only listed. Those that could be one of them get a fingerprint: first
        the ones as large and as old, for a file that is moved stays so, and then, if songs are still missing, the ones as long
        that have the same title or file name. (Any other is known when it is chosen.)"""
        if not self.maker:
            return
        for alike in (self._as_the_lost_files, self._as_the_lost_songs):
            could_be = alike()
            if could_be is not None:
                listed = self.db.execute("SELECT t.id, t.path, t.title, t.duration, f.size, f.mtime FROM tracks t "
                                         "JOIN files f ON f.path = t.path WHERE t.found AND t.sound IS NULL").fetchall()
                self._make_sounds({r["path"]: r["id"] for r in listed if could_be(r)})

    def _lost(self) -> list:
        """The songs that are not found and have a fingerprint to be known by."""
        return self.db.execute("SELECT id, path, title, duration FROM tracks WHERE NOT found AND sound != '' AND sound_by = ?",
                               (self.maker,)).fetchall()

    def _as_the_lost_files(self) -> Callable | None:
        lost = {r["id"] for r in self._lost()}
        stamps = {stamp for stamp, songs in self.gone.items() if lost.intersection(songs)}
        return (lambda r: (r["size"], r["mtime"]) in stamps) if stamps else None

    def _as_the_lost_songs(self) -> Callable | None:
        def names(r) -> set[str]:
            return {n.casefold() for n in (r["title"], Path(r["path"]).stem) if n}

        lengths: dict[str, list[float]] = {}
        for r in self._lost():
            for name in names(r):
                lengths.setdefault(name, []).append(r["duration"] or 0.0)
        return (lambda r: any(abs(seconds - (r["duration"] or 0.0)) <= SAME_LENGTH for name in names(r)
                              for seconds in lengths.get(name, ()))) if lengths else None

    # --- files that are new, or have changed --------------------------------------------------------

    def _take_in(self, paths: list[str], there: dict[str, Stamp]) -> None:
        batches = fingerprint.fingerprints(paths) if self.maker else [[(p, "") for p in paths]]
        done = 0
        for batch in batches:
            with self.db:
                songs: set[int] = set()
                retagged: set[str] = set()
                for path, sound in batch:
                    if _stamp(path) != there[path]:     # written to meanwhile
                        self.result.waiting += 1
                        continue
                    self._place(path, there[path], sound, songs, retagged)
                self._settle(songs, retagged)
            done += len(batch)
            report(self.progress, "Recognising songs by their sound", done, len(paths))

    def _list_only(self, paths: list[str], there: dict[str, Stamp]) -> None:
        """New and changed files of the collection that are not in the library: their songs are listed, without a fingerprint."""
        done = 0
        for batch in batched(paths, LISTED):
            with self.db:
                for path in batch:
                    if _stamp(path) != there[path]:
                        self.result.waiting += 1
                        continue
                    row = self.db.execute("SELECT song FROM files WHERE path = ?", (path,)).fetchone()
                    before = {row[0]} if row is not None else set()
                    song = self._as_large_and_old(there[path], None)        # (also one that was put in the place of another)
                    if song is None and before:
                        song = row[0]
                    if song is None:
                        self._put(path, there[path], self.library.add_song(path, self._tags(path), chosen=False))
                    else:
                        self._put(path, there[path], song)
                        self._settle({song} | before, [path])
            done += len(batch)
            report(self.progress, "Listing the collection", done, len(paths))

    def _put(self, path: str, stamp: Stamp, song: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO files (path, size, mtime, song, here) VALUES (?, ?, ?, ?, 1)", (path, *stamp, song))
        self.changed.discard(path)

    def _place(self, path: str, stamp: Stamp, sound: str, songs: set[int], retagged: set[str]) -> None:
        """Whose file this is: of the song that lay there, of another one that is known, or of a new one."""
        row = self.db.execute("SELECT song FROM files WHERE path = ?", (path,)).fetchone()
        before = row[0] if row is not None else None
        if before is not None and self._still(before, path, sound):
            song = before
            retagged.add(path)
        else:
            song = self._known(sound, stamp)
            # What was chosen for a song stays with it, wherever its file goes. But one that is not in the library only because its
            # folder is not joins it in a folder that is; and what takes the place of a song is chosen as that was, before the look.
            chosen = self.library.chosen_in(path, self.choices) if before is None else self._was_chosen(before)
            if song is None:
                tags = self._tags(path)
                song = self.library.add_song(path, tags, chosen)
                self.result.guessed += bool(tags["guessed"])
            else:
                was = self._song(song)
                if chosen and not was["chosen"] and not self.library.chosen_in(was["path"], self.choices):
                    self.db.execute("UPDATE tracks SET chosen = 1 WHERE id = ?", (song,))
                if was["path"] == path:                 # back where it was, and perhaps with other tags
                    retagged.add(path)
        if self.maker:
            self.db.execute("UPDATE tracks SET sound = ?, sound_by = ? WHERE id = ?", (sound, self.maker, song))
        self._put(path, stamp, song)
        if sound and song == before:                    # (one that had no fingerprint until now may be another that is known)
            self._make_one(song, sound)
        songs |= {song} if before is None else {song, before}

    def _was_chosen(self, song: int) -> bool:
        return self.before[song][0] if song in self.before else bool(self._song(song)["chosen"])

    def _comparable(self, song) -> bool:
        return bool(song["sound"]) and song["sound_by"] == self.maker

    def _still(self, song: int, path: str, sound: str) -> bool:
        """Whether a file that has changed still has its song's sound: by the fingerprint, or, if there is none to compare
        (a catalogue from before fingerprints, another ffmpeg), by the length."""
        was = self._song(song)
        if sound and self._comparable(was):
            return sound == was["sound"]
        now = read_tags(Path(path))["duration"]
        return now is not None and was["duration"] is not None and abs(now - was["duration"]) <= SAME_LENGTH

    def _known(self, sound: str, stamp: Stamp) -> int | None:
        """The song with this sound, first of all one that is not found; or else one that is not found, cannot be compared, and
        whose file was as large and as old."""
        if sound:
            row = self.db.execute("SELECT id FROM tracks WHERE sound = ? ORDER BY found, id LIMIT 1", (sound,)).fetchone()
            if row is not None:
                return row[0]
        return self._as_large_and_old(stamp, sound)

    def _gone(self) -> dict[Stamp, list[int]]:
        """The songs that are not found, by the size and the date of the files they had."""
        songs: dict[Stamp, list[int]] = {}
        for r in self.db.execute("SELECT f.size, f.mtime, t.id FROM files f JOIN tracks t ON t.id = f.song WHERE NOT t.found "
                                 "ORDER BY t.id"):
            songs.setdefault((r["size"], r["mtime"]), []).append(r["id"])
        return songs

    def _as_large_and_old(self, stamp: Stamp, sound: str | None) -> int | None:
        """A song that is not found, whose file was as large and as old as one with this fingerprint, and that has none to compare
        with it. `sound` None: a file that is only listed. A song with a fingerprint is then looked for in `_recognise`."""
        for song in self.gone.get(stamp, []):
            r = self._song(song)
            if r["found"]:
                continue
            if (not r["sound"] or not self.maker) if sound is None else (not sound or not self._comparable(r)):
                return song
        return None


__all__ = ["Look", "ScanResult"]
