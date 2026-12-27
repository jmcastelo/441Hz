"""A look at the music folders: what is on the disk, against what the catalogue knows.

The catalogue (`library.py`) has songs, and the files they lie in. A song is known by its `fingerprint`, so what happens to a
file changes where its song lies, and never what was worked out about it:

- a file that was **moved or renamed** is the same song in another place, and a **copy** of it a second place;
- one whose **tags** were edited is the same song with other tags;
- one with **another sound** is another song, although it has the old name;
- a song none of whose files is there is **not found**. It stays, with all its work, and when a file of it comes back, so does it.

Nothing is ever removed here. No Qt here.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import fingerprint
from .music_files import fill_from_path, iter_audio_files, read_tags, root_of, under
from .progress import Progress, report

RECENT = 2.0            # seconds: a file written to so lately may still be being copied …
WAIT = 0.2              # … which shows in this time
TRIED = 3               # songs of each kind of file whose fingerprints are made again to try another version of ffmpeg
SAME_LENGTH = 0.05      # seconds: where fingerprints cannot be compared, a file that kept its name and length kept its sound

Stamp = tuple[int, float]       # a file's size, and when it was last written to


@dataclass
class ScanResult:
    """What a look found, in songs."""

    added: int = 0
    moved: int = 0              # in another place than before
    back: int = 0               # had not been found for a while
    retagged: int = 0
    unchanged: int = 0
    guessed: int = 0            # given tags guessed from their path
    waiting: int = 0            # files that were still being written: left for the next look
    lost: list[int] = field(default_factory=list)       # songs that were there before, and are not found now
    away: list[str] = field(default_factory=list)       # music folders that had songs and have none now

    @property
    def changed(self) -> bool:
        return bool(self.added or self.moved or self.back or self.retagged or self.lost)


def _stamp(path: str | Path) -> Stamp | None:
    try:
        s = os.stat(path)
    except OSError:
        return None
    return s.st_size, s.st_mtime


class Look:
    """One look. `complete`: these are all the music folders, so a song that is not there is not found."""

    def __init__(self, library, roots: Sequence[Path], complete: bool, progress: Progress | None = None):
        self.library, self.db = library, library.db
        self.roots, self.complete, self.progress = roots, complete, progress
        self.maker = fingerprint.maker()
        self.result = ScanResult()

    def run(self) -> ScanResult:
        there = self._list()
        known = {r["path"]: r for r in self.db.execute("SELECT path, size, mtime, song, here FROM files")}
        before = self._places()
        if self.complete:
            self._mark_gone(there, known)
        same = [p for p, stamp in there.items() if p in known and (known[p]["size"], known[p]["mtime"]) == stamp]
        self._here_again([p for p in same if not known[p]["here"]])
        alike = set(same)
        self._refresh_sounds(alike)
        self._complete_tags(same)
        new = [p for p in there if p not in alike]
        if any(there[p][1] > time.time() - RECENT for p in new):
            time.sleep(WAIT)                            # one that is still being copied shows it by then (`_take_in`)
        self._take_in(new, there)

        now = self._places()
        self.result.unchanged = len(same)
        self.result.lost = sorted(t for t, path in before.items() if path and not now[t])
        self.result.moved = sum(bool(path and now[t]) and now[t] != path for t, path in before.items())
        self.result.back = sum(not path and bool(now[t]) for t, path in before.items())
        if self.complete:
            self.result.away = self._away(there)
        return self.result

    def _places(self) -> dict[int, str]:
        """Where each song lies, "" if it is not found."""
        return {r["id"]: r["path"] if r["found"] else "" for r in self.db.execute("SELECT id, path, found FROM tracks")}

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
        return self.db.execute("SELECT path, found, sound, sound_by, duration FROM tracks WHERE id = ?", (song,)).fetchone()

    def _settle(self, songs: Iterable[int], retagged: Iterable[str] = ()) -> None:
        """After their files changed: whether these songs are found, and where each lies. One with several places keeps the one it
        has while that is there; it is the one whose tags it wears."""
        retagged = set(retagged)
        for song in sorted(songs):
            places = [r[0] for r in self.db.execute("SELECT path FROM files WHERE song = ? AND here ORDER BY path", (song,))]
            if not places:                              # (its path stays: where it was last)
                self.db.execute("UPDATE tracks SET found = 0 WHERE id = ?", (song,))
                continue
            before = self._song(song)["path"]
            path = before if before in places else places[0]
            self.db.execute("UPDATE tracks SET found = 1, path = ? WHERE id = ?", (path, song))
            self.db.execute("DELETE FROM files WHERE song = ? AND NOT here", (song,))
            if path != before or path in retagged:
                self.result.retagged += self._read_tags(song, path) and path == before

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
        """Fingerprints for the songs that have none, or have them from another version of ffmpeg: of those whose files are as
        they were, for one that has changed may have another sound."""
        if not self.maker:
            return
        rows = self.db.execute("SELECT id, path, found, sound, sound_by FROM tracks WHERE sound_by IS NOT ?",
                               (self.maker,)).fetchall()
        due = [r for r in rows if r["path"] in same and not r["sound"]]
        old: dict[str, list] = {}                       # by kind of file
        for r in rows:
            if r["sound"]:
                old.setdefault(Path(r["path"]).suffix.lower(), []).append(r)
        for songs in old.values():
            there = [r for r in songs if r["path"] in same]
            tried = there[:TRIED]
            if tried and all(fingerprint.fingerprint(r["path"]) == r["sound"] for r in tried):
                with self.db:                           # this version cuts such files into the same packets
                    self.db.executemany("UPDATE tracks SET sound_by = ? WHERE id = ?", [(self.maker, r["id"]) for r in songs])
            else:
                due += there
        songs = {r["path"]: r["id"] for r in due}
        done = 0
        for batch in fingerprint.fingerprints(songs):
            with self.db:
                self.db.executemany("UPDATE tracks SET sound = ?, sound_by = ? WHERE id = ?",
                                    [(sound, self.maker, songs[path]) for path, sound in batch])
            done += len(batch)
            report(self.progress, "Recognising songs by their sound", done, len(songs))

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

    def _place(self, path: str, stamp: Stamp, sound: str, songs: set[int], retagged: set[str]) -> None:
        """Whose file this is: of the song that lay there, of another one that is known, or of a new one."""
        row = self.db.execute("SELECT song FROM files WHERE path = ?", (path,)).fetchone()
        before = row[0] if row is not None else None
        if before is not None and self._still(before, path, sound):
            song = before
            retagged.add(path)
        else:
            song = self._known(sound, stamp)
            if song is None:
                tags = self._tags(path)
                song = self.library.add_song(path, tags)
                self.result.added += 1
                self.result.guessed += bool(tags["guessed"])
        if self.maker:
            self.db.execute("UPDATE tracks SET sound = ?, sound_by = ? WHERE id = ?", (sound, self.maker, song))
        self.db.execute("INSERT OR REPLACE INTO files (path, size, mtime, song, here) VALUES (?, ?, ?, ?, 1)",
                        (path, *stamp, song))
        songs |= {song} if before is None else {song, before}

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
        for r in self.db.execute("SELECT t.id, t.sound, t.sound_by FROM files f JOIN tracks t ON t.id = f.song "
                                 "WHERE NOT t.found AND f.size = ? AND f.mtime = ? ORDER BY t.id", stamp).fetchall():
            if not sound or not self._comparable(r):
                return r["id"]
        return None


__all__ = ["Look", "ScanResult"]
