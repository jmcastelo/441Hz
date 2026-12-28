"""Music catalog: which files exist, their tags, which songs are in the library, their feature-extraction status, and the
user's selections (named sets of songs that spaces are fitted on).

Stored in SQLite so it scales to large collections and can be updated incrementally:
re-scanning only touches new or modified files.

A song is not its file. It is known by the fingerprint of its sound, and has the files it lies in, one mostly. When they
change, only where it lies changes (`look.py`): a song leaves the catalogue when its user forgets it, and never because of what
happens on the disk.

The **collection** is every song in the music folders. The **library** is what was chosen from it: each song has a tick
(`chosen`), and only those with one are analysed, listed and played. A song whose tick was taken away is set aside with all its
work. Folders have ticks too (`choices`), which say what a new file in them gets; the innermost one counts.

Selections: *All music* (built in, id 1), or defined by folders, by rules on the tags
(artist contains …, year between …), or by hand (an explicit list of songs). Folder and rule
selections follow the catalog as files come and go.

Tags missing from a file are guessed from its folders and name (see `music_files.path_tags`), kept in the
catalog only (never written to the file) and listed in the track's `guessed`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .look import Look, ScanResult
from .music_files import under
from .progress import Progress
from .versions import installed_before

SONGS = """
CREATE TABLE IF NOT EXISTS tracks (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,     -- never given twice: what is worked out about a song is kept under it
    path     TEXT NOT NULL,          -- the file it is played from; where it was last, if it is not found
    found    INTEGER NOT NULL,       -- 0: none of its files is there
    sound    TEXT,                   -- its fingerprint ("": its file has no sound that can be read; NULL: not made yet) …
    sound_by TEXT,                   -- … and the version of ffmpeg that made it
    chosen   INTEGER NOT NULL DEFAULT 1,             -- 1: in the library; 0: only in the collection, or set aside
    title    TEXT,
    artist   TEXT,
    album    TEXT,
    genre    TEXT,
    year     INTEGER,
    tracknumber INTEGER,
    duration REAL,
    guessed  TEXT,                   -- tags guessed from the path ("artist,album"), "" for none, NULL: not tried
    added    REAL NOT NULL
);
"""
SCHEMA = SONGS + """
CREATE TABLE IF NOT EXISTS files (               -- where the songs lie: a file belongs to one song, and a song can have several
    path     TEXT PRIMARY KEY,
    size     INTEGER NOT NULL,
    mtime    REAL NOT NULL,
    song     INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    here     INTEGER NOT NULL        -- 0: it was not there at the last look (kept of songs that are not found)
);
CREATE TABLE IF NOT EXISTS features (
    track_id     INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    config_key   TEXT NOT NULL,
    status       TEXT NOT NULL,          -- 'ok' or 'error'
    error        TEXT,
    duration     REAL,
    tempo        REAL,
    segmentation TEXT,                   -- grid actually used: 'beats' or 'fixed'
    n_segments   INTEGER,
    updated      REAL NOT NULL,
    versions     TEXT,                   -- JSON: the libraries that analysed it (versions.py); NULL: unknown
    PRIMARY KEY (track_id, config_key)
);
CREATE TABLE IF NOT EXISTS sources (
    path     TEXT PRIMARY KEY,           -- a music folder (or single file) the user added
    added    REAL NOT NULL,
    looked   REAL                        -- when all of it had been listed for the first time: what comes later is new
);
CREATE TABLE IF NOT EXISTS choices (
    folder   TEXT PRIMARY KEY,           -- one whose tick is not that of the folder around it (without any, there is no tick)
    chosen   INTEGER NOT NULL            -- whether a new file in it joins the library
);
CREATE TABLE IF NOT EXISTS selections (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    kind       TEXT NOT NULL,            -- 'all', 'folders', 'rules' or 'manual'
    definition TEXT NOT NULL,            -- JSON: {"folders": [...]} or {"match": "all", "rules": [...]}
    standard   TEXT NOT NULL,            -- standard spaces fitted automatically: 'five' or 'all'
    created    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS selection_tracks (   -- members of 'manual' selections
    selection_id INTEGER NOT NULL REFERENCES selections(id) ON DELETE CASCADE,
    track_id     INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    PRIMARY KEY (selection_id, track_id)
);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS songs_by_sound ON tracks (sound);
CREATE INDEX IF NOT EXISTS files_by_song ON files (song);
CREATE TABLE IF NOT EXISTS joined (              -- songs that have joined the library, and may be given more than their analysis …
    song     INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    work     TEXT NOT NULL,          -- … of this kind, 'chords', 'parts' or 'notes': a row goes once it has been seen to
    PRIMARY KEY (song, work)
);
CREATE TRIGGER IF NOT EXISTS joins_new AFTER INSERT ON tracks WHEN NEW.chosen BEGIN
    INSERT OR IGNORE INTO joined (song, work) VALUES (NEW.id, 'chords'), (NEW.id, 'parts');
END;
CREATE TRIGGER IF NOT EXISTS joins_later AFTER UPDATE OF chosen ON tracks WHEN NEW.chosen AND NOT OLD.chosen BEGIN
    INSERT OR IGNORE INTO joined (song, work) VALUES (NEW.id, 'chords'), (NEW.id, 'parts');
END;
CREATE TRIGGER IF NOT EXISTS joins_new_notes AFTER INSERT ON tracks WHEN NEW.chosen BEGIN
    INSERT OR IGNORE INTO joined (song, work) VALUES (NEW.id, 'notes');
END;
CREATE TRIGGER IF NOT EXISTS joins_later_notes AFTER UPDATE OF chosen ON tracks WHEN NEW.chosen AND NOT OLD.chosen BEGIN
    INSERT OR IGNORE INTO joined (song, work) VALUES (NEW.id, 'notes');
END;
CREATE TRIGGER IF NOT EXISTS leaves AFTER UPDATE OF chosen ON tracks WHEN OLD.chosen AND NOT NEW.chosen BEGIN
    DELETE FROM joined WHERE song = NEW.id;
END;
"""
TAGS = ("title", "artist", "album", "genre", "year", "tracknumber", "duration", "guessed")
BEFORE_SOUNDS = "library-before-sounds.sqlite"      # the catalogue as it was before songs were known by their sound
ALL_MUSIC = 1          # id of the built-in selection of every song
NEW_DAYS = 30          # how long a file that came to a music folder counts as new
TRACK_FIELDS = "id, path, title, artist, album, genre, year, tracknumber, duration, guessed, found, sound, chosen"


@dataclass(slots=True)
class Track:
    id: int
    path: str
    title: str | None
    artist: str | None
    album: str | None
    genre: str | None = None
    year: int | None = None
    tracknumber: int | None = None
    duration: float | None = None
    guessed: str | None = None       # tags guessed from the file's folders and name, e.g. "artist,album"
    found: bool = True               # one of its files is there (at the last look)
    sound: str | None = None         # its fingerprint
    chosen: bool = True              # in the library

    def __post_init__(self):
        self.found, self.chosen = bool(self.found), bool(self.chosen)

    @property
    def guessed_fields(self) -> list[str]:
        return [f for f in (self.guessed or "").split(",") if f]

    @property
    def label(self) -> str:
        title = self.title or Path(self.path).stem
        return f"{self.artist} – {title}" if self.artist else title


def tick_of(path: str | Path, choices: Mapping[str, bool]) -> bool:
    """The tick of a folder, or of a new file: that of the innermost folder around it that has one (`Library.choices`), and none
    without."""
    path = Path(path)
    return next((choices[f] for f in map(str, (path, *path.parents)) if f in choices), False)


# --- selection rules -----------------------------------------------------------------

RULE_FIELDS = {"artist": "Artist", "album": "Album", "title": "Title", "genre": "Genre", "year": "Year",
               "path": "File path"}
RULE_OPS = {"contains": "contains", "not_contains": "does not contain", "is": "is", "is_not": "is not",
            "between": "is between"}


def rule_matches(track: Track, rule: dict) -> bool:
    """One rule, e.g. {"field": "artist", "op": "contains", "value": "pixies"} (case-insensitive);
    "between" takes [low, high] (inclusive) and suits years."""
    value = getattr(track, rule["field"], None)
    op, want = rule["op"], rule.get("value")
    if op == "between":
        if value is None:
            return False
        try:
            low, high = (float(w) if str(w).strip() else None for w in want)
            v = float(value)
        except (TypeError, ValueError):
            return False
        return (low is None or v >= low) and (high is None or v <= high)
    text = "" if value is None else str(value).lower()
    want = str(want or "").strip().lower()
    if op == "contains":
        return want in text
    if op == "not_contains":
        return want not in text
    if op == "is":
        return text == want
    if op == "is_not":
        return text != want
    raise ValueError(f"unknown rule operator {op!r}")


def rules_match(track: Track, definition: dict) -> bool:
    rules = definition.get("rules", [])
    if not rules:
        return False
    hits = (rule_matches(track, r) for r in rules)
    return any(hits) if definition.get("match") == "any" else all(hits)


@dataclass
class Selection:
    id: int
    name: str
    kind: str                 # 'all', 'folders', 'rules', 'manual'
    definition: dict
    standard: str = "five"    # standard spaces fitted automatically: 'five' (all of them: the name is older than the sixth, seventh and eighth) or 'all'

    @property
    def builtin(self) -> bool:
        return self.id == ALL_MUSIC

    def describe(self) -> str:
        if self.kind == "all":
            return "every song in the library"
        if self.kind == "folders":
            return "songs in " + ", ".join(Path(f).name or f for f in self.definition.get("folders", []))
        if self.kind == "rules":
            join = " or " if self.definition.get("match") == "any" else " and "
            parts = []
            for r in self.definition.get("rules", []):
                v = r.get("value")
                v = "–".join(str(x) for x in v) if isinstance(v, list) else f"'{v}'"
                parts.append(f"{RULE_FIELDS.get(r['field'], r['field']).lower()} {RULE_OPS.get(r['op'], r['op'])} {v}")
            return join.join(parts) or "no rules"
        return "songs added by hand"


class Library:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.data_dir / "library.sqlite", timeout=30)
        self.db.row_factory = sqlite3.Row
        # WAL: the GUI keeps reading while a background job writes (each thread has its own connection).
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA foreign_keys = ON")
        all_chosen = not self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'choices'").fetchone()
        self.db.executescript(SCHEMA)
        self._convert()
        if all_chosen:
            self._choose_all()
        self.db.executescript(INDEXES)
        self._migrate()

    def _convert(self) -> None:
        """A catalogue in which a song was its file: its songs, under the numbers they have, get their files. Their fingerprints
        come with the next look. A copy is kept of the catalogue as it was, for the parts of its songs took hours to make."""
        def columns() -> set[str]:
            return {r["name"] for r in self.db.execute("PRAGMA table_info(tracks)")}

        if "found" in columns():
            return
        copy = self.data_dir / BEFORE_SOUNDS
        if not copy.exists():
            partial = copy.with_suffix(".tmp")
            partial.unlink(missing_ok=True)
            to = sqlite3.connect(partial)
            try:
                self.db.backup(to)
            finally:
                to.close()
            partial.replace(copy)
        self.db.execute("PRAGMA foreign_keys = OFF")        # the old table goes, and its songs must not take their rows along
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                old = columns()
                if "found" not in old:                      # (not converted by another window meanwhile)
                    kept = ["id", "path", "added", *(t for t in TAGS if t in old)]
                    self.db.execute(SONGS.replace("tracks", "new_tracks", 1))
                    self.db.execute(f"INSERT INTO new_tracks (found, {', '.join(kept)}) SELECT 1, {', '.join(kept)} FROM tracks")
                    self.db.execute("INSERT INTO files (path, size, mtime, song, here) SELECT path, size, mtime, id, 1 FROM tracks")
                    self.db.execute("DROP TABLE tracks")    # (in this order the other tables' links go on naming `tracks`)
                    self.db.execute("ALTER TABLE new_tracks RENAME TO tracks")
        finally:
            self.db.execute("PRAGMA foreign_keys = ON")

    def _choose_all(self) -> None:
        """A catalogue from before there was a choice: all its songs are in the library, and so will be new ones."""
        with self.db:
            if "chosen" not in {r["name"] for r in self.db.execute("PRAGMA table_info(tracks)")}:
                self.db.execute("ALTER TABLE tracks ADD COLUMN chosen INTEGER NOT NULL DEFAULT 1")
            self.db.execute("INSERT OR IGNORE INTO choices (folder, chosen) SELECT path, 1 FROM sources")

    def _migrate(self) -> None:
        with self.db:
            if "versions" not in {r["name"] for r in self.db.execute("PRAGMA table_info(features)")}:
                # Songs analysed before versions were recorded: known where the library now installed was
                # already there when the song was analysed.
                self.db.execute("ALTER TABLE features ADD COLUMN versions TEXT")
                rows = self.db.execute("SELECT rowid, updated FROM features WHERE status = 'ok'").fetchall()
                known = [(json.dumps(v), r["rowid"]) for r in rows if (v := installed_before(r["updated"]))]
                self.db.executemany("UPDATE features SET versions = ? WHERE rowid = ?", known)
            if "looked" not in {r["name"] for r in self.db.execute("PRAGMA table_info(sources)")}:
                self.db.execute("ALTER TABLE sources ADD COLUMN looked REAL")
                self.db.execute("UPDATE sources SET looked = ? WHERE EXISTS (SELECT 1 FROM tracks)", (time.time(),))
            self.db.execute(
                "INSERT OR IGNORE INTO selections (id, name, kind, definition, standard, created) "
                "VALUES (?, 'All music', 'all', '{}', 'five', ?)", (ALL_MUSIC, time.time()))

    def close(self) -> None:
        self.db.close()

    def changes(self) -> tuple[int, int]:
        """Another value whenever something was written to the catalogue, here or by a job with a connection of its own."""
        return self.db.execute("PRAGMA data_version").fetchone()[0], self.db.total_changes

    # --- songs and their files ------------------------------------------------------

    def scan(self, roots: Iterable[str | Path], complete: bool = False, progress: Progress | None = None,
             has_work: Callable[[int], bool] | None = None) -> ScanResult:
        """Look at these folders and take in what is new or has changed (`look.py`). `complete`: they are all the music folders,
        so songs that are not there are not found. `has_work`: whether anything has been worked out about a song (default: it
        has been analysed)."""
        return Look(self, [Path(r).expanduser().resolve() for r in roots], complete, progress, has_work or self.was_analysed).run()

    def scan_sources(self, progress: Progress | None = None, has_work: Callable[[int], bool] | None = None) -> ScanResult:
        """Look at every music folder."""
        result = self.scan(self.sources(), complete=True, progress=progress, has_work=has_work)
        with self.db:
            self.db.execute("UPDATE sources SET looked = ? WHERE looked IS NULL", (time.time(),))
        return result

    def add_song(self, path: str, tags: dict, chosen: bool = True) -> int:
        """A new song, played from this file. (Its row in `files` is left to the caller.)"""
        song = self.db.execute("INSERT INTO tracks (path, found, added, chosen) VALUES (?, 1, ?, ?)",
                               (path, time.time(), chosen)).lastrowid
        self.set_tags(song, tags)
        return song

    def set_tags(self, track_id: int, tags: dict) -> bool:
        """Store a file's tags. Whether they are others than the song had."""
        new = tuple(-1.0 if t == "duration" and tags[t] is None else tags.get(t, "" if t == "guessed" else None) for t in TAGS)
        old = self.db.execute(f"SELECT {', '.join(TAGS)} FROM tracks WHERE id = ?", (track_id,)).fetchone()
        self.db.execute(f"UPDATE tracks SET {', '.join(f'{t} = ?' for t in TAGS)} WHERE id = ?", (*new, track_id))
        return tuple(old) != new

    def paths(self) -> set[str]:
        """Every file of every song."""
        return {r[0] for r in self.db.execute("SELECT path FROM files")} | {r[0] for r in self.db.execute("SELECT path FROM tracks")}

    def forget(self, track_ids: Iterable[int]) -> None:
        """Take songs out of the catalogue. If their files are there, the next look takes them for new songs."""
        with self.db:
            self.db.executemany("DELETE FROM tracks WHERE id = ?", [(int(t),) for t in track_ids])

    def _places(self) -> Iterable[tuple[str, int]]:
        """(file, song) of every file, and of the last one of the songs that are not found."""
        return self.db.execute("SELECT path, song FROM files UNION SELECT path, id FROM tracks WHERE NOT found ORDER BY path")

    def places(self) -> dict[int, list[str]]:
        """{song: the files it lies in, or, if it is not found, where it was last}."""
        out: dict[int, list[str]] = {}
        for path, song in self.db.execute("SELECT path, song FROM files"):
            if song in out:
                out[song].append(path)
            else:
                out[song] = [path]
        for path, song in self.db.execute("SELECT path, id FROM tracks WHERE NOT found"):
            if path not in out.setdefault(song, []):
                out[song].append(path)
        for paths in out.values():
            if len(paths) > 1:
                paths.sort()
        return out

    def _songs_under(self, folders: Sequence[str]) -> set[int]:
        """The songs with a file in these folders, or that had their last one there."""
        return {song for path, song in self._places() if any(under(path, f) for f in folders)}

    def new(self) -> set[int]:
        """The songs that came to a music folder in the last `NEW_DAYS` days, and not when it was listed for the first time. (One that
        came to a folder known for long is new, although a larger folder around that was added since.)"""
        looked = {r[0]: r[1] for r in self.db.execute("SELECT path, looked FROM sources WHERE looked IS NOT NULL")}
        if not looked:
            return set()
        since = max(time.time() - NEW_DAYS * 86400, min(looked.values()))
        came = self.db.execute("SELECT id, path, added FROM tracks WHERE added > ?", (since,)).fetchall()
        return {r["id"] for r in came
                if any(r["added"] > at for folder, at in looked.items() if under(r["path"], folder))}

    # --- the ticks: what of the collection is in the library ----------------------------

    def choose(self, track_ids: Iterable[int], chosen: bool = True) -> None:
        """Put songs in the library, or set them aside with all their work."""
        with self.db:
            self.db.executemany("UPDATE tracks SET chosen = ? WHERE id = ?", [(bool(chosen), int(t)) for t in track_ids])

    def choose_folder(self, folder: str | Path, chosen: bool = True) -> None:
        """The same with all the songs of a folder, now and from now on: a new file in it gets the same tick, whatever was chosen
        for the folders inside it before."""
        folder = str(folder)
        inside = [(f,) for f in self.choices() if under(f, folder)]
        songs = self._songs_under([folder])
        with self.db:
            self.db.executemany("DELETE FROM choices WHERE folder = ?", inside)
            if self.chosen_in(folder) != chosen:
                self.db.execute("INSERT INTO choices (folder, chosen) VALUES (?, ?)", (folder, bool(chosen)))
            self.db.executemany("UPDATE tracks SET chosen = ? WHERE id = ?", [(bool(chosen), t) for t in songs])

    def joined(self, work: str) -> list[int]:
        """The songs that have joined the library and still wait to be seen to for this kind of work."""
        return [r[0] for r in self.db.execute("SELECT song FROM joined WHERE work = ? ORDER BY song", (work,))]

    def seen_to(self, work: str, track_ids: Iterable[int]) -> None:
        """These songs wait no longer: they have it, it could not be done, or it is not wanted."""
        with self.db:
            self.db.executemany("DELETE FROM joined WHERE song = ? AND work = ?", [(int(t), work) for t in track_ids])

    def choices(self) -> dict[str, bool]:
        """{folder: its tick} of the folders whose tick is not that of the folder around them."""
        return {r[0]: bool(r[1]) for r in self.db.execute("SELECT folder, chosen FROM choices ORDER BY folder")}

    def chosen_in(self, path: str | Path, choices: dict[str, bool] | None = None) -> bool:
        """`tick_of` a folder, or of a new file."""
        return tick_of(path, self.choices() if choices is None else choices)

    def collection(self) -> list[Track]:
        """Every song of the collection, in the library or not."""
        return self._read("FROM tracks t ORDER BY artist, album, title, path")

    def folders(self) -> dict[str, tuple[int, int]]:
        """{folder: (songs in it and in the folders inside it, those of them in the library)}, from the music folders down.
        A song that is not found counts where it was last."""
        songs: dict[str, set[int]] = {s: set() for s in self.sources()}
        chosen = {r[0] for r in self.db.execute("SELECT id FROM tracks WHERE chosen")}
        sources = set(songs)
        for path, song in self.db.execute("SELECT path, song FROM files").fetchall():
            around = [str(p) for p in Path(path).parents]
            top = max((i for i, f in enumerate(around) if f in sources), default=-1)
            for folder in around[:top + 1]:
                songs.setdefault(folder, set()).add(song)
            if path in sources:                             # a music "folder" that is a single file
                songs[path].add(song)
        return {f: (len(s), len(s & chosen)) for f, s in sorted(songs.items())}

    # --- music folders --------------------------------------------------------------

    def sources(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT path FROM sources ORDER BY path")]

    def add_source(self, path: str | Path, chosen: bool = True) -> str:
        """Add a music folder: all of it to the library, or (not `chosen`) only to the collection, to choose from. What was chosen
        before inside it, when it was a music folder of its own, stays as it is."""
        path = str(Path(path).expanduser().resolve())
        sources = self.sources()
        if path not in sources:
            with self.db:
                self.db.execute("INSERT INTO sources (path, added) VALUES (?, ?)", (path, time.time()))
                if chosen and not self.chosen_in(path):
                    self.db.execute("INSERT OR REPLACE INTO choices (folder, chosen) VALUES (?, 1)", (path,))
            if chosen and any(under(path, s) for s in sources):         # it was in the collection
                self.choose_folder(path)
        return path

    def remove_source(self, path: str | Path) -> list[int]:
        """Forget a music folder, its ticks, and the songs only it contained. Returns the removed track ids."""
        removed = self.only_in(path)
        with self.db:
            self.db.execute("DELETE FROM sources WHERE path = ?", (str(path),))
            left = self.sources()
            self.db.executemany("DELETE FROM choices WHERE folder = ?",
                                [(f,) for f in self.choices() if not any(under(f, s) for s in left)])
        self.forget(removed)
        return removed

    def only_in(self, path: str | Path) -> list[int]:
        """The songs that would be forgotten with a music folder: those without a file in another one."""
        others = [s for s in self.sources() if s != str(path)]
        return sorted(self._songs_under([str(path)]) - self._songs_under(others))

    # --- queries --------------------------------------------------------------------

    # Of the songs in the library, unless said otherwise: those set aside are as if they were not there.

    def _read(self, which: str, values: tuple = ()) -> list[Track]:
        cursor = self.db.cursor()
        cursor.row_factory = None           # (plain tuples: of a large collection, half the time)
        return [Track(*r) for r in cursor.execute(f"SELECT {', '.join(f't.{c}' for c in TRACK_FIELDS.split(', '))} {which}", values)]

    def tracks(self) -> list[Track]:
        """The songs in the library."""
        return self._read("FROM tracks t WHERE chosen ORDER BY artist, album, title, path")

    def search(self, text: str) -> list[Track]:
        return self._read("FROM tracks t WHERE chosen AND (title LIKE ? OR artist LIKE ? OR album LIKE ? OR genre LIKE ? OR "
                          "path LIKE ?) ORDER BY artist, album, title, path", (f"%{text}%",) * 5)

    def pending(self, config_key: str, retry_errors: bool = False) -> list[Track]:
        """Songs without features for this configuration, whose file is there."""
        return self._read("FROM tracks t LEFT JOIN features f ON f.track_id = t.id AND f.config_key = ? "
                          "WHERE t.chosen AND t.found AND (f.track_id IS NULL" + " OR f.status = 'error'" * retry_errors
                          + ") ORDER BY t.id", (config_key,))

    def analysed(self, config_key: str) -> list[Track]:
        return self._read("FROM tracks t JOIN features f ON f.track_id = t.id "
                          "WHERE t.chosen AND f.config_key = ? AND f.status = 'ok' ORDER BY t.id", (config_key,))

    def record_features(self, track_id: int, config_key: str, *, status: str, error: str | None = None,
                        duration: float | None = None, tempo: float | None = None,
                        segmentation: str | None = None, n_segments: int | None = None,
                        versions: dict[str, str] | None = None) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO features "
                "(track_id, config_key, status, error, duration, tempo, segmentation, n_segments, updated, versions) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (track_id, config_key, status, error, duration, tempo, segmentation, n_segments, time.time(),
                 json.dumps(versions) if versions else None),
            )

    def was_analysed(self, track_id: int) -> bool:
        """With any configuration, whether it is in the library or not."""
        return self.db.execute("SELECT 1 FROM features WHERE track_id = ? AND status = 'ok'", (track_id,)).fetchone() is not None

    def ever_analysed(self) -> set[int]:
        """The songs for which `was_analysed` is true."""
        return {r[0] for r in self.db.execute("SELECT DISTINCT track_id FROM features WHERE status = 'ok'")}

    def lost(self) -> list[Track]:
        """The songs of the collection that are not found."""
        return self._read("FROM tracks t WHERE NOT found ORDER BY id")

    def analysis_times(self, config_key: str) -> dict[int, float]:
        """{track id: when it was analysed} of the analysed songs, also those set aside."""
        return dict(self.db.execute("SELECT track_id, updated FROM features WHERE config_key = ? AND status = 'ok'",
                                    (config_key,)).fetchall())

    def analysis_versions(self, config_key: str, package: str) -> dict[int, str]:
        """{track id: the version of `package` that analysed it ("" if unknown)} of the analysed songs, also those set aside."""
        rows = self.db.execute("SELECT track_id, versions FROM features WHERE config_key = ? AND status = 'ok'",
                               (config_key,))
        return {r["track_id"]: json.loads(r["versions"] or "{}").get(package, "") for r in rows}

    def analysis_keys(self) -> list[str]:
        """The configurations songs were analysed with."""
        return [r[0] for r in self.db.execute("SELECT DISTINCT config_key FROM features")]

    def count_analysed(self, config_key: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM features WHERE config_key = ? AND status = 'ok'",
                               (config_key,)).fetchone()[0]

    def forget_analysis(self, config_key: str, track_ids: Iterable[int] | None = None) -> None:
        """Drop the record of one configuration: every song's, or that of these songs."""
        with self.db:
            if track_ids is None:
                self.db.execute("DELETE FROM features WHERE config_key = ?", (config_key,))
            else:
                self.db.executemany("DELETE FROM features WHERE config_key = ? AND track_id = ?", [(config_key, int(t)) for t in track_ids])

    def failures(self, config_key: str) -> dict[int, str]:
        """{song that could not be analysed: why}."""
        return dict(self.db.execute("SELECT track_id, COALESCE(error, '') FROM features WHERE config_key = ? AND status = 'error'",
                                    (config_key,)).fetchall())

    def stats(self, config_key: str) -> dict:
        """How many songs there are, are analysed ("ok"), could not be ("error"), wait for it, and are not found. Those that could
        not be, and those that wait, are songs whose file is there."""
        total, lost = self.db.execute("SELECT COUNT(*), COUNT(*) - COALESCE(SUM(found), 0) FROM tracks WHERE chosen").fetchone()
        counts = {(r[0], r[1]): r[2] for r in self.db.execute(
            "SELECT f.status, t.found, COUNT(*) FROM features f JOIN tracks t ON t.id = f.track_id "
            "WHERE t.chosen AND f.config_key = ? GROUP BY f.status, t.found", (config_key,))}
        there = {status: counts.get((status, 1), 0) for status in ("ok", "error")}
        return {"tracks": total, "ok": there["ok"] + counts.get(("ok", 0), 0), "error": there["error"],
                "pending": total - lost - there["ok"] - there["error"], "lost": lost}

    # --- selections -----------------------------------------------------------------

    def selections(self) -> list[Selection]:
        rows = self.db.execute("SELECT id, name, kind, definition, standard FROM selections "
                               "ORDER BY id != ?, lower(name)", (ALL_MUSIC,))
        return [Selection(r["id"], r["name"], r["kind"], json.loads(r["definition"]), r["standard"]) for r in rows]

    def selection(self, selection_id: int) -> Selection | None:
        return next((s for s in self.selections() if s.id == selection_id), None)

    def add_selection(self, name: str, kind: str, definition: dict | None = None, standard: str = "five",
                      track_ids: Iterable[int] = ()) -> int:
        if kind not in ("folders", "rules", "manual"):
            raise ValueError(f"unknown selection kind {kind!r}")
        with self.db:
            cur = self.db.execute(
                "INSERT INTO selections (name, kind, definition, standard, created) VALUES (?, ?, ?, ?, ?)",
                (name.strip(), kind, json.dumps(definition or {}), standard, time.time()))
            sid = cur.lastrowid
        if kind == "manual":
            self.add_to_selection(sid, track_ids)
        return sid

    def update_selection(self, selection_id: int, name: str | None = None, definition: dict | None = None,
                         standard: str | None = None) -> None:
        with self.db:
            if name is not None and selection_id != ALL_MUSIC:
                self.db.execute("UPDATE selections SET name=? WHERE id=?", (name.strip(), selection_id))
            if definition is not None and selection_id != ALL_MUSIC:
                self.db.execute("UPDATE selections SET definition=? WHERE id=?", (json.dumps(definition), selection_id))
            if standard is not None:
                self.db.execute("UPDATE selections SET standard=? WHERE id=?", (standard, selection_id))

    def delete_selection(self, selection_id: int) -> None:
        if selection_id == ALL_MUSIC:
            raise ValueError("'All music' cannot be deleted")
        with self.db:
            self.db.execute("DELETE FROM selections WHERE id=?", (selection_id,))

    def add_to_selection(self, selection_id: int, track_ids: Iterable[int]) -> None:
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO selection_tracks (selection_id, track_id) VALUES (?, ?)",
                                [(selection_id, int(t)) for t in track_ids])

    def remove_from_selection(self, selection_id: int, track_ids: Iterable[int]) -> None:
        with self.db:
            self.db.executemany("DELETE FROM selection_tracks WHERE selection_id=? AND track_id=?",
                                [(selection_id, int(t)) for t in track_ids])

    def selection_track_ids(self, sel: Selection | int, tracks: list[Track] | None = None) -> list[int]:
        """Ids of the library's songs in a selection (analysed or not), sorted. A selection made by hand keeps its songs that are
        set aside, and has them again when they are back."""
        sel = self.selection(sel) if isinstance(sel, int) else sel
        if sel is None:
            return []
        if sel.kind == "manual":
            return sorted(r[0] for r in self.db.execute(
                "SELECT track_id FROM selection_tracks JOIN tracks ON id = track_id WHERE chosen AND selection_id=?", (sel.id,)))
        tracks = self.tracks() if tracks is None else tracks
        if sel.kind == "all":
            return sorted(t.id for t in tracks)
        if sel.kind == "folders":
            inside = self._songs_under(sel.definition.get("folders", []))
            return sorted(t.id for t in tracks if t.id in inside)
        return sorted(t.id for t in tracks if rules_match(t, sel.definition))

    def errors(self, config_key: str) -> list[tuple[str, str]]:
        rows = self.db.execute(
            "SELECT t.path, f.error FROM features f JOIN tracks t ON t.id = f.track_id "
            "WHERE f.config_key = ? AND f.status = 'error' AND t.found AND t.chosen", (config_key,)
        )
        return [(r[0], r[1]) for r in rows]
