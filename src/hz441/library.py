"""Music catalog: which files exist, their tags, their feature-extraction status, and the
user's selections (named sets of songs that spaces are fitted on).

Stored in SQLite so it scales to large collections and can be updated incrementally:
re-scanning only touches new or modified files.

Selections: *All music* (built in, id 1), or defined by music folders, by rules on the tags
(artist contains …, year between …), or by hand (an explicit list of songs). Folder and rule
selections follow the catalog as files come and go.

Tags missing from a file are guessed from its folders and name (see `path_tags`), kept in the
catalog only (never written to the file) and listed in the track's `guessed`.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .config import AUDIO_EXTENSIONS
from .progress import Progress, report
from .versions import installed_before

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id       INTEGER PRIMARY KEY,
    path     TEXT NOT NULL UNIQUE,
    size     INTEGER NOT NULL,
    mtime    REAL NOT NULL,
    title    TEXT,
    artist   TEXT,
    album    TEXT,
    added    REAL NOT NULL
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
    added    REAL NOT NULL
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

# Columns added after the first release (added to existing catalogs on open).
TRACK_COLUMNS = {"genre": "TEXT", "year": "INTEGER", "tracknumber": "INTEGER", "duration": "REAL",
                 "guessed": "TEXT"}   # tags guessed from the path ("artist,album"), "" for none, NULL: not tried
ALL_MUSIC = 1          # id of the built-in selection of every song
TRACK_FIELDS = "id, path, title, artist, album, genre, year, tracknumber, duration, guessed"


@dataclass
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

    @property
    def guessed_fields(self) -> list[str]:
        return [f for f in (self.guessed or "").split(",") if f]

    @property
    def label(self) -> str:
        title = self.title or Path(self.path).stem
        return f"{self.artist} – {title}" if self.artist else title


@dataclass
class ScanResult:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    guessed: int = 0                                     # tracks given tags guessed from their path
    removed_ids: list[int] = field(default_factory=list)  # tracks dropped (their features are stale)
    changed_ids: list[int] = field(default_factory=list)  # tracks whose audio changed

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


def iter_audio_files(roots: Iterable[str | Path]) -> Iterator[Path]:
    """The audio files under `roots`, in name order: the disk's own order differs from one computer to
    another, and new songs are numbered in the order they are found."""
    for root in roots:
        root = Path(root).expanduser()
        if root.is_file():
            if root.suffix.lower() in AUDIO_EXTENSIONS:
                yield root.resolve()
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()                 # in place: os.walk then follows this order
            for name in sorted(filenames):
                if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                    yield (Path(dirpath) / name).resolve()


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _root_of(path: Path, roots: list[Path]) -> Path | None:
    """The music folder `path` was found in (the deepest one, if nested)."""
    best = None
    for r in roots:
        base = r.parent if r.suffix and not r.is_dir() else r
        if (path == base or base in path.parents) and (best is None or len(base.parts) > len(best.parts)):
            best = base
    return best


def _leading_int(text: str | None) -> int | None:
    m = re.match(r"\s*(\d+)", text or "")
    return int(m.group(1)) if m else None


def read_tags(path: Path) -> dict:
    """title, artist, album, genre, year, tracknumber (None when missing) and duration (s)."""
    tags = dict.fromkeys(("title", "artist", "album", "genre", "year", "tracknumber", "duration"))
    try:
        import mutagen

        meta = mutagen.File(str(path), easy=True)
    except Exception:
        return tags
    if meta is None:
        return tags
    info = getattr(meta, "info", None)
    if info is not None and getattr(info, "length", None):
        tags["duration"] = float(info.length)
    if meta.tags is None:
        return tags

    def first(key: str) -> str | None:
        try:
            values = meta.tags.get(key)
        except Exception:  # some formats raise for keys they do not support
            return None
        return str(values[0]).strip() or None if values else None

    tags.update(title=first("title"), artist=first("artist"), album=first("album"), genre=first("genre"))
    year = re.match(r"\s*(\d{4})", first("date") or "")   # "1989", "1989-04-17", "20190112"
    tags["year"] = int(year.group(1)) if year else None
    tags["tracknumber"] = _leading_int(first("tracknumber"))   # "3/12" -> 3
    return tags


# --- tags from the path ------------------------------------------------------------

GUESSABLE = ("title", "artist", "album", "year", "tracknumber")
_DISC = re.compile(r"(?:cd|disc|disk)\s*\d+", re.IGNORECASE)          # "CD 2", "Disc1": not an album
_YEAR = re.compile(r"(?:1[89]|20)\d\d")
_TRACK = re.compile(r"(?:\d{1,2}[-.])?(\d{1,3})(?:\s*[-._)]\s*|\s+)(?=\S)")   # "04 - ", "05 ", "1-04 "
_YEAR_AROUND = re.compile(r"^[(\[]((?:1[89]|20)\d\d)[)\]]\s*|\s*[(\[]((?:1[89]|20)\d\d)[)\]]$")  # "(2009) X", "X (2018)"
_TRAILING_TRACK = re.compile(r"\s+-\s+(\d{1,3})$")                   # "Carmina Burana - 02"


# Tags that only stand in for a missing one: "Track 5", "Pista 05", "Unknown artist", "Untitled".
_PLACEHOLDER = re.compile(r"(?:(?:audio\s*)?track|pista|piste|titel|traccia|faixa|title|t[ií]tulo)\s*\d*"
                          r"|(?:unknown|desconocid[oa]|inconnu|unbekannt|untitled|sin t[ií]tulo)"
                          r"(?:\s+(?:artist|album|title|artista|[aá]lbum))?", re.IGNORECASE)


def _missing(value) -> bool:
    return value is None or (isinstance(value, str) and _PLACEHOLDER.fullmatch(value.strip()) is not None)


def _drop_prefix(text: str, prefix: str | None) -> str:
    """'Pixies - Debaser' without 'Pixies - ' (case-insensitive), else unchanged."""
    if prefix and text.lower().startswith(prefix.lower() + " - "):
        return text[len(prefix) + 3:].strip()
    return text


def path_tags(path: str | Path, root: str | Path | None = None) -> dict:
    """Tags read from a file's folders and name, for files that lack them. Only the folders below
    `root` (the music folder) are read; without it, the two folders above the file. Understood:

    - folders: `Artist/Album`, `Artist/Artist - Album`, `Artist/Artist - 1979 - Album`,
      `Artist/1979 - Album`, a disc folder (`CD 2`, `Disc 1`) below the album, or a single folder
      `Artist - Album` (or just `Artist`);
    - file names: `04 - Title`, `04 Title`, `1-04 Title`, `Artist - Title` (when the folders do not
      name the artist), `Artist - Album - 02`, each without what the folders already gave.

    Returns the tags found among title, artist, album, year and tracknumber."""
    path = Path(path)
    if root is not None and Path(root) in path.parents:
        folders = list(path.parent.relative_to(root).parts)
    else:
        folders = [p.name for p in (path.parent.parent, path.parent) if p.name]
    if folders and _DISC.fullmatch(folders[-1].strip()):
        folders = folders[:-1]
    out: dict = {}
    artist_dir = folders[-2].strip() if len(folders) >= 2 else None
    if folders:
        album_dir = folders[-1].strip()
        parts = [p.strip() for p in album_dir.split(" - ")]
        if len(parts) >= 3 and _YEAR.fullmatch(parts[1]):
            out.update(artist=parts[0], year=int(parts[1]), album=" - ".join(parts[2:]))
        elif len(parts) >= 2 and _YEAR.fullmatch(parts[0]):
            out.update(year=int(parts[0]), album=" - ".join(parts[1:]))
        elif len(parts) >= 2 and (artist_dir is None or parts[0].lower() == artist_dir.lower()):
            out.update(artist=parts[0], album=" - ".join(parts[1:]))
        elif artist_dir is None:
            out["artist"] = album_dir                 # a single folder: the artist's
        else:
            out["album"] = album_dir
        if "year" not in out and out.get("album") and (m := _YEAR_AROUND.search(out["album"])):
            out["year"] = int(m.group(1) or m.group(2))
            out["album"] = (out["album"][:m.start()] + out["album"][m.end():]).strip() or out["album"]
        if artist_dir and "artist" not in out:
            out["artist"] = artist_dir

    stem = path.stem.strip()
    if re.fullmatch(r"\d{1,3}", stem):
        return out | {"tracknumber": int(stem)}
    m = _TRACK.match(stem)
    if m:
        out["tracknumber"], stem = int(m.group(1)), stem[m.end():]
    if out.get("artist"):
        stem = _drop_prefix(stem, out["artist"])
    elif " - " in stem:
        artist, stem = (p.strip() for p in stem.split(" - ", 1))
        out["artist"] = artist
    rest = _drop_prefix(stem, out.get("album"))
    if re.fullmatch(r"\d{1,3}", rest):                 # "Album - 02": the title keeps the album
        out.setdefault("tracknumber", int(rest))
    else:
        stem = rest
    if "tracknumber" not in out:
        m = _TRACK.match(stem)
        if m:
            out["tracknumber"], stem = int(m.group(1)), stem[m.end():]
        elif m := _TRAILING_TRACK.search(stem):
            out["tracknumber"] = int(m.group(1))     # the title keeps it: "Carmina Burana - 02"
    stem = stem.strip(" -_.")
    if stem:
        out["title"] = stem
    return out


def fill_from_path(tags: dict, path: str | Path, root: str | Path | None = None) -> dict:
    """`tags` with its missing title, artist, album, year and track number (or placeholders such as
    "Track 5" and "Unknown artist") guessed from the path,
    and `guessed` naming those guessed ("" if none)."""
    found = path_tags(path, root)
    guessed = [k for k in GUESSABLE if _missing(tags.get(k)) and found.get(k) is not None]
    return tags | {k: found[k] for k in guessed} | {"guessed": ",".join(guessed)}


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
            return "every song in the music folders"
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
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(tracks)")}
        with self.db:
            for col, kind in TRACK_COLUMNS.items():
                if col not in have:
                    self.db.execute(f"ALTER TABLE tracks ADD COLUMN {col} {kind}")
            if "versions" not in {r["name"] for r in self.db.execute("PRAGMA table_info(features)")}:
                # Songs analysed before versions were recorded: known where the library now installed was
                # already there when the song was analysed.
                self.db.execute("ALTER TABLE features ADD COLUMN versions TEXT")
                rows = self.db.execute("SELECT rowid, updated FROM features WHERE status = 'ok'").fetchall()
                known = [(json.dumps(v), r["rowid"]) for r in rows if (v := installed_before(r["updated"]))]
                self.db.executemany("UPDATE features SET versions = ? WHERE rowid = ?", known)
            self.db.execute(
                "INSERT OR IGNORE INTO selections (id, name, kind, definition, standard, created) "
                "VALUES (?, 'All music', 'all', '{}', 'five', ?)", (ALL_MUSIC, time.time()))

    def close(self) -> None:
        self.db.close()

    # --- scanning -------------------------------------------------------------------

    def scan(self, roots: Iterable[str | Path], prune: bool = False,
             progress: Progress | None = None) -> ScanResult:
        """Add new files and refresh modified ones. With `prune`, drop tracks whose file is gone."""
        result = ScanResult()
        now = time.time()
        roots = [Path(r).expanduser().resolve() for r in roots]
        with self.db:
            for n, path in enumerate(iter_audio_files(roots), 1):
                if n % 50 == 0:
                    report(progress, "Scanning", n, 0)
                stat = path.stat()
                row = self.db.execute(
                    "SELECT id, size, mtime, duration, guessed FROM tracks WHERE path = ?", (str(path),)
                ).fetchone()
                root = _root_of(path, roots)
                if row and row["size"] == stat.st_size and row["mtime"] == stat.st_mtime:
                    result.unchanged += 1
                    if row["duration"] is None or row["guessed"] is None:
                        # catalogued before tags were extended or guessed: read the tags again
                        result.guessed += self._set_tags(row["id"], fill_from_path(read_tags(path), path, root))
                    continue
                tags = fill_from_path(read_tags(path), path, root)
                if row:
                    self.db.execute("UPDATE tracks SET size=?, mtime=? WHERE id=?",
                                    (stat.st_size, stat.st_mtime, row["id"]))
                    result.guessed += self._set_tags(row["id"], tags)
                    # The audio changed, so any cached features are stale.
                    self.db.execute("DELETE FROM features WHERE track_id = ?", (row["id"],))
                    result.updated += 1
                    result.changed_ids.append(row["id"])
                else:
                    cur = self.db.execute(
                        "INSERT INTO tracks (path, size, mtime, added) VALUES (?, ?, ?, ?)",
                        (str(path), stat.st_size, stat.st_mtime, now),
                    )
                    result.guessed += self._set_tags(cur.lastrowid, tags)
                    result.added += 1
            if prune:
                for row in self.db.execute("SELECT id, path FROM tracks").fetchall():
                    if not Path(row["path"]).exists():
                        self.db.execute("DELETE FROM tracks WHERE id = ?", (row["id"],))
                        result.removed += 1
                        result.removed_ids.append(row["id"])
        return result

    def _set_tags(self, track_id: int, tags: dict) -> int:
        """Store a file's tags; 1 if some were guessed from its path, else 0."""
        self.db.execute(
            "UPDATE tracks SET title=?, artist=?, album=?, genre=?, year=?, tracknumber=?, duration=?, guessed=? "
            "WHERE id=?",
            (tags["title"], tags["artist"], tags["album"], tags["genre"], tags["year"], tags["tracknumber"],
             tags["duration"] if tags["duration"] is not None else -1.0, tags.get("guessed", ""), track_id))
        return int(bool(tags.get("guessed")))

    # --- music folders --------------------------------------------------------------

    def sources(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT path FROM sources ORDER BY path")]

    def add_source(self, path: str | Path) -> str:
        path = str(Path(path).expanduser().resolve())
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO sources (path, added) VALUES (?, ?)", (path, time.time()))
        return path

    def remove_source(self, path: str | Path) -> list[int]:
        """Forget a music folder and the tracks only it contained. Returns the removed track ids."""
        path = str(path)
        with self.db:
            self.db.execute("DELETE FROM sources WHERE path = ?", (path,))
            others = self.sources()
            removed = []
            for row in self.db.execute("SELECT id, path FROM tracks").fetchall():
                p = row["path"]
                if _under(p, path) and not any(_under(p, o) for o in others):
                    removed.append(row["id"])
            self.db.executemany("DELETE FROM tracks WHERE id = ?", [(i,) for i in removed])
        return removed

    def scan_sources(self, progress: Progress | None = None) -> ScanResult:
        """Rescan every music folder: add new files, refresh changed ones, drop missing ones."""
        return self.scan(self.sources(), prune=True, progress=progress)

    # --- queries --------------------------------------------------------------------

    def tracks(self, ids: Iterable[int] | None = None) -> list[Track]:
        cols = TRACK_FIELDS
        if ids is None:
            rows = self.db.execute(f"SELECT {cols} FROM tracks ORDER BY artist, album, title, path")
        else:
            ids = list(ids)
            marks = ",".join("?" * len(ids))
            rows = self.db.execute(f"SELECT {cols} FROM tracks WHERE id IN ({marks})", ids)
        return [Track(**dict(r)) for r in rows]

    def search(self, text: str) -> list[Track]:
        like = f"%{text}%"
        rows = self.db.execute(
            f"SELECT {TRACK_FIELDS} FROM tracks "
            "WHERE title LIKE ? OR artist LIKE ? OR album LIKE ? OR genre LIKE ? OR path LIKE ? "
            "ORDER BY artist, album, title, path",
            (like, like, like, like, like),
        )
        return [Track(**dict(r)) for r in rows]

    def pending(self, config_key: str, retry_errors: bool = False) -> list[Track]:
        """Tracks without features for this configuration."""
        cond = "f.track_id IS NULL" + ("" if not retry_errors else " OR f.status = 'error'")
        rows = self.db.execute(
            "SELECT " + ", ".join(f"t.{c}" for c in TRACK_FIELDS.split(", ")) + " FROM tracks t "
            "LEFT JOIN features f ON f.track_id = t.id AND f.config_key = ? "
            f"WHERE {cond} ORDER BY t.id",
            (config_key,),
        )
        return [Track(**dict(r)) for r in rows]

    def analysed(self, config_key: str) -> list[Track]:
        rows = self.db.execute(
            "SELECT " + ", ".join(f"t.{c}" for c in TRACK_FIELDS.split(", ")) + " FROM tracks t "
            "JOIN features f ON f.track_id = t.id "
            "WHERE f.config_key = ? AND f.status = 'ok' ORDER BY t.id",
            (config_key,),
        )
        return [Track(**dict(r)) for r in rows]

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

    def analysis_times(self, config_key: str) -> dict[int, float]:
        """{track id: when it was analysed} of the analysed songs."""
        return dict(self.db.execute("SELECT track_id, updated FROM features WHERE config_key = ? AND status = 'ok'",
                                    (config_key,)).fetchall())

    def analysis_versions(self, config_key: str, package: str) -> dict[int, str]:
        """{track id: the version of `package` that analysed it ("" if unknown)} of the analysed songs."""
        rows = self.db.execute("SELECT track_id, versions FROM features WHERE config_key = ? AND status = 'ok'",
                               (config_key,))
        return {r["track_id"]: json.loads(r["versions"] or "{}").get(package, "") for r in rows}

    def analysis_keys(self) -> list[str]:
        """The configurations songs were analysed with."""
        return [r[0] for r in self.db.execute("SELECT DISTINCT config_key FROM features")]

    def count_analysed(self, config_key: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM features WHERE config_key = ? AND status = 'ok'",
                               (config_key,)).fetchone()[0]

    def forget_analysis(self, config_key: str) -> None:
        """Drop every song's record of one configuration."""
        with self.db:
            self.db.execute("DELETE FROM features WHERE config_key = ?", (config_key,))

    def stats(self, config_key: str) -> dict:
        total = self.db.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
        counts = dict(self.db.execute(
            "SELECT status, COUNT(*) FROM features WHERE config_key = ? GROUP BY status", (config_key,)
        ).fetchall())
        return {"tracks": total, "ok": counts.get("ok", 0), "error": counts.get("error", 0),
                "pending": total - counts.get("ok", 0) - counts.get("error", 0)}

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
        """Ids of the catalogued songs in a selection (analysed or not), sorted."""
        sel = self.selection(sel) if isinstance(sel, int) else sel
        if sel is None:
            return []
        if sel.kind == "manual":
            return sorted(r[0] for r in self.db.execute(
                "SELECT track_id FROM selection_tracks WHERE selection_id=?", (sel.id,)))
        tracks = self.tracks() if tracks is None else tracks
        if sel.kind == "all":
            return sorted(t.id for t in tracks)
        if sel.kind == "folders":
            folders = sel.definition.get("folders", [])
            return sorted(t.id for t in tracks if any(_under(t.path, f) for f in folders))
        return sorted(t.id for t in tracks if rules_match(t, sel.definition))

    def errors(self, config_key: str) -> list[tuple[str, str]]:
        rows = self.db.execute(
            "SELECT t.path, f.error FROM features f JOIN tracks t ON t.id = f.track_id "
            "WHERE f.config_key = ? AND f.status = 'error'", (config_key,)
        )
        return [(r[0], r[1]) for r in rows]
