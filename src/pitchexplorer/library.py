"""Music catalog: which files exist, their tags, their feature-extraction status, and the
user's selections (named sets of songs that spaces are fitted on).

Stored in SQLite so it scales to large collections and can be updated incrementally:
re-scanning only touches new or modified files.

Selections: *All music* (built in, id 1), or defined by music folders, by rules on the tags
(artist contains …, year between …), or by hand (an explicit list of songs). Folder and rule
selections follow the catalog as files come and go.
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
TRACK_COLUMNS = {"genre": "TEXT", "year": "INTEGER", "tracknumber": "INTEGER", "duration": "REAL"}
ALL_MUSIC = 1          # id of the built-in selection of every song
TRACK_FIELDS = "id, path, title, artist, album, genre, year, tracknumber, duration"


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
    removed_ids: list[int] = field(default_factory=list)  # tracks dropped (their features are stale)
    changed_ids: list[int] = field(default_factory=list)  # tracks whose audio changed

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


def iter_audio_files(roots: Iterable[str | Path]) -> Iterator[Path]:
    for root in roots:
        root = Path(root).expanduser()
        if root.is_file():
            if root.suffix.lower() in AUDIO_EXTENSIONS:
                yield root.resolve()
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                    yield (Path(dirpath) / name).resolve()


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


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
    tags["year"] = _leading_int(first("date"))
    tags["tracknumber"] = _leading_int(first("tracknumber"))   # "3/12" -> 3
    return tags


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
    standard: str = "five"    # standard spaces fitted automatically: 'five' (all of them: the name is older than the sixth) or 'all'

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
        with self.db:
            for n, path in enumerate(iter_audio_files(roots), 1):
                if n % 50 == 0:
                    report(progress, "Scanning", n, 0)
                stat = path.stat()
                row = self.db.execute(
                    "SELECT id, size, mtime, duration FROM tracks WHERE path = ?", (str(path),)
                ).fetchone()
                if row and row["size"] == stat.st_size and row["mtime"] == stat.st_mtime:
                    result.unchanged += 1
                    if row["duration"] is None:   # catalogued before tags were extended: tags only
                        self._set_tags(row["id"], read_tags(path))
                    continue
                tags = read_tags(path)
                if row:
                    self.db.execute("UPDATE tracks SET size=?, mtime=? WHERE id=?",
                                    (stat.st_size, stat.st_mtime, row["id"]))
                    self._set_tags(row["id"], tags)
                    # The audio changed, so any cached features are stale.
                    self.db.execute("DELETE FROM features WHERE track_id = ?", (row["id"],))
                    result.updated += 1
                    result.changed_ids.append(row["id"])
                else:
                    cur = self.db.execute(
                        "INSERT INTO tracks (path, size, mtime, added) VALUES (?, ?, ?, ?)",
                        (str(path), stat.st_size, stat.st_mtime, now),
                    )
                    self._set_tags(cur.lastrowid, tags)
                    result.added += 1
            if prune:
                for row in self.db.execute("SELECT id, path FROM tracks").fetchall():
                    if not Path(row["path"]).exists():
                        self.db.execute("DELETE FROM tracks WHERE id = ?", (row["id"],))
                        result.removed += 1
                        result.removed_ids.append(row["id"])
        return result

    def _set_tags(self, track_id: int, tags: dict) -> None:
        self.db.execute(
            "UPDATE tracks SET title=?, artist=?, album=?, genre=?, year=?, tracknumber=?, duration=? WHERE id=?",
            (tags["title"], tags["artist"], tags["album"], tags["genre"], tags["year"], tags["tracknumber"],
             tags["duration"] if tags["duration"] is not None else -1.0, track_id))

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
                        segmentation: str | None = None, n_segments: int | None = None) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO features "
                "(track_id, config_key, status, error, duration, tempo, segmentation, n_segments, updated) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (track_id, config_key, status, error, duration, tempo, segmentation, n_segments, time.time()),
            )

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
