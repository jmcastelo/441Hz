"""Music library catalog: which files exist, their tags, and their feature-extraction status.

Stored in SQLite so it scales to large libraries and can be updated incrementally:
re-scanning only touches new or modified files.
"""

from __future__ import annotations

import os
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
"""


@dataclass
class Track:
    id: int
    path: str
    title: str | None
    artist: str | None
    album: str | None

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


def read_tags(path: Path) -> tuple[str | None, str | None, str | None]:
    try:
        import mutagen

        meta = mutagen.File(str(path), easy=True)
    except Exception:
        return None, None, None
    if meta is None or meta.tags is None:
        return None, None, None

    def first(key: str) -> str | None:
        values = meta.tags.get(key)
        return str(values[0]).strip() or None if values else None

    return first("title"), first("artist"), first("album")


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
                    "SELECT id, size, mtime FROM tracks WHERE path = ?", (str(path),)
                ).fetchone()
                if row and row["size"] == stat.st_size and row["mtime"] == stat.st_mtime:
                    result.unchanged += 1
                    continue
                title, artist, album = read_tags(path)
                if row:
                    self.db.execute(
                        "UPDATE tracks SET size=?, mtime=?, title=?, artist=?, album=? WHERE id=?",
                        (stat.st_size, stat.st_mtime, title, artist, album, row["id"]),
                    )
                    # The audio changed, so any cached features are stale.
                    self.db.execute("DELETE FROM features WHERE track_id = ?", (row["id"],))
                    result.updated += 1
                    result.changed_ids.append(row["id"])
                else:
                    self.db.execute(
                        "INSERT INTO tracks (path, size, mtime, title, artist, album, added) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (str(path), stat.st_size, stat.st_mtime, title, artist, album, now),
                    )
                    result.added += 1
            if prune:
                for row in self.db.execute("SELECT id, path FROM tracks").fetchall():
                    if not Path(row["path"]).exists():
                        self.db.execute("DELETE FROM tracks WHERE id = ?", (row["id"],))
                        result.removed += 1
                        result.removed_ids.append(row["id"])
        return result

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
        cols = "id, path, title, artist, album"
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
            "SELECT id, path, title, artist, album FROM tracks "
            "WHERE title LIKE ? OR artist LIKE ? OR album LIKE ? OR path LIKE ? "
            "ORDER BY artist, album, title, path",
            (like, like, like, like),
        )
        return [Track(**dict(r)) for r in rows]

    def pending(self, config_key: str, retry_errors: bool = False) -> list[Track]:
        """Tracks without features for this configuration."""
        cond = "f.track_id IS NULL" + ("" if not retry_errors else " OR f.status = 'error'")
        rows = self.db.execute(
            "SELECT t.id, t.path, t.title, t.artist, t.album FROM tracks t "
            "LEFT JOIN features f ON f.track_id = t.id AND f.config_key = ? "
            f"WHERE {cond} ORDER BY t.id",
            (config_key,),
        )
        return [Track(**dict(r)) for r in rows]

    def analysed(self, config_key: str) -> list[Track]:
        rows = self.db.execute(
            "SELECT t.id, t.path, t.title, t.artist, t.album FROM tracks t "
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

    def errors(self, config_key: str) -> list[tuple[str, str]]:
        rows = self.db.execute(
            "SELECT t.path, f.error FROM features f JOIN tracks t ON t.id = f.track_id "
            "WHERE f.config_key = ? AND f.status = 'error'", (config_key,)
        )
        return [(r[0], r[1]) for r in rows]
