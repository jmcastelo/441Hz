"""Per-frame analyses of songs, made in the background when a panel asks and kept for a while.

Shared by the panels that look closely at a song (Timelines now, Meters later): the first one to
ask starts the analysis (about a second), all of them get `ready(track_id)`. Panels declare the
songs they show (`want`); those are never dropped, so a panel showing more songs than KEEP does
not evict its own analyses and ask for them again forever.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..features.frames import FrameFeatures, analyse_file

KEEP = 6   # songs kept in memory besides those shown (a 4-minute song takes about 10 MB)


def beat_seconds(emb, track_id: int) -> float:
    """A song's typical beat length in a space (the per-frame variations use it), 0.5 s if unknown."""
    if emb is None or track_id not in emb:
        return 0.5
    return float(np.median(emb.durations[emb.rows(track_id)]))


class FrameCache(QObject):
    ready = Signal(int)          # track id whose analysis is now available
    failed = Signal(int, str)    # track id, error message

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self._done: OrderedDict[int, FrameFeatures] = OrderedDict()
        self._pending: set[int] = set()
        self._wanted: dict[str, set[int]] = {}   # panel -> songs it shows (never dropped)
        self._failed: dict[int, str] = {}          # track id -> error (not retried this session)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frames")
        self._closed = False

    def get(self, track_id: int, beat_seconds: float = 0.5) -> FrameFeatures | None:
        """The analysis if ready; otherwise None, and it is started (`ready` follows)."""
        with self._lock:
            if track_id in self._done:
                self._done.move_to_end(track_id)
                return self._done[track_id]
            if track_id in self._pending or track_id in self._failed or self._closed:
                return None
            self._pending.add(track_id)
        track = self.project.tracks().get(track_id)
        if track is None:
            self._pending.discard(track_id)
            return None
        self._pool.submit(self._work, track_id, track.path, self.project.cfg, beat_seconds)
        return None

    def want(self, owner: str, track_ids) -> None:
        """The songs a panel shows now (replaces what it declared before)."""
        with self._lock:
            self._wanted[owner] = {int(t) for t in track_ids}
            self._trim()

    def _trim(self) -> None:
        wanted = set().union(*self._wanted.values()) if self._wanted else set()
        spare = [t for t in self._done if t not in wanted]      # oldest first
        for t in spare[:max(0, len(spare) - KEEP)]:
            del self._done[t]

    def prefetch(self, owner: str, track_ids, emb=None) -> None:
        """Songs about to be shown (the next pieces of a walk): analysed now, so the panels showing
        per-frame analyses have them when the song comes in. Only while such a panel shows a song."""
        with self._lock:
            used = any(ids for who, ids in self._wanted.items() if who != owner)
        ids = [int(t) for t in track_ids] if used else []
        self.want(owner, ids)
        for t in ids:
            self.get(t, beat_seconds(emb, t))

    def pending(self, track_id: int) -> bool:
        return track_id in self._pending

    def error(self, track_id: int) -> str | None:
        """Why the analysis of a song failed, if it did."""
        return self._failed.get(track_id)

    def _work(self, track_id: int, path: str, cfg, beat_seconds: float) -> None:
        try:
            ff = analyse_file(path, cfg, float(np.clip(beat_seconds, 0.2, 2.0)))
        except Exception as exc:  # noqa: BLE001 - reported to the panels
            with self._lock:
                self._pending.discard(track_id)
                self._failed[track_id] = f"{type(exc).__name__}: {exc}"
            if not self._closed:
                self.failed.emit(track_id, f"{type(exc).__name__}: {exc}")
            return
        with self._lock:
            self._pending.discard(track_id)
            self._done[track_id] = ff
            self._trim()
        if not self._closed:
            self.ready.emit(track_id)

    def shutdown(self) -> None:
        """At quit: no more signals, wait briefly for running analyses."""
        self._closed = True
        self.blockSignals(True)
        self._pool.shutdown(wait=True, cancel_futures=True)
