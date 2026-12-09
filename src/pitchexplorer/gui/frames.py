"""Per-frame analyses of songs, made in the background when a panel asks and kept for a while.

Shared by the panels that look closely at a song (Timelines now, Meters later): the first one to
ask starts the analysis (about a second), all of them get `ready(track_id)`.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..features.frames import FrameFeatures, analyse_file

KEEP = 6   # songs kept in memory (a 4-minute song takes about 10 MB)


class FrameCache(QObject):
    ready = Signal(int)          # track id whose analysis is now available
    failed = Signal(int, str)    # track id, error message

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self._done: OrderedDict[int, FrameFeatures] = OrderedDict()
        self._pending: set[int] = set()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frames")
        self._closed = False

    def get(self, track_id: int, beat_seconds: float = 0.5) -> FrameFeatures | None:
        """The analysis if ready; otherwise None, and it is started (`ready` follows)."""
        with self._lock:
            if track_id in self._done:
                self._done.move_to_end(track_id)
                return self._done[track_id]
            if track_id in self._pending or self._closed:
                return None
            self._pending.add(track_id)
        track = self.project.tracks().get(track_id)
        if track is None:
            self._pending.discard(track_id)
            return None
        self._pool.submit(self._work, track_id, track.path, self.project.cfg, beat_seconds)
        return None

    def pending(self, track_id: int) -> bool:
        return track_id in self._pending

    def _work(self, track_id: int, path: str, cfg, beat_seconds: float) -> None:
        try:
            ff = analyse_file(path, cfg, float(np.clip(beat_seconds, 0.2, 2.0)))
        except Exception as exc:  # noqa: BLE001 - reported to the panels
            with self._lock:
                self._pending.discard(track_id)
            if not self._closed:
                self.failed.emit(track_id, f"{type(exc).__name__}: {exc}")
            return
        with self._lock:
            self._pending.discard(track_id)
            self._done[track_id] = ff
            while len(self._done) > KEEP:
                self._done.popitem(last=False)
        if not self._closed:
            self.ready.emit(track_id)

    def shutdown(self) -> None:
        """At quit: no more signals, wait briefly for running analyses."""
        self._closed = True
        self.blockSignals(True)
        self._pool.shutdown(wait=True, cancel_futures=True)
