"""The sound of a walk that mixes parts, analysed in the background for Timelines (`analysis.mixed_walk`).

No song holds that sound, so the walk is rendered and analysed itself, a stretch at a time, the ones nearest the playhead
first; `ready` follows each. A stretch is analysed again only when a piece in it changes.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Signal

from ..analysis.mixed_walk import Heard, hear, stretches
from ..parts_walk import copied

KEEP = 120              # stretches kept (each about 16 s of music and 1 MB)


class HeardWalk(QObject):
    ready = Signal()
    failed = Signal(str)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self._done: dict[tuple, Heard] = {}         # (stretch, what it is made of) -> its analysis
        self._failed: set[tuple] = set()
        self._wanted: list[tuple] = []              # still to analyse, the next one first
        self._plan = None
        self._busy = False
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="heard-walk")
        self._closed = False

    def get(self, plan, near: float = 0.0) -> tuple[dict[int, Heard], int]:
        """The stretches of the walk that are ready, by number, and how many there will be; the others are started, from the
        one at `near` (s) on. No plan: none are wanted any more."""
        made = stretches(plan) if plan is not None else {}
        now = next((k for k, what in made.items() if near < what[0]), 0)
        keys = [(k, what) for k, what in sorted(made.items(), key=lambda i: (i[0] < now, i[0]))][:KEEP]
        with self._lock:
            got = {k: self._done[k, what] for k, what in keys if (k, what) in self._done}
            shown = set(keys)
            for key in [key for key in self._done if key not in shown][:max(0, len(self._done) - KEEP)]:
                del self._done[key]
            self._plan = copied(plan) if plan is not None else None
            self._wanted = [key for key in keys if key not in self._done and key not in self._failed]
            start = bool(self._wanted) and not self._busy and not self._closed
            self._busy = self._busy or start
            expected = sum(key not in self._failed for key in keys)
        if start:
            self._pool.submit(self._work)
        return got, expected

    def _work(self) -> None:
        song: dict[int, dict] = {}
        while True:
            with self._lock:
                key = next((k for k in self._wanted if k not in self._done and k not in self._failed), None)
                if key is None or self._closed:
                    self._busy = False
                    return
                plan = self._plan
            tid = plan.track_id
            try:
                if tid not in song:
                    song[tid] = self.project.store.frame_song(tid)
                found = hear(plan, self.project.parts.sound, key[0], self.project.cfg, song[tid])
            except Exception as exc:  # noqa: BLE001 - shown in the panel; that stretch stays blank
                with self._lock:
                    self._failed.add(key)
                if not self._closed:
                    self.failed.emit(f"{type(exc).__name__}: {exc}")
                continue
            with self._lock:
                self._done[key] = found
            if not self._closed:
                self.ready.emit()

    def shutdown(self) -> None:
        self._closed = True
        self.blockSignals(True)
        self._pool.shutdown(wait=True, cancel_futures=True)
