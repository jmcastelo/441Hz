"""Background jobs: scanning, extraction and fitting off the GUI thread, one at a time.

A job is a function `fn(project, progress) -> result`. It runs in a worker thread with its own
`Project` (SQLite connections are per thread), reports through `progress(stage, done, total)`,
and is cancelled cooperatively: after `cancel()`, the next progress call raises `Cancelled`.
Signals are emitted from the worker thread and delivered to the GUI thread by Qt.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..progress import Cancelled
from ..project import Project

JobFn = Callable[[Project, Callable[[str, int, int], None]], Any]


@dataclass
class Job:
    title: str
    fn: JobFn
    on_done: Callable[[Any], None] | None = None   # called in the GUI thread with the result


class JobRunner(QObject):
    started = Signal(str)                  # job title
    progress = Signal(str, int, int)       # stage, done, total (0 = unknown)
    finished = Signal(str, object)         # title, result
    failed = Signal(str, str)              # title, error message
    cancelled = Signal(str)                # title
    busyChanged = Signal(bool)

    _done = Signal(object, object)         # internal: (job, result) -> on_done in GUI thread
    _ended = Signal()                      # internal: worker finished -> start next job in GUI thread

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.data_dir, self.cfg = project.data_dir, project.cfg
        self._queue: deque[Job] = deque()
        self._current: Job | None = None
        self._cancel = threading.Event()
        self._last_emit = 0.0
        self._thread: threading.Thread | None = None
        self._done.connect(lambda job, result: job.on_done(result) if job.on_done else None)
        self._ended.connect(self._next)

    @property
    def busy(self) -> bool:
        return self._current is not None

    @property
    def title(self) -> str:
        """Of the job that runs, "" for none."""
        return self._current.title if self._current is not None else ""

    def submit(self, title: str, fn: JobFn, on_done: Callable[[Any], None] | None = None) -> None:
        self._queue.append(Job(title, fn, on_done))
        if not self.busy:
            self._next()

    def cancel(self) -> None:
        """Stop the running job and drop the queued ones."""
        self._queue.clear()
        self._cancel.set()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Cancel everything and wait for the running job to stop (at quit, before the window goes)."""
        self.cancel()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout)
        self.blockSignals(True)     # a job still running after the timeout reaches nobody

    def _next(self) -> None:
        if not self._queue:
            self._current = None
            self.busyChanged.emit(False)
            return
        was_idle = self._current is None
        self._current = self._queue.popleft()
        self._cancel.clear()
        if was_idle:
            self.busyChanged.emit(True)
        self.started.emit(self._current.title)
        self._thread = threading.Thread(target=self._run, args=(self._current,), daemon=True,
                                        name=f"job: {self._current.title}")
        self._thread.start()

    def _report(self, stage: str, done: int, total: int) -> None:
        if self._cancel.is_set():
            raise Cancelled
        now = time.monotonic()
        if now - self._last_emit >= 0.05 or (total and done >= total):  # throttle to ~20 Hz
            self._last_emit = now
            self.progress.emit(stage, done, total)

    def _run(self, job: Job) -> None:
        project = Project(self.data_dir, self.cfg)
        try:
            result = job.fn(project, self._report)
        except Cancelled:
            self.cancelled.emit(job.title)
        except Exception as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)         # (prints it, as for an error in a slot)
            self.failed.emit(job.title, f"{type(exc).__name__}: {exc}")
        else:
            self._done.emit(job, result)
            self.finished.emit(job.title, result)
        finally:
            project.close()
            self._ended.emit()
