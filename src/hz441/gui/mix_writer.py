"""Writes a song as mixed to a WAV file, in the background and beside whatever else is running (*Save WAV…*)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..mix import SongMix, write_mix


class MixWriter(QObject):
    done = Signal(str, str)     # the file, and what went wrong: nothing, if it is there

    def __init__(self, parent=None):
        super().__init__(parent)
        self.busy = False
        self._stop = threading.Event()
        self._thread = ThreadPoolExecutor(1, "mix-writer")
        self.done.connect(self._on_done)

    def write(self, path: str | Path, mix: SongMix) -> None:
        """As the sliders are now. One at a time."""
        if self.busy or self._stop.is_set():
            return
        self.busy = True
        self._thread.submit(self._write, str(path), mix.as_it_is())

    def _write(self, path: str, mix: SongMix) -> None:
        try:
            if write_mix(path, mix, lambda _share: not self._stop.is_set()):
                self.done.emit(path, "")
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self.done.emit(path, f"{type(exc).__name__}: {exc}")

    def _on_done(self, _path: str, _error: str) -> None:
        self.busy = False

    def shutdown(self) -> None:
        """What is not whole yet is left out."""
        self._stop.set()
        self._thread.shutdown(wait=True)
