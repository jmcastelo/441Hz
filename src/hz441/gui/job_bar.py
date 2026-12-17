"""Status-bar widget showing the running job: stage, progress, ETA and a Cancel button, gathered on the
left (after the library summary, or after a status message while one shows)."""

from __future__ import annotations

import time

from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

from .jobs import JobRunner


def _fmt_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s left"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m} min {s:02d} s left"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min left"


class JobBar(QWidget):
    def __init__(self, runner: JobRunner, parent=None):
        super().__init__(parent)
        self.runner = runner
        self.stage = QLabel()
        self.bar = QProgressBar()
        self.bar.setFixedWidth(220)
        self.bar.setTextVisible(True)
        self.eta = QLabel()
        self.eta.setStyleSheet("color: gray;")
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._on_cancel)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addSpacing(0)                # room for a status message (`make_room`)
        self._room = layout.itemAt(0)
        for w in (self.stage, self.bar, self.eta, self.cancel):
            layout.addWidget(w)
        layout.addStretch(1)                # the widgets together on the left, not spread along the bar
        self.setVisible(False)

        self._stage_name = ""
        self._stage_start = 0.0
        runner.busyChanged.connect(self._on_busy)
        runner.progress.connect(self._on_progress)
        runner.started.connect(lambda title: self.stage.setText(title + "…"))

    def make_room(self, message: str) -> None:
        """Start after a status message while one shows. Added with a stretch to the status bar, this
        bar takes all of it but the normal widgets, which the message hides; it would cover the message."""
        width = self.fontMetrics().horizontalAdvance(message) + 24 if message else 0
        self._room.changeSize(width, 0)
        self.layout().invalidate()

    def _on_busy(self, busy: bool) -> None:
        self.setVisible(busy)
        self.cancel.setEnabled(True)
        if busy:
            self.bar.setRange(0, 0)
            self.eta.clear()

    def _on_cancel(self) -> None:
        self.cancel.setEnabled(False)
        self.stage.setText("Cancelling…")
        self.runner.cancel()

    def _on_progress(self, stage: str, done: int, total: int) -> None:
        if stage != self._stage_name:
            self._stage_name, self._stage_start = stage, time.monotonic()
        self.stage.setText(stage)
        if total <= 0:
            self.bar.setRange(0, 0)  # busy indicator
            self.eta.clear()
            return
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.setFormat(f"{done:,} / {total:,}")
        elapsed = time.monotonic() - self._stage_start
        if done > 0 and elapsed > 2:
            self.eta.setText(_fmt_eta(elapsed / done * (total - done)))
        else:
            self.eta.clear()
