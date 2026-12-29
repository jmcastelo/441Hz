"""What a network runs on, chosen in a dialog: this Python or another one, a graphics card or the processor
(`parts_dialog`, `chords_dialog`, `notes_dialog`); and how fast it was the last time."""

from __future__ import annotations

import os
import queue
import sys
import threading
from collections.abc import Mapping, Sequence

from PySide6.QtCore import QSettings, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QWidget

from ..library import Track
from ..parts import engines
from ..parts.run import Runner, SeparationError, probe

PYTHON_KEY = "parts/python"         # another Python, which has PyTorch: one for every network
LACKS = {"engines": "has neither PyTorch with a card it can use nor ONNX Runtime", "chords": "does not have PyTorch",
         "notes": "does not have both PyTorch, with a card it can use, and soxr"}
UNKNOWN_LENGTH = 240.0              # seconds, for a song whose length is not known


def span_text(seconds: float) -> str:
    """"40 s", "25 min", "3 h 40 min"."""
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 90 else f"{minutes // 60} h {minutes % 60:02d} min"


def runner_key(prefix: str, runner: Runner) -> str:
    return f"{prefix}/{runner.kind}/{runner.label.replace('/', ' ')}"


def saved_speed(key: str) -> float | None:
    """Seconds of music done in a second, as measured the last time."""
    try:
        return speed if (speed := float(QSettings().value(key) or 0)) > 0 else None
    except (TypeError, ValueError):
        return None


def music_of(tracks: Mapping[int, Track], songs: Sequence[int]) -> float:
    """Seconds of music, with a guess for songs whose length is not known."""
    return sum(tracks[s].duration if (tracks[s].duration or 0) > 0 else UNKNOWN_LENGTH for s in songs if s in tracks)


def last_runner(last_key: str) -> Runner | None:
    """What a network ran on the last time (`RunnerBox.remember`), without looking whether it is still there."""
    kind, label, python = (str(QSettings().value(last_key + part) or "") for part in ("", "-label", "-python"))
    return Runner(kind, label, python) if kind and label and python else None


def save_speed(key: str, music: float, seconds: float) -> None:
    """After a run long enough to tell (starting takes some seconds)."""
    if music > 0 and seconds >= 20:
        QSettings().setValue(key, music / seconds)


def look_for_runners(python: str, what: str = "engines") -> tuple[list[Runner], str]:
    """What this Python and another one (`python`, "" for none) can run (`parts.run.probe`), the fastest first, and what is
    wrong with the other ("" if nothing). Takes a few seconds."""
    runners, wrong = [], ""
    for p in dict.fromkeys([python, sys.executable]):
        if not p:
            continue
        try:
            here = probe(p, what=what)
        except SeparationError as exc:
            here = []
            if p == python:
                wrong = str(exc)
        else:
            if p == python and not here:
                wrong = f"{p} {LACKS[what]}."
        runners += [r for r in here if r.kind not in {x.kind for x in runners}]
    return sorted(runners, key=lambda r: r.kind != engines.CARD), wrong


class RunnerBox(QWidget):
    """What was found, to choose from, and a button for another Python. `message` says what is wrong or missing; the dialog
    shows it where it likes."""

    changed = Signal()          # the choice, or what is known of it

    def __init__(self, what: str, last_key: str, missing: str, parent=None):
        """`what` to look for (`look_for_runners`); the setting that keeps the one used last; what to say if there is none."""
        super().__init__(parent)
        self._what, self._last_key, self._missing = what, last_key, missing
        self.box = QComboBox()
        self.box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.other = QPushButton("Another Python…")
        self.other.setAutoDefault(False)
        self.other.setToolTip("A graphics card is used through PyTorch, which takes several GB and depends on the card.\n"
                              "If another Python on this computer has it, choose its program here (for example\n"
                              "…/env/bin/python): 441Hz runs the network with it.")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.box, 1)
        row.addWidget(self.other)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.looking = False
        self.found: list[Runner] = []
        self._answers: queue.SimpleQueue = queue.SimpleQueue()      # from the thread that looks for engines
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._check_answer)
        self.box.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.other.clicked.connect(self._choose_python)

    @property
    def runner(self) -> Runner | None:
        i = self.box.currentIndex()
        return self.found[i] if 0 <= i < len(self.found) else None

    def look(self) -> None:
        """Start looking; `changed` follows when it is known."""
        python, answers, what = str(QSettings().value(PYTHON_KEY) or ""), self._answers, self._what
        self._python, self.found, self.looking = python, [], True
        self.box.clear()
        self.box.setEnabled(False)
        self.other.setEnabled(False)
        self.message.setText("Looking for what can run it…")
        threading.Thread(target=lambda: answers.put(look_for_runners(python, what)), daemon=True,
                         name="looking for engines").start()
        self._timer.start()
        self.changed.emit()

    def _check_answer(self) -> None:
        try:
            runners, wrong = self._answers.get_nowait()
        except queue.Empty:
            return
        self._timer.stop()
        self.found, self.looking = runners, False
        self.other.setEnabled(True)
        self.box.setEnabled(bool(runners))
        last = str(QSettings().value(self._last_key) or "")
        for r in runners:
            self.box.addItem(r.label if r.kind == engines.CARD else "The processor")
        self.box.setCurrentIndex(next((i for i, r in enumerate(runners) if r.kind == last), 0 if runners else -1))
        self.message.setText(wrong or ("" if runners else self._missing))
        self.changed.emit()

    def _choose_python(self) -> None:
        # A virtual environment's python is a link; followed, it would no longer be that environment's.
        path, _ = QFileDialog.getOpenFileName(self, "Python with PyTorch", os.path.dirname(self._python)
                                              or os.path.expanduser("~"),
                                              options=QFileDialog.Option.DontResolveSymlinks)
        if path:
            QSettings().setValue(PYTHON_KEY, path)
            QSettings().remove(self._last_key)      # the fastest found, whatever was used before
            self.look()

    def remember(self) -> None:
        """Offer this one first the next time."""
        if self.runner is not None:
            for part, value in (("", self.runner.kind), ("-label", self.runner.label), ("-python", self.runner.python)):
                QSettings().setValue(self._last_key + part, value)
