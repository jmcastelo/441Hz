"""Asking for songs to be separated into parts (`parts`): which songs, on what, how long it will take."""

from __future__ import annotations

import os
import queue
import shutil
import sys
import threading
from collections.abc import Sequence

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from ..old_analyses import size_text
from ..parts import engines
from ..parts.models import is_present
from ..parts.run import ROOM, Runner, SeparationError, probe, share_out
from ..parts.store import BYTES_PER_SECOND
from ..project import Project

PYTHON_KEY = "parts/python"         # another Python, which has PyTorch
RUNNER_KEY = "parts/runner"         # the engine used last
SPEED_KEY = "parts/speed"           # how many times faster than the music, by engine, as last measured
SPEED_PER_THREAD = 0.9              # on the processor, until measured
UNKNOWN_LENGTH = 240.0              # seconds, for a song whose length is not known


def span_text(seconds: float) -> str:
    """"40 s", "25 min", "3 h 40 min"."""
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 90 else f"{minutes // 60} h {minutes % 60:02d} min"


def _speed_key(runner: Runner) -> str:
    return f"{SPEED_KEY}/{runner.kind}/{runner.label.replace('/', ' ')}"


def expected_speed(runner: Runner, songs: int) -> float | None:
    """Seconds of music separated in a second: as measured last time, or guessed for the processor; None if unknown."""
    try:
        if (saved := float(QSettings().value(_speed_key(runner)) or 0)) > 0:
            return saved
    except (TypeError, ValueError):
        pass
    if runner.kind == engines.CARD:
        return None
    workers, threads = share_out(runner.kind, songs)
    return SPEED_PER_THREAD * workers * threads


def remember_speed(runner: Runner, music: float, seconds: float) -> None:
    """After a run long enough to tell (starting takes some seconds)."""
    if music > 0 and seconds >= 20:
        QSettings().setValue(_speed_key(runner), music / seconds)


def look_for_runners(python: str) -> tuple[list[Runner], str]:
    """What this Python and another one (`python`, "" for none) can run, the fastest first, and what is wrong with the other
    ("" if nothing). Takes a few seconds."""
    runners, wrong = [], ""
    for p in dict.fromkeys([python, sys.executable]):
        if not p:
            continue
        try:
            here = probe(p)
        except SeparationError as exc:
            here = []
            if p == python:
                wrong = str(exc)
        else:
            if p == python and not here:
                wrong = f"{p} has neither PyTorch with a card it can use nor ONNX Runtime."
        runners += [r for r in here if r.kind not in {x.kind for x in runners}]
    return sorted(runners, key=lambda r: r.kind != engines.CARD), wrong


class PartsDialog(QDialog):
    """`track_ids` and `runner` say what was asked for, once accepted. Nothing is run or downloaded here."""

    def __init__(self, project: Project, choices: Sequence[tuple[str, Sequence[int]]], parent=None):
        """`choices`: sets of songs to choose from, (name, track ids)."""
        super().__init__(parent)
        self.setWindowTitle("Separate into parts")
        self.project = project
        self.runner: Runner | None = None
        self.track_ids: list[int] = []
        separated = project.parts.ids()
        self._todo = [[int(t) for t in ids if int(t) not in separated] for _, ids in choices]

        intro = QLabel("Every song is separated into drums, bass, voice and the rest by a small trained network, and the "
                       "four are stored beside the analysis. Your music files are not touched. It runs in the "
                       "background; if you cancel it, it goes on from there next time.")
        intro.setWordWrap(True)
        self.songs = QComboBox()
        for (name, ids), todo in zip(choices, self._todo):
            left = f"{len(todo):,} of {len(ids):,} to separate" if ids else "none"
            self.songs.addItem(f"{name}: {left}")
        self.runners = QComboBox()
        self.runners.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.other = QPushButton("Another Python…")
        self.other.setAutoDefault(False)
        self.other.setToolTip("A graphics card is used through PyTorch, which takes several GB and depends on the card.\n"
                              "If another Python on this computer has it, choose its program here (for example\n"
                              "…/env/bin/python): 441Hz runs the separation with it.")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.runners, 1)
        row.addWidget(self.other)
        runs_on = QWidget()
        runs_on.setLayout(row)
        form = QFormLayout()
        form.addRow("Songs:", self.songs)
        form.addRow("Runs on:", runs_on)
        self.message = QLabel()             # what is wrong or missing
        self.message.setWordWrap(True)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.about = QLabel()
        self.about.setWordWrap(True)
        self.about.setStyleSheet("color: gray;")
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.start = box.button(QDialogButtonBox.StandardButton.Ok)
        self.start.setText("Separate")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        for w in (self.message, self.estimate, self.about):
            layout.addWidget(w)
        layout.addStretch(1)
        layout.addWidget(box)
        self.resize(620, 330)

        self._found: list[Runner] = []
        self._answers: queue.SimpleQueue = queue.SimpleQueue()      # from the thread that looks for engines
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._check_answer)
        self.songs.setCurrentIndex(next((i for i, todo in enumerate(self._todo) if todo), 0))
        self.songs.currentIndexChanged.connect(self._update)
        self.runners.currentIndexChanged.connect(self._update)
        self.other.clicked.connect(self._choose_python)
        self._look(str(QSettings().value(PYTHON_KEY) or ""))

    # --- what can run it --------------------------------------------------------------

    def _look(self, python: str) -> None:
        self._python, self._found = python, []
        self.runners.clear()
        self.runners.setEnabled(False)
        self.other.setEnabled(False)
        self.message.setText("Looking for what can run it…")
        answers = self._answers
        threading.Thread(target=lambda: answers.put(look_for_runners(python)), daemon=True,
                         name="looking for engines").start()
        self._timer.start()
        self._update()

    def _check_answer(self) -> None:
        try:
            answer = self._answers.get_nowait()
        except queue.Empty:
            return
        self._timer.stop()
        self._on_found(*answer)

    def _on_found(self, runners: list[Runner], wrong: str) -> None:
        self._found = runners
        self.other.setEnabled(True)
        self.runners.setEnabled(bool(runners))
        last = str(QSettings().value(RUNNER_KEY) or "")
        for r in runners:
            self.runners.addItem(r.label if r.kind == engines.CARD else "The processor")
        self.runners.setCurrentIndex(next((i for i, r in enumerate(runners) if r.kind == last), 0 if runners else -1))
        if wrong:
            self.message.setText(wrong)
        elif not runners:
            self.message.setText("Nothing on this computer can run it yet. For the processor, install ONNX Runtime in the "
                                 f"Python that runs 441Hz:\n{sys.executable} -m pip install onnxruntime\nFor a graphics "
                                 "card, install PyTorch (pytorch.org), there or in another Python.")
        else:
            self.message.setText("")
        self._update()

    def _choose_python(self) -> None:
        # A virtual environment's python is a link; followed, it would no longer be that environment's.
        path, _ = QFileDialog.getOpenFileName(self, "Python with PyTorch", os.path.dirname(self._python)
                                              or os.path.expanduser("~"),
                                              options=QFileDialog.Option.DontResolveSymlinks)
        if path:
            QSettings().setValue(PYTHON_KEY, path)
            QSettings().remove(RUNNER_KEY)      # the fastest found, whatever was used before
            self._look(path)

    # --- what it will take --------------------------------------------------------------

    def _music(self, track_ids: Sequence[int]) -> float:
        tracks = self.project.tracks()
        return sum((tracks[t].duration or UNKNOWN_LENGTH) for t in track_ids if t in tracks)

    def _update(self, *_) -> None:
        todo = self._todo[self.songs.currentIndex()] if self.songs.currentIndex() >= 0 else []
        i = self.runners.currentIndex()
        runner = self._found[i] if 0 <= i < len(self._found) else None
        music = self._music(todo)
        size, free = music * BYTES_PER_SECOND, shutil.disk_usage(self.project.data_dir).free
        fits = size + ROOM < free
        if not todo:
            self.estimate.setText("These songs are separated already.")
        else:
            text = f"{span_text(music)} of music"
            if runner is not None:
                speed = expected_speed(runner, len(todo))
                text += (f": about {span_text(music / speed)}." if speed else ". How long it takes on this card is not known "
                         "yet: the status bar will tell after the first songs.")
            else:
                text += "."
            text += f" About {size_text(size)} on the disk, which has {size_text(free)} free."
            self.estimate.setText(text if fits else f"<b>Not enough room.</b> {text}")
        if runner is not None:
            there = is_present(runner.model, self.project.model_dir)
            self.about.setText(runner.model.about + ("" if there else f" It is downloaded once ({size_text(runner.model.size)} "
                                                     f"from {runner.model.url.split('/')[2]})."))
        else:
            self.about.setText("")
        self.start.setEnabled(bool(todo) and runner is not None and fits)

    def _accept(self) -> None:
        self.track_ids = self._todo[self.songs.currentIndex()]
        self.runner = self._found[self.runners.currentIndex()]
        QSettings().setValue(RUNNER_KEY, self.runner.kind)
        self.accept()
