"""Asking for songs to be separated into parts (`parts`): which songs, on what, how long it will take."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..old_analyses import size_text
from ..parts import engines
from ..parts.models import is_present
from ..parts.run import ROOM, Runner, share_out
from ..parts.store import BYTES_PER_SECOND
from ..project import Project
from .runners import UNKNOWN_LENGTH, RunnerBox, runner_key, save_speed, saved_speed, span_text

RUNNER_KEY = "parts/runner"         # the engine used last
SPEED_KEY = "parts/speed"           # how many times faster than the music, by engine, as last measured
SPEED_PER_THREAD = 0.9              # on the processor, until measured
MISSING = ("Nothing on this computer can run it yet. For the processor, install ONNX Runtime in the Python that runs 441Hz:\n"
           f"{sys.executable} -m pip install onnxruntime\nFor a graphics card, install PyTorch (pytorch.org), there or in "
           "another Python.")


def expected_speed(runner: Runner, songs: int) -> float | None:
    """Seconds of music separated in a second: as measured last time, or guessed for the processor; None if unknown."""
    speed = saved_speed(runner_key(SPEED_KEY, runner))
    if speed is None and runner.kind != engines.CARD:
        workers, threads = share_out(runner.kind, songs)
        return SPEED_PER_THREAD * workers * threads
    return speed


def remember_speed(runner: Runner, music: float, seconds: float) -> None:
    save_speed(runner_key(SPEED_KEY, runner), music, seconds)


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
        self.runs_on = RunnerBox("engines", RUNNER_KEY, MISSING)
        self.message = self.runs_on.message
        form = QFormLayout()
        form.addRow("Songs:", self.songs)
        form.addRow("Runs on:", self.runs_on)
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

        self.songs.setCurrentIndex(next((i for i, todo in enumerate(self._todo) if todo), 0))
        self.songs.currentIndexChanged.connect(self._update)
        self.runs_on.changed.connect(self._update)
        self.runs_on.look()

    def _music(self, track_ids: Sequence[int]) -> float:
        tracks = self.project.tracks()
        return sum((tracks[t].duration or UNKNOWN_LENGTH) for t in track_ids if t in tracks)

    def _update(self, *_) -> None:
        todo = self._todo[self.songs.currentIndex()] if self.songs.currentIndex() >= 0 else []
        runner = self.runs_on.runner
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
        self.runner = self.runs_on.runner
        self.runs_on.remember()
        self.accept()
