"""Asking for songs to be separated into parts (`parts`): which songs, on what, how long it will take."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..old_analyses import size_text
from ..parts import engines
from ..parts.models import is_present
from ..parts.run import ROOM, Runner, share_out
from ..parts.store import BYTES_PER_SECOND, INSTRUMENTS_BYTES_PER_SECOND
from ..project import Project
from .runners import UNKNOWN_LENGTH, RunnerBox, runner_key, save_speed, saved_speed, span_text

RUNNER_KEY = "parts/runner"         # the engine used last
SPEED_KEY = "parts/speed"           # how many times faster than the music, by engine, as last measured
INSTRUMENTS_KEY = "parts/instruments"               # whether they were asked for the last time
INSTRUMENTS_SPEED_KEY = "parts/speed-instruments"   # as `SPEED_KEY`, with them
SPEED_PER_THREAD = 0.9              # on the processor, until measured
MISSING = ("Nothing on this computer can run it yet. For the processor, install ONNX Runtime in the Python that runs 441Hz:\n"
           f"{sys.executable} -m pip install onnxruntime\nFor a graphics card, install PyTorch (pytorch.org), there or in "
           "another Python.")


def _speed_key(runner: Runner, instruments: bool) -> str:
    return runner_key(INSTRUMENTS_SPEED_KEY if instruments else SPEED_KEY, runner)


def expected_speed(runner: Runner, songs: int, instruments: bool = False) -> float | None:
    """Seconds of music separated in a second: as measured last time, or guessed for the processor; None if unknown."""
    speed = saved_speed(_speed_key(runner, instruments))
    if speed is None and runner.kind != engines.CARD:
        workers, threads = share_out(runner.kind, songs)
        return SPEED_PER_THREAD * workers * threads
    return speed


def remember_speed(runner: Runner, music: float, seconds: float, instruments: bool = False) -> None:
    save_speed(_speed_key(runner, instruments), music, seconds)


class PartsDialog(QDialog):
    """`track_ids`, `runner` and `instruments` say what was asked for, once accepted. Nothing is run or downloaded here."""

    def __init__(self, project: Project, choices: Sequence[tuple[str, Sequence[int]]], parent=None):
        """`choices`: sets of songs to choose from, (name, track ids)."""
        super().__init__(parent)
        self.setWindowTitle("Separate into parts")
        self.project = project
        self.runner: Runner | None = None
        self.track_ids: list[int] = []
        self.instruments = False
        self._choices = choices
        self._separated = project.parts.ids()
        # What is left to do of each set of songs: for the four parts, and for the instruments too.
        self._todos = [[project.to_separate(ids, instruments) for _, ids in choices] for instruments in (False, True)]

        intro = QLabel("Every song is separated into drums, bass, voice and the rest by a small trained network, and the "
                       "four are stored beside the analysis. Your music files are not touched. It runs in the "
                       "background; if you cancel it, it goes on from there next time.")
        intro.setWordWrap(True)
        self.songs = QComboBox()
        self.songs.addItems([name for name, _ in choices])
        self.what = QComboBox()
        self.what.addItems(["Four parts", "Four parts and the instruments"])
        self.what.setToolTip("With a graphics card, a second, larger network separates the four parts better, and the rest\n"
                             "into the instruments each song has: saxophone, piano, electric guitar…")
        self.runs_on = RunnerBox("engines", RUNNER_KEY, MISSING)
        self.message = self.runs_on.message
        form = QFormLayout()
        form.addRow("Songs:", self.songs)
        form.addRow("Into:", self.what)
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
        self.resize(620, 400)

        self._wanted = QSettings().value(INSTRUMENTS_KEY, False, bool)      # also while there is no card to do it
        self._first = True          # the set of songs to begin with is still to be found
        self.songs.currentIndexChanged.connect(self._update)
        self.what.activated.connect(self._what_chosen)
        self.runs_on.changed.connect(self._runner_changed)
        self.runs_on.look()

    def _music(self, track_ids: Sequence[int]) -> float:
        tracks = self.project.tracks()
        return sum((tracks[t].duration or UNKNOWN_LENGTH) for t in track_ids if t in tracks)

    @property
    def _with_instruments(self) -> bool:
        return self.what.currentIndex() == 1

    def _what_chosen(self, index: int) -> None:
        self._wanted = index == 1
        self._update()

    def _runner_changed(self) -> None:
        """The instruments are for a graphics card."""
        card = self.runs_on.runner is not None and self.runs_on.runner.kind == engines.CARD
        self.what.setEnabled(card)
        self.what.setCurrentIndex(int(card and self._wanted))
        if self._first and not self.runs_on.looking:
            self._first = False
            todo = self._todos[self._with_instruments]
            self.songs.setCurrentIndex(next((i for i, t in enumerate(todo) if t), 0))
        self._update()

    def _update(self, *_) -> None:
        instruments = self._with_instruments
        for i, ((name, ids), some) in enumerate(zip(self._choices, self._todos[instruments])):
            left = f"{len(some):,} of {len(ids):,} to separate" if ids else "none"
            self.songs.setItemText(i, f"{name}: {left}")
        todo = self._todos[instruments][self.songs.currentIndex()] if self.songs.currentIndex() >= 0 else []
        runner = self.runs_on.runner
        music = self._music(todo)
        again = [t for t in todo if t in self._separated]       # they have the four parts, which take their room already
        size = (music - self._music(again)) * BYTES_PER_SECOND + instruments * music * INSTRUMENTS_BYTES_PER_SECOND
        free = shutil.disk_usage(self.project.data_dir).free
        fits = size + ROOM < free
        if not todo:
            self.estimate.setText("These songs are separated already.")
        else:
            text = f"{span_text(music)} of music"
            if again:
                every = "all" if len(again) == len(todo) else f"{len(again):,} of the {len(todo):,} songs"
                text += f" ({every} separated again: they have only the four parts)"
            if runner is not None:
                speed = expected_speed(runner, len(todo), instruments)
                text += (f": about {span_text(music / speed)}." if speed else ". How long it takes on this card is not known "
                         "yet: the status bar will tell after the first songs.")
            else:
                text += "."
            text += f" About {size_text(size)} on the disk, which has {size_text(free)} free."
            self.estimate.setText(text if fits else f"<b>Not enough room.</b> {text}")
        if runner is not None:
            about = []
            for file in engines.files(runner.kind, instruments):
                there = is_present(file, self.project.model_dir)
                about.append(file.about + ("" if there else f" It is downloaded once ({size_text(file.size)} from "
                                                            f"{file.url.split('/')[2]})."))
            if instruments:
                about.append("The two together take about 6 GB of the card's memory. The names of the instruments are the "
                             "network's guess: now and then one is wrong.")
            self.about.setText("\n\n".join(about))
        else:
            self.about.setText("")
        self.start.setEnabled(bool(todo) and runner is not None and fits)
        # The texts are longer or shorter with what was chosen: the window grows with them.
        self.resize(self.width(), max(self.height(), self.layout().totalHeightForWidth(self.width())))

    def _accept(self) -> None:
        self.instruments = self._with_instruments
        self.track_ids = self._todos[self.instruments][self.songs.currentIndex()]
        self.runner = self.runs_on.runner
        QSettings().setValue(INSTRUMENTS_KEY, self._wanted)
        self.runs_on.remember()
        self.accept()
