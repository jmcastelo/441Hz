"""Asking for songs to be separated into parts (`parts`): into which, on what, how long it will take."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..old_analyses import size_text
from ..parts import engines
from ..parts.models import is_present
from ..parts.run import ROOM, Runner, share_out
from ..parts.store import BYTES_PER_SECOND, INSTRUMENTS_BYTES_PER_SECOND
from ..project import Project
from .runners import RunnerBox, last_runner, music_of, runner_key, save_speed, saved_speed, span_text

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


def cost(music: float, again: float, runner: Runner | None, songs: int, instruments: bool) -> tuple[float | None, float]:
    """How many seconds so much music takes (None: not known), and the bytes it needs. `again`: of songs that have the four parts,
    which take their room already."""
    speed = expected_speed(runner, songs, instruments) if runner is not None else None
    return (music / speed if speed else None), (music - again) * BYTES_PER_SECOND + instruments * music * INSTRUMENTS_BYTES_PER_SECOND


def instruments_possible() -> bool:
    """Not if the last songs were separated on the processor."""
    return str(QSettings().value(RUNNER_KEY) or engines.CARD) == engines.CARD


def last_choice(model_dir: Path, instruments: bool) -> Runner | None:
    """What separated the last songs; None if it has to be asked: nothing has been chosen yet, or something has to be downloaded."""
    runner = last_runner(RUNNER_KEY)
    if runner is None or (instruments and runner.kind != engines.CARD):
        return None
    return runner if all(is_present(file, model_dir) for file in engines.files(runner.kind, instruments)) else None


class PartsDialog(QDialog):
    """`track_ids`, `runner` and `instruments` say what was asked for, once accepted. Nothing is run or downloaded here."""

    def __init__(self, project: Project, songs: Sequence[int], parent=None, new: bool | None = None):
        """`songs`: those asked for, whether some of them have been separated or not. `new`: they have just come in, and this says
        whether their instruments are wanted."""
        super().__init__(parent)
        self.setWindowTitle("Separate into parts" if new is None else "Separate the new songs into parts")
        self.project = project
        self.runner: Runner | None = None
        self.track_ids: list[int] = []
        self.instruments = False
        self._all = len(songs)
        self._separated = project.parts.ids()
        self._todos = [project.to_separate(songs, instruments) for instruments in (False, True)]           # what is left to do

        intro = QLabel("Every song is separated into drums, bass, voice and the rest by a small trained network, and the "
                       "four are stored beside the analysis. Your music files are not touched. It runs in the "
                       "background; if you cancel it, it goes on from there next time.")
        intro.setWordWrap(True)
        self.songs = QLabel()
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

        self._wanted = QSettings().value(INSTRUMENTS_KEY, False, bool) if new is None else new      # also while there is no card to do it
        self.what.activated.connect(self._what_chosen)
        self.runs_on.changed.connect(self._runner_changed)
        self.runs_on.look()

    def _music(self, track_ids: Sequence[int]) -> float:
        return music_of(self.project.tracks(), track_ids)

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
        self._update()

    def _update(self, *_) -> None:
        instruments = self._with_instruments
        todo = self._todos[instruments]
        self.songs.setText(f"{len(todo):,} of {self._all:,} to separate")
        runner = self.runs_on.runner
        music = self._music(todo)
        again = [t for t in todo if t in self._separated]       # they have the four parts, which take their room already
        seconds, size = cost(music, self._music(again), runner, len(todo), instruments)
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
                text += (f": about {span_text(seconds)}." if seconds is not None else ". How long it takes on this card is not known "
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
        self.track_ids = self._todos[self.instruments]
        self.runner = self.runs_on.runner
        QSettings().setValue(INSTRUMENTS_KEY, self._wanted)
        self.runs_on.remember()
        self.accept()
