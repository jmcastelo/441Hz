"""Asking for the chords of songs to be heard (`chords`): how well, on what, how long it will take."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..chords.models import BTC, TSUMUGI
from ..chords.run import share_out
from ..chords.store import BYTES_PER_SECOND, NETWORKS
from ..old_analyses import size_text
from ..parts import engines
from ..parts.models import is_present
from ..parts.run import ROOM, Runner
from ..project import Project
from .runners import RunnerBox, last_runner, music_of, runner_key, save_speed, saved_speed, span_text

LEVEL_KEY = "chords/level"          # "better" or "quick", as chosen last
RUNNER_KEY = "chords/runner"        # what Tsumugi ran on
SPEED_KEY = "chords/speed"
BTC_PER_CORE = 50.0                 # times faster than the music, until measured
TSUMUGI_PER_THREAD = 0.9            # the same, on the processor
FILES = {"btc": BTC, "tsumugi": TSUMUGI}
MISSING = ("Tsumugi needs PyTorch (pytorch.org), in the Python that runs 441Hz or in another one. The quick way, with BTC "
           "alone, needs nothing.")


def expected_speed(network: str, runner: Runner | None, songs: int) -> float | None:
    """Seconds of music that a network hears in a second: as measured last time, or guessed; None for an unknown card."""
    if network == "btc":
        return saved_speed(f"{SPEED_KEY}/btc") or BTC_PER_CORE * max(1, min(songs, (os.cpu_count() or 2) - 1))
    speed = saved_speed(runner_key(SPEED_KEY, runner))
    if speed is None and runner.kind != engines.CARD:
        workers, threads = share_out(runner.kind, songs)
        return TSUMUGI_PER_THREAD * workers * threads
    return speed


def remember_speed(network: str, runner: Runner | None, music: float, seconds: float) -> None:
    save_speed(f"{SPEED_KEY}/btc" if network == "btc" else runner_key(SPEED_KEY, runner), music, seconds)


def cost(music: Mapping[str, float], runner: Runner | None, songs: int) -> tuple[float | None, float]:
    """How many seconds the networks take, each for so much music (None: not known), and the bytes that needs."""
    size = sum(BYTES_PER_SECOND[n] * m for n, m in music.items())
    if "tsumugi" in music and runner is None:
        return None, size
    speeds = {n: expected_speed(n, runner, songs) for n in music}
    return (sum(m / speeds[n] for n, m in music.items()) if all(speeds.values()) else None), size


def last_choice(model_dir: Path) -> tuple[tuple[str, ...], Runner | None] | None:
    """Which networks were chosen the last time, and what Tsumugi ran on; None if it has to be asked: nothing has been chosen yet, or
    something has to be downloaded."""
    level, runner = QSettings().value(LEVEL_KEY), last_runner(RUNNER_KEY)
    if level is None or (level == "better" and runner is None):
        return None
    networks = NETWORKS if level == "better" else ("btc",)
    return (networks, runner if level == "better" else None) if all(is_present(FILES[n], model_dir) for n in networks) else None


class ChordsDialog(QDialog):
    """`track_ids` and `runner` (None: BTC alone) say what was asked for, once accepted. Nothing is run or downloaded here."""

    def __init__(self, project: Project, songs: Sequence[int], parent=None, new: bool = False):
        """`songs`: those asked for, all analysed, whether some of them have been heard or not. `new`: they have just come in."""
        super().__init__(parent)
        self.setWindowTitle("Hear the chords of the new songs" if new else "Hear the chords")
        self.project = project
        self.runner: Runner | None = None
        self.track_ids: list[int] = []
        self._all = [int(t) for t in songs]
        self._unheard = {n: set(self._all) - project.heard.complete(n) for n in NETWORKS}
        self._again = self._unheard["tsumugi"] & project.heard.ids("tsumugi") - self._unheard["btc"]    # they lack the lowest notes only

        intro = QLabel("Small trained networks listen to every song and say, moment by moment, which chord sounds: major, "
                       "minor, sevenths, diminished. The songs need not be separated into parts. What they hear is stored "
                       "beside the analysis, and your music files are not touched. It runs in the background; if you cancel "
                       "it, it goes on from there next time.")
        intro.setWordWrap(True)
        self.level = QComboBox()
        self.level.addItem("Better: Tsumugi and BTC", "better")
        self.level.addItem("Quick: BTC", "quick")
        self.level.setToolTip("How often the plain chord is right, on 93 songs with published chords:\n"
                              "with both, 86 % in pop and 66 % in jazz; with BTC, 84 % and 58 %.\n"
                              "Songs heard the quick way can be heard better later.")
        self.level.setCurrentIndex(max(self.level.findData(QSettings().value(LEVEL_KEY)), 0))
        self.songs = QLabel()
        self.runs_on = RunnerBox("chords", RUNNER_KEY, MISSING)
        self.message = self.runs_on.message
        self.form = QFormLayout()
        self.form.addRow("How well:", self.level)
        self.form.addRow("Songs:", self.songs)
        self.form.addRow("Tsumugi runs on:", self.runs_on)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.about = QLabel()
        self.about.setWordWrap(True)
        self.about.setStyleSheet("color: gray;")
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.start = box.button(QDialogButtonBox.StandardButton.Ok)
        self.start.setText("Hear them")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(self.form)
        for w in (self.message, self.estimate, self.about):
            layout.addWidget(w)
        layout.addStretch(1)
        layout.addWidget(box)
        self.resize(640, 400)

        self.level.currentIndexChanged.connect(self._update)
        self.runs_on.changed.connect(self._update)
        self.runs_on.look()

    @property
    def networks(self) -> tuple[str, ...]:
        return NETWORKS if self.level.currentData() == "better" else ("btc",)

    def _todo(self) -> list[int]:
        """The songs that some network of this level has not heard."""
        lacking = set().union(*(self._unheard[n] for n in self.networks))
        return [t for t in self._all if t in lacking]

    def _music(self, track_ids: Sequence[int]) -> float:
        return music_of(self.project.tracks(), track_ids)

    def _update(self, *_) -> None:
        better, runner = "tsumugi" in self.networks, self.runs_on.runner
        self.form.setRowVisible(self.runs_on, better)
        self.message.setVisible(better and bool(self.message.text()))
        todo = self._todo()
        again = len(self._again.intersection(todo))
        self.songs.setText(f"{len(todo):,} of {len(self._all):,} to hear" +
                           (f", {'all' if again == len(todo) else f'{again:,}'} again, for the note under each chord" if again else ""))
        music = {n: self._music([t for t in todo if t in self._unheard[n]]) for n in self.networks}
        seconds, size = cost(music, runner, len(todo))
        free = shutil.disk_usage(self.project.data_dir).free
        fits, ready = size + ROOM < free, runner is not None or not better
        if not todo:
            self.estimate.setText("The chords of these songs have been heard already.")
        else:
            text = f"{span_text(self._music(todo))} of music"
            if seconds is not None:
                text += f": about {span_text(seconds)}."
            elif ready:
                text += ". How long Tsumugi takes on this card is not known yet: the status bar will tell after the first songs."
            else:
                text += "."
            text += f" About {size_text(size)} on the disk, which has {size_text(free)} free."
            self.estimate.setText(text if fits else f"<b>Not enough room.</b> {text}")
        about = []
        for n in self.networks:
            f = FILES[n]
            there = is_present(f, self.project.model_dir)
            about.append(f.about + ("" if there else f" It is downloaded once ({size_text(f.size)} from {f.url.split('/')[2]})."))
        self.about.setText("\n\n".join(about))
        self.start.setEnabled(bool(todo) and ready and fits)

    def _accept(self) -> None:
        self.track_ids = self._todo()
        QSettings().setValue(LEVEL_KEY, self.level.currentData())
        if "tsumugi" in self.networks:
            self.runner = self.runs_on.runner
            self.runs_on.remember()
        self.accept()
