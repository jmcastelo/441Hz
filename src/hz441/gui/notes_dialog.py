"""Asking for the notes of separated songs to be heard by a network (`notes`): on what, how long it will take."""

from __future__ import annotations

import shutil
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..library import Track
from ..notes.models import DETTATO
from ..old_analyses import size_text
from ..parts.engines import CARD
from ..parts.models import is_present
from ..parts.run import ROOM, Runner
from ..parts.store import PLAYED_BYTES_PER_SECOND
from ..project import Project
from . import parts_dialog
from .runners import RunnerBox, last_runner, music_of, runner_key, save_speed, saved_speed, span_text

RUNNER_KEY = "notes/runner"         # the card used last
SPEED_KEY = "notes/speed"
VOICES_TIME = 0.3                   # of the time of a whole song, that the lead and the backing voices alone take
MISSING = ("Dettato needs a graphics card, and PyTorch (pytorch.org) in the build for it, in the Python that runs 441Hz or in another one, "
           "which then needs soxr too (pip install soxr). "
           "Without them, 441Hz goes on with the notes that it finds itself.")


def possible() -> bool:
    """Not if the last songs were separated on the processor: then there is no card for it."""
    return parts_dialog.instruments_possible()


def work(tracks: Mapping[int, Track], songs: Sequence[int], read: Collection[int]) -> float:
    """Seconds of music that take as long as these songs, if those of them that have been `read` lack only the notes of their voices."""
    return music_of(tracks, [s for s in songs if s not in read]) + VOICES_TIME * music_of(tracks, [s for s in songs if s in read])


def remember_speed(runner: Runner, music: float, seconds: float) -> None:
    save_speed(runner_key(SPEED_KEY, runner), music, seconds)


def cost(music: float, runner: Runner | None) -> tuple[float | None, float]:
    """How many seconds so much music takes, with all its parts (None: not known), and the bytes it needs."""
    speed = saved_speed(runner_key(SPEED_KEY, runner)) if runner is not None else None
    return (music / speed if speed else None), music * PLAYED_BYTES_PER_SECOND


def last_choice(model_dir: Path) -> Runner | None:
    """What it ran on the last time; None if it has to be asked: nothing has been chosen yet, or it has to be downloaded."""
    runner = last_runner(RUNNER_KEY)
    return runner if runner is not None and runner.kind == CARD and is_present(DETTATO, model_dir) else None


class NotesDialog(QDialog):
    """`track_ids` and `runner` say what was asked for, once accepted. Nothing is run or downloaded here."""

    def __init__(self, project: Project, songs: Sequence[int], parent=None, new: bool = False):
        """`songs`: those asked for, whether their notes have been heard or not. `new`: they have just come in."""
        super().__init__(parent)
        self.setWindowTitle("Read the notes of the new songs" if new else "Read the notes")
        self.project = project
        self.runner: Runner | None = None
        self.track_ids, self._read = project.notes_unheard(songs), project.parts.with_played()

        intro = QLabel("A trained network listens to the separated parts of every song, and writes down which notes the bass, the voice and the "
                       "instruments play: when each starts, and when it ends. 441Hz finds notes by itself too, but it misses many: in 100 pop "
                       "songs it had 27 of 100 starts right, and the network 56. Your music files are not touched. It runs in the background; if "
                       "you cancel it, it goes on from there next time.")
        intro.setWordWrap(True)
        self.songs = QLabel(f"{len(self.track_ids):,} of {len(songs):,} to read")
        self.runs_on = RunnerBox("notes", RUNNER_KEY, MISSING)
        self.message = self.runs_on.message
        form = QFormLayout()
        form.addRow("Songs:", self.songs)
        form.addRow("Runs on:", self.runs_on)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.about = QLabel(DETTATO.about + " It takes about 7 GB of the card's memory." + (
            "" if is_present(DETTATO, project.model_dir) else
            f" It is downloaded once ({size_text(DETTATO.size)} from {DETTATO.url.split('/')[2]})."))
        self.about.setWordWrap(True)
        self.about.setStyleSheet("color: gray;")
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.start = box.button(QDialogButtonBox.StandardButton.Ok)
        self.start.setText("Read them")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        for w in (self.message, self.estimate, self.about):
            layout.addWidget(w)
        layout.addStretch(1)
        layout.addWidget(box)
        self.resize(620, 360)

        self.runs_on.changed.connect(self._update)
        self.runs_on.look()

    def _update(self) -> None:
        runner, music = self.runs_on.runner, music_of(self.project.tracks(), self.track_ids)
        self.message.setVisible(bool(self.message.text()))
        seconds, size = cost(work(self.project.tracks(), self.track_ids, self._read), runner)
        free = shutil.disk_usage(self.project.data_dir).free
        fits = size + ROOM < free
        if not self.track_ids:
            self.estimate.setText("The notes of these songs have been read already.")
        else:
            text = f"{span_text(music)} of music, and each part of it is listened to"
            if again := len(self._read.intersection(self.track_ids)):
                every = "all" if again == len(self.track_ids) else f"{again:,} of the {len(self.track_ids):,} songs"
                text += f" ({every} lacking only the notes of the lead and of the backing voices: those read stay)"
            if seconds is not None:
                text += f": about {span_text(seconds)}."
            elif runner is not None:
                text += ". How long it takes on this card is not known yet: the status bar will tell after the first songs."
            else:
                text += "."
            text += f" About {size_text(size)} on the disk, which has {size_text(free)} free."
            self.estimate.setText(text if fits else f"<b>Not enough room.</b> {text}")
        self.start.setEnabled(bool(self.track_ids) and runner is not None and fits)

    def _accept(self) -> None:
        self.runner = self.runs_on.runner
        self.runs_on.remember()
        self.accept()


__all__ = ["NotesDialog", "cost", "last_choice", "possible", "remember_speed", "work"]
