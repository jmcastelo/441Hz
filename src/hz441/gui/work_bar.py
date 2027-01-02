"""The line over the songs of the Library window: how many are meant, and what can be done with them. A button is there only if there
is something for it to do. While a job runs, its progress takes their place."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..collection import AGAIN, ANALYSE, DELETE, FORGET, HEAR, READ, SEPARATE, Collection
from . import notes_dialog
from .draft_line import music
from .job_bar import JobBar
from .jobs import JobRunner
from .runners import span_text

BUTTONS = {ANALYSE: ("Analyse", "{songs} of your library not analysed yet"),
           HEAR: ("Hear the chords…", "{songs} whose chords have not been heard, or only the quick way"),
           SEPARATE: ("Separate into parts…", "{songs} not yet separated into drums, bass, voice and the rest, or not into instruments and backing voices"),
           READ: ("Read the notes…", "{songs} with separated parts, in some of which a network has not yet read the notes"),
           AGAIN: ("Analyse again…", "{songs} that could not be analysed, or were with another version of librosa"),
           DELETE: ("Delete work…", "Separated parts, or chords, of {songs}: to free room on the disk. The songs stay"),
           FORGET: ("Forget…", "{songs} that are not found, with all their work")}


def _count(n: int) -> str:
    return f"{n:,} song{'s' * (n != 1)}"


def about(collection: Collection, songs: Sequence[int], picked: bool) -> str:
    """Which songs are meant. `picked`: they are the selected rows, and not all that is listed."""
    if not songs:
        return ""
    text = f"<b>{_count(len(songs))} selected</b>" if picked else f"{_count(len(songs))} in the list"
    ours = sum(collection.songs[s].chosen for s in songs)
    if not ours:
        return f"{text}, not in the library"
    return text + (f", {ours:,} in the library" if ours < len(songs) else f" ({span_text(music(collection.songs, songs))})")


class WorkBar(QWidget):
    asked = Signal(str, list)       # what to do (`Collection.can`), and the songs

    def __init__(self, jobs: JobRunner, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.text = QLabel()
        self.text.setToolTip("The buttons are for the rows you select, with all the songs in them, or for all that is listed if you select "
                             "none.\nChords and parts are for the songs of your library: tick others and press Apply first.")
        self.buttons = {kind: QPushButton(name) for kind, (name, _) in BUTTONS.items()}
        self._can: dict[str, list[int]] = {}
        self.line = QWidget()
        row = QHBoxLayout(self.line)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.text, 1)
        for kind, button in self.buttons.items():
            button.clicked.connect(lambda _=False, kind=kind: self.asked.emit(kind, self._can[kind]))
            button.hide()
            row.addWidget(button)
        self.progress = JobBar(jobs, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.line)
        layout.addWidget(self.progress)
        self.setFixedHeight(max(self.buttons[HEAR].sizeHint().height(), self.progress.sizeHint().height()))     # (nothing jumps)
        jobs.busyChanged.connect(self._on_busy)
        self._on_busy(jobs.busy)

    def _on_busy(self, busy: bool) -> None:
        self.line.setVisible(not busy)

    def show_songs(self, collection: Collection, songs: Sequence[int], picked: bool) -> None:
        self.text.setText(about(collection, songs, picked))
        self._can = collection.can(songs)
        for kind, button in self.buttons.items():
            button.setVisible(bool(self._can[kind]) and (kind != READ or notes_dialog.possible()))
            button.setToolTip(BUTTONS[kind][1].format(songs=_count(len(self._can[kind]))))


__all__ = ["WorkBar", "about"]
