"""What is asked before there is a library: where the music is, and whether all of it is wanted."""

from __future__ import annotations

import os

import shiboken6
from PySide6.QtCore import Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..collection import short_path
from ..old_analyses import size_text
from ..project import Project
from .draft_line import analysis_text, music
from .drops import Drops
from .jobs import JobRunner
from .music_folders import add_folder, ask_for_folder, remove_folder, usual_folder
from .runners import span_text

EVERYTHING, CHOOSE = "everything", "choose"
LOOKING = "Looking at the music folders"        # the job's title


def _large(label: QLabel, factor: float) -> QLabel:
    font = label.font()
    font.setBold(True)
    font.setPointSizeF(font.pointSizeF() * factor)
    label.setFont(font)
    return label


class Answer(QFrame):
    """One of the ways to begin, with what it costs."""

    def __init__(self, title: str, text: str, button: str, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.setBackgroundRole(QPalette.ColorRole.Base)
        about = QLabel(text)
        about.setWordWrap(True)
        self.cost = QLabel()
        self.cost.setWordWrap(True)
        self.cost.setStyleSheet("color: gray;")
        self.button = QPushButton(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(_large(QLabel(title), 1.25))
        layout.addWidget(about)
        layout.addStretch(1)
        layout.addWidget(self.cost)
        layout.addWidget(self.button)


class FolderRows(QWidget):
    """The music folders, each with a button that takes it away again."""

    removeAsked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.buttons: dict[str, QPushButton] = {}
        self._rows: list[QWidget] = []

    def show_folders(self, folders: list[str]) -> None:
        for row in self._rows:
            row.hide()                      # (its button may be the one just clicked)
            self._layout.removeWidget(row)
            row.deleteLater()
        self._rows, self.buttons = [], {}
        for folder in folders:
            row, button = QWidget(), QPushButton("Remove")
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(QLabel(f"<b>{short_path(folder)}</b>"), 1)
            line.addWidget(button)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, folder=folder: self.removeAsked.emit(folder))
            self._layout.addWidget(row)
            self._rows.append(row)
            self.buttons[folder] = button


class FirstStart(QDialog):
    """`answer`, once accepted: `EVERYTHING` or `CHOOSE`. The folders are added, and their songs listed, while it is open."""

    def __init__(self, project: Project, jobs: JobRunner, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Welcome to 441Hz")
        self.project, self.jobs = project, jobs
        self.answer = ""
        self.looking = False
        intro = QLabel("One folder is enough, with all the folders inside it. 441Hz only reads your files: it never changes, moves "
                       "or deletes them.")
        intro.setWordWrap(True)
        self.rows = FolderRows()
        self.usual = QPushButton()
        if (usual := usual_folder()) is not None:
            self.usual.setText(f"Look in {short_path(str(usual))}")
            self.usual.clicked.connect(lambda: self._add(add_folder(project, usual, self)))
        self.other = QPushButton()
        self.other.setAutoDefault(False)
        self.other.clicked.connect(lambda: self._add(ask_for_folder(project, self)))
        self.found = QLabel()
        self.found.setWordWrap(True)
        self.everything = Answer("Everything", "All your songs are analysed, and so is every new one you put in the folder later.",
                                 "Take everything")
        self.choose = Answer("Let me choose", "Your songs are listed, and you tick folders, artists, albums or single songs: now, and "
                             "whenever you like.", "Choose…")
        self.choose.cost.setText("Some seconds for an album.")
        self.everything.button.clicked.connect(lambda: self._answer(EVERYTHING))
        self.choose.button.clicked.connect(lambda: self._answer(CHOOSE))
        self.answers = QWidget()
        both = QHBoxLayout(self.answers)
        both.setContentsMargins(0, 0, 0, 0)
        both.setSpacing(14)
        both.addWidget(self.everything, 1)
        both.addWidget(self.choose, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.usual)
        buttons.addWidget(self.other)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(_large(QLabel("Where is your music?"), 1.5))
        layout.addWidget(intro)
        layout.addWidget(self.rows)
        layout.addLayout(buttons)
        layout.addWidget(self.found)
        layout.addWidget(self.answers, 1)
        self.resize(720, 460)

        self.rows.removeAsked.connect(self._remove)
        jobs.progress.connect(self._on_progress)
        Drops(self).dropped.connect(self._drop)
        self._show()
        if project.sources():               # it was closed before it was answered
            self._look()

    def _show(self) -> None:
        """What the folders are, and what is in them."""
        sources = self.project.sources()
        self.rows.show_folders(sources)
        self.usual.setVisible(not sources and usual_folder() is not None)
        self.other.setText("Add another folder…" if sources else "Choose a folder…")
        collection = self.project.collection()
        songs = [t.id for t in collection.songs.values() if t.found]
        self.answers.setVisible(bool(songs) and not self.looking)
        if self.looking or not sources:
            self.found.setText("Looking for songs…" if self.looking else "")
        elif not songs:
            self.found.setText("There are no songs in it that 441Hz can read." if len(sources) == 1 else
                               "There are no songs in them that 441Hz can read.")
        else:
            self.found.setText(f"<b>{len(songs):,} song{'s' * (len(songs) != 1)}</b>, {span_text(music(collection.songs, songs))} of music. "
                               "Which of them do you want to explore?")
            time, size = analysis_text(collection.songs, songs)
            self.everything.cost.setText(f"The analysis takes {time}, and {size_text(size)} on the disk. You can cancel it at any "
                                         "time, and go on later.")

    # --- the folders ---

    def _add(self, folder: str) -> None:
        if folder:
            self._look()

    def _drop(self, paths: list[str]) -> None:
        """Folders can be dropped here too."""
        if not self.looking and any([add_folder(self.project, p, self) for p in paths if os.path.isdir(p)]):
            self._look()

    def _remove(self, folder: str) -> None:
        if remove_folder(self.project, folder, self):
            self._show()

    def _look(self) -> None:
        self.looking = True
        self._show()
        for button in (self.other, *self.rows.buttons.values()):
            button.setEnabled(False)
        self.jobs.submit(LOOKING, lambda project, progress: project.scan(progress), self._looked)
        self.jobs.busyChanged.connect(self._on_busy)

    def _on_progress(self, _stage: str, done: int, _total: int) -> None:
        if self.looking and done:
            self.found.setText(f"Looking for songs… {done:,}")

    def _looked(self, _result) -> None:
        if shiboken6.isValid(self):
            self._ended()

    def _on_busy(self, busy: bool) -> None:
        """Also when it failed, or was cancelled."""
        if not busy and self.looking:
            self._ended()

    def _ended(self) -> None:
        self.looking = False
        self.jobs.busyChanged.disconnect(self._on_busy)
        self.project.refresh()
        self.other.setEnabled(True)
        self._show()

    # --- the answers ---

    def _answer(self, answer: str) -> None:
        self.answer = answer
        if answer == EVERYTHING:
            for source in self.project.sources():
                self.project.choose_folder(source)
        self.accept()

    def done(self, result: int) -> None:
        """Closed while it still looks: it can go on another time."""
        self.jobs.progress.disconnect(self._on_progress)
        if self.looking:
            self.looking = False
            self.jobs.busyChanged.disconnect(self._on_busy)
            self.jobs.cancel()
        super().done(result)


__all__ = ["CHOOSE", "EVERYTHING", "LOOKING", "FirstStart"]
