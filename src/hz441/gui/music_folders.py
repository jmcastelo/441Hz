"""The folders that hold the music: to add and remove them. Adding one lists its songs, and puts none of them in the library."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)

from ..collection import short_path
from ..music_files import under
from ..project import Project
from .dialogs import forgetting

PATH = Qt.ItemDataRole.UserRole
LOOK_KEY = "library/look"           # whether 441Hz looks at them when it opens


def usual_folder() -> Path | None:
    """Where music usually is, if there is such a folder."""
    return music if (music := Path.home() / "Music").is_dir() else None


def looks_alone() -> bool:
    """Whether 441Hz looks for new songs when it opens."""
    return QSettings().value(LOOK_KEY, True, bool)


def ask_for_folder(project: Project, parent: QWidget) -> str:
    """Let the user add a music folder. The one added, "" for none."""
    folder = QFileDialog.getExistingDirectory(parent, "Add a music folder", str(usual_folder() or Path.home()))
    return add_folder(project, folder, parent) if folder else ""


def add_folder(project: Project, folder: str | Path, parent: QWidget) -> str:
    folder = str(Path(folder).expanduser().resolve())
    around = next((s for s in project.sources() if under(folder, s)), None)
    if around is not None:
        QMessageBox.information(parent, "Add a music folder", f"{short_path(folder)} is already there"
                                + (f", inside {short_path(around)}." if around != folder else "."))
        return ""
    return project.add_source(folder, chosen=False)


def remove_folder(project: Project, folder: str, parent: QWidget) -> bool:
    """Forget a music folder, if the user means it."""
    songs = project.at_stake(project.library.only_in(folder))
    text = (f"Forget {short_path(folder)} and its {forgetting(project, songs)}\nThe files on disk are not touched." if songs
            else f"Forget {short_path(folder)}?")
    if QMessageBox.question(parent, "Remove a music folder", text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                            QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
        return False
    project.remove_source(folder)
    return True


class MusicFolders(QWidget):
    """The list, with its two buttons. What they do is done at once."""

    changed = Signal()

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.list = QListWidget()
        self.add = QPushButton("Add a folder…")
        self.remove = QPushButton("Remove…")
        self.add.clicked.connect(lambda: ask_for_folder(project, self) and self._changed())
        self.remove.clicked.connect(self._remove)
        self.list.itemSelectionChanged.connect(lambda: self.remove.setEnabled(bool(self.list.selectedItems())))
        buttons = QVBoxLayout()
        buttons.addWidget(self.add)
        buttons.addWidget(self.remove)
        buttons.addStretch(1)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.list, 1)
        row.addLayout(buttons)
        self._fill()

    def _fill(self) -> None:
        self.list.clear()
        for source in self.project.sources():
            self.list.addItem(short_path(source))
            self.list.item(self.list.count() - 1).setData(PATH, source)
        self.remove.setEnabled(False)

    def _changed(self) -> None:
        self._fill()
        self.changed.emit()

    def _remove(self) -> None:
        if remove_folder(self.project, self.list.selectedItems()[0].data(PATH), self):
            self._changed()


class MusicFoldersDialog(QDialog):
    """`changed` says whether the folders are others than when it opened."""

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Music folders")
        self.changed = False
        intro = QLabel("441Hz lists the songs in these folders and in all the folders inside them, for you to choose from. Removing "
                       "a folder here forgets its songs and what was worked out about them. Your files are not touched.")
        intro.setWordWrap(True)
        self.folders = MusicFolders(project)
        self.folders.changed.connect(self._on_changed)
        self.look = QCheckBox("Look for new songs in them when 441Hz opens")
        self.look.setToolTip("In the background. What it finds is said at the bottom of the window. Without this tick, 441Hz looks\n"
                             "when you choose Music → Update library")
        self.look.setChecked(looks_alone())
        self.look.toggled.connect(lambda on: QSettings().setValue(LOOK_KEY, on))
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.folders, 1)
        layout.addWidget(self.look)
        layout.addWidget(box)
        self.resize(560, 300)

    def _on_changed(self) -> None:
        self.changed = True


__all__ = ["MusicFolders", "MusicFoldersDialog", "add_folder", "ask_for_folder", "looks_alone", "remove_folder", "usual_folder"]
