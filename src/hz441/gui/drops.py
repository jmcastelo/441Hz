"""Dropping folders, files and playlists on a window."""

from __future__ import annotations

import os
from collections.abc import Sequence

from PySide6.QtCore import QEvent, QObject, QTimer, Signal
from PySide6.QtWidgets import QMessageBox, QWidget

from ..collection import short_path
from ..dropped import Dropped, around, outside
from .dialogs import ask


class Drops(QObject):
    """Has a window take them."""

    dropped = Signal(list)          # the paths

    def __init__(self, window: QWidget):
        super().__init__(window)
        window.setAcceptDrops(True)
        window.installEventFilter(self)

    def eventFilter(self, _window, event) -> bool:  # noqa: N802 - Qt API
        if event.type() not in (QEvent.Type.DragEnter, QEvent.Type.Drop):
            return False
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if not paths:
            return False
        event.acceptProposedAction()
        if event.type() == QEvent.Type.Drop:        # (at once, a question would keep the other program waiting)
            QTimer.singleShot(0, self, lambda: self.dropped.emit(paths))
        return True


def _names(paths: Sequence[str]) -> str:
    """The first ones by name."""
    names = [f"“{os.path.basename(p) or p}”" for p in paths]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}" if len(names) < 4 else \
        f"{', '.join(names[:2])} and {len(names) - 2:,} more"


def ask_where(drop: Dropped, sources: Sequence[str], parent: QWidget) -> list[str] | None:
    """What of this is in no music folder has to be added, for its songs to be listed: which music folders to add, or None to
    leave it."""
    folders = around(outside(drop.folders, sources))
    files = outside(drop.paths, [*sources, *folders])
    if not folders and not files:
        return []
    their = around(files)
    text = f"{_names(folders)} {'is' if len(folders) == 1 else 'are'} not in your music folders.<br>" if folders else ""
    if files:
        text += (f"{len(files):,} {'more ' * bool(folders)}file{'s are' if len(files) > 1 else ' is'} in {short_path(their[0])}, which is "
                 "not in your music folders.<br>" if len(their) == 1 else
                 f"{len(files):,} {'more ' * bool(folders)}files are in {len(their)} folders that are not in your music folders.<br>")
    box = QMessageBox(QMessageBox.Icon.Question, "Add music", text + "<br>441Hz lists the songs of your music folders. What you dropped is "
                      "ticked, and nothing else in them; and nothing is analysed until you press Apply.", parent=parent)
    role = QMessageBox.ButtonRole.AcceptRole
    whole = box.addButton("Add the folder" if len(folders) + len(their) == 1 else "Add the folders", role)
    only = box.addButton("Add only the files", role) if files and not folders else None
    box.addButton(QMessageBox.StandardButton.Cancel)
    ask(box)
    if box.clickedButton() is whole:
        return [*folders, *their]
    return files if only is not None and box.clickedButton() is only else None


__all__ = ["Drops", "ask_where"]
