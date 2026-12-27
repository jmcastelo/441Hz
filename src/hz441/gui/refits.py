"""Whether the spaces are fitted again after every update, or take new songs as they are; and the button in the status bar that says
when a new fit is worth it in that case."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QPushButton

from ..project import Project

REFIT_KEY = "spaces/refit"
TIP = ("On: after every update the spaces are fitted again on all the songs, which takes the longer the more there are.\n"
       "Off: new songs are placed in the spaces as they are, in seconds, and nothing changes for the others. The status bar says\n"
       "when so many have come that a new fit is worth it.")


def refits() -> bool:
    return QSettings().value(REFIT_KEY, False, bool)


def set_refits(on: bool) -> None:
    QSettings().setValue(REFIT_KEY, on)


def what_follows(songs: int = 2, first: bool = False) -> str:
    """What happens after so many songs are analysed, in words. `first`: no song was analysed before, so there are no spaces yet."""
    if first:
        return "the spaces are fitted"
    return "the spaces are fitted again" if refits() else f"{'it is' if songs == 1 else 'they are'} placed in the spaces"


def bring_up_to_date(project: Project, progress: Callable | None = None, sel: int | None = None) -> dict:
    """The part of a job that gives new songs their place in the spaces: "fitted", which spaces were fitted, and "placed", how many
    songs were placed in the others."""
    return {"fitted": project.update_spaces(progress, sel=sel, refit=refits()), "placed": len(project.place_songs(progress, sel=sel))}


class RefitButton(QPushButton):
    """Says that a new fit is worth it."""

    asked = Signal(list)            # clicked: the selections with such spaces

    def __init__(self, parent=None):
        super().__init__("A refit is worth it", parent)
        self.setFlat(True)
        self.setStyleSheet("color: #2a78d6;")
        self._selections: list[int] = []
        self.clicked.connect(lambda: self.asked.emit(self._selections))
        self.hide()

    def tell(self, project: Project) -> None:
        found = {} if refits() else project.worth_refitting()
        self._selections = list(found)
        names = [project.selection(sel).name for sel in found]
        self.setToolTip("More than a tenth of the songs have come or gone since the spaces"
                        f"{' of ' + ', '.join(names) if len(project.selections()) > 1 else ''} were fitted, so they were made\n"
                        "for other songs than they hold now. Click to fit them again, in the background. Most sounds keep their\n"
                        "state and its colour.")
        self.setVisible(bool(found))


__all__ = ["RefitButton", "TIP", "bring_up_to_date", "refits", "set_refits", "what_follows"]
