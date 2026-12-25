"""The parts and instruments of a song as a row of boxes to tick, each in its colour and with a share beside its name.

*All* ticks them all, and stays the choice from song to song whatever their instruments. Else the names ticked are kept: a song
that has some of them shows those, and one that has none of them shows everything, while the choice waits for the next.
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QCheckBox, QLabel, QWidget

from ..analysis.parts import KINDS, label, under_the_rest
from .controls import tick
from .flow_layout import FlowLayout
from .part_colours import COLOURS

EVERYBODY = under_the_rest([name for kind in KINDS.values() for name in kind if name != "voice"])     # from top to bottom
ALL = "all"             # the setting, when everything is ticked
SWATCH = 10             # pixels


def swatch(colour: QColor) -> QIcon:
    """A small square of this colour."""
    pix = QPixmap(4 * SWATCH, 4 * SWATCH)       # (sharp on a dense screen)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawRoundedRect(QRectF(2, 2, 4 * SWATCH - 4, 4 * SWATCH - 4), 8, 8)
    p.end()
    return QIcon(pix)


class PartTicks(QWidget):
    changed = Signal()          # another choice, by hand

    def __init__(self, tip: str = "", key: str | None = None, parent=None) -> None:
        """`tip`: what the share beside a name is, with {name} and {share} (in per cent); `key`: the setting of the choice."""
        super().__init__(parent)
        self._tip, self._key = tip, key
        self._names: list[str] = []             # of the song shown
        self._chosen: set[str] | None = None    # None: everything
        saved = QSettings().value(key) if key else None
        if saved is not None and saved != ALL:
            self._chosen = {name for name in str(saved).split(",") if name in EVERYBODY}
        row = FlowLayout(self, spacing=10)
        self.all = tick("All", "Tick every part, or none")
        self.all.clicked.connect(self._all_clicked)
        row.addWidget(self.all)
        self.boxes: dict[str, QCheckBox] = {}
        for name in EVERYBODY:
            box = self.boxes[name] = tick(label(name))
            box.setIcon(swatch(COLOURS[name]))
            box.clicked.connect(self._clicked)
            row.addWidget(box)
        self.note = QLabel()
        self.note.setStyleSheet("color: gray;")
        row.addWidget(self.note)
        self.show_parts({})

    def show_parts(self, shares: Mapping[str, float], note: str = "") -> None:
        """The parts of another song, each with its share (NaN: none given); `note`: said beside them, as why there are none."""
        self._names = [name for name in EVERYBODY if name in shares]
        for name, box in self.boxes.items():
            box.setVisible(name in shares)
            share = shares.get(name, float("nan"))
            known = share == share
            box.setText(f"{label(name)} {100 * share:.0f} %" if known else label(name))
            box.setToolTip(self._tip.format(name=label(name), share=f"{100 * share:.0f}") if known else "")
        self.all.setVisible(len(self._names) > 1)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self._show_choice()

    def ticked(self) -> list[str]:
        """The parts to show, from top to bottom."""
        if self._chosen is None or (self._chosen and not self._chosen.intersection(self._names)):
            return list(self._names)
        return [name for name in self._names if name in self._chosen]

    def _show_choice(self) -> None:
        on = self.ticked()
        for name in self._names:
            self.boxes[name].setChecked(name in on)
        self.all.setCheckState(Qt.CheckState.Checked if len(on) == len(self._names) else
                               Qt.CheckState.PartiallyChecked if on else Qt.CheckState.Unchecked)

    def _choose(self, chosen: set[str] | None) -> None:
        self._chosen = chosen
        if self._key:
            QSettings().setValue(self._key, ALL if chosen is None else ",".join(sorted(chosen)))
        self._show_choice()
        self.changed.emit()

    def _all_clicked(self) -> None:
        # (whatever the click has made of the box: a third state is only for showing)
        self._choose(set() if len(self.ticked()) == len(self._names) else None)

    def _clicked(self) -> None:
        here = {name for name in self._names if self.boxes[name].isChecked()}
        waiting = (self._chosen or set()).difference(self._names)       # ticked, but not in this song
        if self._chosen and not self._chosen.intersection(self._names):
            waiting = set()                     # (none of them was: this is a new choice)
        self._choose(None if len(here) == len(self._names) else here | waiting if here else set())
