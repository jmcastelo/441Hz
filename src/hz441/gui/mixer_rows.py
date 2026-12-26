"""The rows of a mixer: for each part its name, a slider, what it stands at, *Off* and *Alone*.

`MixerRows` shows what it is told, and says what is done to it by hand; what that means is the business of the `Mixer`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QToolButton, QWidget

from ..analysis.parts import label
from ..mix import Sliders
from ..parts import PARTS
from ..parts.pair import LEFT
from .fader import Fader
from .part_colours import COLOURS
from .part_ticks import swatch

INSET = 18              # pixels: how far the instruments stand in, under the rest
ICON = 12
LIT = {"off": "background: #d9822b; color: #1c1c20;",
       "alone": "background: palette(highlight); color: palette(highlighted-text);"}


def in_words(gain: float) -> str:
    """Where a slider stands: *full*, *off*, or how many decibels from full."""
    if gain <= 0:
        return "off"
    db = 20 * math.log10(gain)
    if abs(db) < 0.05:
        return "full"
    return f"{db:+.{abs(db) < 9.95:d}f} dB".replace("-", "−")


class Row:
    """The widgets of one part."""

    def __init__(self, name: str, inset: bool):
        self.name = QWidget()
        icon, text = QLabel(), QLabel(label(name))
        icon.setPixmap(swatch(COLOURS[name]).pixmap(ICON, ICON))
        if name == LEFT:
            text.setToolTip("The rest without its instruments: what none of them was found to play")
        line = QHBoxLayout(self.name)
        line.setContentsMargins(INSET if inset else 0, 0, 0, 0)
        line.setSpacing(6)
        line.addWidget(icon)
        line.addWidget(text, 1)
        self.fader = Fader(COLOURS[name])
        self.fader.setAccessibleName(label(name))
        self.fader.setToolTip(f"{label(name)}: softer to the left, louder to the right"
                              + (", all its instruments together" if name == "rest" else "")
                              + ". At the mark it is as recorded, and a double-click goes there.\nThe bar below shows how loud it "
                              "is right now")
        self.value = QLabel()
        self.value.setFixedWidth(self.value.fontMetrics().horizontalAdvance("−9.9 dB "))
        self.off = self._button("Off", "off", f"{label(name)}: not heard")
        self.alone = self._button("Alone", "alone", f"{label(name)}: heard alone, or with whatever else is set to Alone")

    @staticmethod
    def _button(text: str, kind: str, tip: str) -> QToolButton:
        button = QToolButton(text=text, checkable=True, toolTip=tip)
        button.setStyleSheet(f"QToolButton:checked {{ {LIT[kind]} border: none; border-radius: 3px; }}")
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        return button

    @property
    def widgets(self) -> tuple[QWidget, ...]:
        return self.name, self.fader, self.value, self.off, self.alone


class MixerRows(QWidget):
    moved = Signal(str, float)          # a slider, by hand: whose, and the gain
    offClicked = Signal(str, bool)
    aloneClicked = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.names: tuple[str, ...] = ()        # from top to bottom
        self.rows: dict[str, Row] = {}          # made when first needed; those of `names` are seen
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(3)
        self._grid.setColumnStretch(1, 1)

    def show_rows(self, names: Sequence[str]) -> None:
        """The parts of another song."""
        if tuple(names) == self.names:
            return
        for name in self.names:
            for widget in self.rows[name].widgets:
                self._grid.removeWidget(widget)
                widget.hide()
        self.names = tuple(names)
        for i, name in enumerate(self.names):
            if name not in self.rows:
                self.rows[name] = self._made(name)
            for column, widget in enumerate(self.rows[name].widgets):
                self._grid.addWidget(widget, i, column)
                widget.show()

    def _made(self, name: str) -> Row:
        row = Row(name, inset=name not in PARTS)
        row.fader.moved.connect(lambda gain: self.moved.emit(name, gain))
        row.off.clicked.connect(lambda on: self.offClicked.emit(name, on))
        row.alone.clicked.connect(lambda on: self.aloneClicked.emit(name, on))
        return row

    def show_sliders(self, sliders: Sliders, heard: bool) -> None:
        """Where they stand. Pale: all of them, unless the mix is what is `heard`; else those of what is silent in it."""
        here = sliders.among(self.names)
        instruments = [name for name in self.names if name not in PARTS]
        for name in self.names:
            row, gain = self.rows[name], here.level.get(name, 1.0)
            silent = all(here.silent(player) for player in (instruments if name == "rest" and instruments else (name,)))
            row.fader.show_gain(gain, pale=silent or not heard)
            row.value.setText("off" if silent else in_words(gain))
            row.value.setStyleSheet("" if heard and not silent else "color: gray;")
            row.off.setChecked(name in here.off)
            row.alone.setChecked(name in here.alone)

    def show_levels(self, levels: Mapping[str, float]) -> None:
        """How loud each is now, in dB beside the song's loudness; nothing for those that are not named."""
        for name in self.names:
            self.rows[name].fader.show_level(levels.get(name))
