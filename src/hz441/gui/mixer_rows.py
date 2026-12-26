"""The rows of a mixer: for each part its name, a slider, what it stands at, *Off* and *Alone*. Above them, in songs of which it is
known, a row for whoever leads, which says who that is and wears their colour.

`MixerRows` shows what it is told, and says what is done to it by hand; what that means is the business of the `Mixer`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from ..analysis.parts import label
from ..mix import LEAD, Sliders
from ..parts import PARTS
from ..parts.pair import LEFT
from .fader import Fader
from .part_colours import COLOURS
from .part_ticks import EVERYBODY, swatch

INSET = 18              # pixels: how far the instruments stand in, under the rest
ICON = 12
WHOEVER_LEADS = "Whoever leads"
NOBODY_COLOUR = QColor("#9a9aa2")       # of the row of whoever leads, while nobody does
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

    def __init__(self, name: str):
        self._make(label(name), COLOURS[name], ", all its instruments together" if name == "rest" else "", INSET * (name not in PARTS))
        if name == LEFT:
            self.text.setToolTip("The rest without its instruments: what none of them was found to play")

    def _make(self, title: str, colour: QColor, more: str, inset: int = 0) -> None:
        """`more`: to be said of the slider."""
        self.name, self.icon, self.text = QWidget(), QLabel(), QLabel(title)
        self.icon.setPixmap(swatch(colour).pixmap(ICON, ICON))
        line = QHBoxLayout(self.name)
        line.setContentsMargins(inset, 0, 0, 0)
        line.setSpacing(6)
        line.addWidget(self.icon)
        line.addWidget(self.text, 1)
        self.fader = Fader(colour)
        self.fader.setAccessibleName(title)
        self.fader.setToolTip(f"{title}: softer to the left, louder to the right{more}. At the mark it is as recorded, and a "
                              "double-click goes there.\nThe bar below shows how loud it is right now")
        self.value = QLabel()
        self.value.setFixedWidth(self.value.fontMetrics().horizontalAdvance("−9.9 dB "))
        self.off = self._button("Off", "off", f"{title}: not heard")
        self.alone = self._button("Alone", "alone", f"{title}: heard alone, or with whatever else is set to Alone")

    @staticmethod
    def _button(text: str, kind: str, tip: str) -> QToolButton:
        button = QToolButton(text=text, checkable=True, toolTip=tip)
        button.setStyleSheet(f"QToolButton:checked {{ {LIT[kind]} border: none; border-radius: 3px; }}")
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        return button

    @property
    def widgets(self) -> tuple[QWidget, ...]:
        return self.name, self.fader, self.value, self.off, self.alone


class LeadRow(Row):
    """The row of whoever leads. Under its title it says who that is now, and the slider and the square are in their colour."""

    def __init__(self):
        self._make(WHOEVER_LEADS, NOBODY_COLOUR, ", on top of their own slider")
        self.text.setToolTip("Whoever carries the tune, one after the other: the singer, an instrument, or in a solo of theirs the "
                             "bass or the drums")
        self.now = QLabel()
        font = self.now.font()
        font.setPointSizeF(0.85 * font.pointSizeF())
        self.now.setFont(font)
        self.now.setStyleSheet("color: gray;")
        line = self.name.layout()
        line.removeWidget(self.text)
        both = QVBoxLayout()
        both.setSpacing(0)
        both.addWidget(self.text)
        both.addWidget(self.now)
        line.addLayout(both, 1)
        # As wide as for any of them: else the sliders would move when another one takes over.
        self.now.setMinimumWidth(max(self.now.fontMetrics().horizontalAdvance(f"{label(name)} now ") for name in EVERYBODY))
        self.show_leader(None, False)

    def show_leader(self, who: str | None, playing: bool) -> None:
        """`playing`: whether the playhead is in this song, so that there is a now."""
        colour = NOBODY_COLOUR if who is None else COLOURS[who]
        if colour != self.fader.colour:
            self.icon.setPixmap(swatch(colour).pixmap(ICON, ICON))
            self.fader.show_colour(colour)
        self.now.setText(f"{'nobody' if who is None else label(who).lower()} now" if playing else " ")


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
        self.line = QFrame(frameShape=QFrame.Shape.HLine)       # under whoever leads, who is one of those below
        self.line.setStyleSheet("color: gray;")
        self.line.hide()

    def show_rows(self, names: Sequence[str]) -> None:
        """The parts of another song."""
        if tuple(names) == self.names:
            return
        for name in self.names:
            for widget in self.rows[name].widgets:
                self._grid.removeWidget(widget)
                widget.hide()
        self.names = tuple(names)
        self._grid.removeWidget(self.line)
        self.line.setVisible(LEAD in self.names)
        if LEAD in self.names:                  # (always the first)
            self._grid.addWidget(self.line, 1, 0, 1, -1)
        for i, name in enumerate(self.names):
            i += LEAD in self.names and name != LEAD
            if name not in self.rows:
                self.rows[name] = self._made(name)
            for column, widget in enumerate(self.rows[name].widgets):
                self._grid.addWidget(widget, i, column)
                widget.show()

    def _made(self, name: str) -> Row:
        row = LeadRow() if name == LEAD else Row(name)
        row.fader.moved.connect(lambda gain: self.moved.emit(name, gain))
        row.off.clicked.connect(lambda on: self.offClicked.emit(name, on))
        row.alone.clicked.connect(lambda on: self.aloneClicked.emit(name, on))
        return row

    def show_sliders(self, sliders: Sliders, heard: bool) -> None:
        """Where they stand. Pale: all of them, unless the mix is what is `heard`; else those of what is silent in it."""
        here = sliders.among(self.names)
        for name in self.names:
            row, gain, silent = self.rows[name], here.level.get(name, 1.0), here.quiet(name, self.names)
            row.fader.show_gain(gain, pale=silent or not heard)
            row.value.setText("off" if silent else in_words(gain))
            row.value.setStyleSheet("" if heard and not silent else "color: gray;")
            row.off.setChecked(name in here.off)
            row.alone.setChecked(name in here.alone)

    def show_leader(self, who: str | None, playing: bool) -> None:
        """Who leads now: for the row that is theirs, if there is one."""
        if LEAD in self.names:
            self.rows[LEAD].show_leader(who, playing)

    def show_levels(self, levels: Mapping[str, float]) -> None:
        """How loud each is now, in dB beside the song's loudness; nothing for those that are not named."""
        for name in self.names:
            self.rows[name].fader.show_level(levels.get(name))
