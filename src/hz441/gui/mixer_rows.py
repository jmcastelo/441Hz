"""The rows of a mixer: for each part its name, a slider, what it stands at, *Off* and *Alone*. A row in which one player follows
another says who plays now and wears their colour: that of whoever leads, above the others, and some lanes of a walk.

`MixerRows` shows what it is told, and says what is done to it by hand; what that means is the business of whoever has the sliders
(`hands.Hands`).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..analysis.parts import label
from ..mix import LEAD, Sliders
from ..parts import PARTS
from ..parts.pair import LEFT
from ..parts.voices import BACKING, LEAD_VOICE
from .fader import Fader
from .part_colours import COLOURS
from .part_ticks import EVERYBODY, swatch

INSET = 18              # pixels: how far the instruments stand in under the rest, and the lead and the backing voices under the voice
ICON = 12
WHOEVER_LEADS = "Whoever leads"
ABOUT = {LEFT: "The rest without its instruments: what none of them was found to play",
         LEAD_VOICE: "The voice without the backing voices. Two singers of the same weight are both the lead",
         BACKING: "Those who sing behind the lead, as far as the network tells them apart"}
NOBODY_COLOUR = QColor("#9a9aa2")       # of a row whose player changes, while nobody plays there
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


def scrolled(top: QLayout, *below: QWidget) -> QScrollArea:
    """A mixer's column, which scrolls where there is too little room, on the ground of its panel."""
    inside = QWidget()
    column = QVBoxLayout(inside)
    column.setContentsMargins(0, 0, 0, 0)
    column.addLayout(top)
    for widget in below:
        column.addWidget(widget)
    column.addStretch(1)
    scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
    scroll.setWidget(inside)
    for ground in (inside, scroll.viewport()):
        ground.setAutoFillBackground(False)
    return scroll


class Row:
    """The widgets of one part."""

    def __init__(self, title: str, colour: QColor, tip: str, inset: int = 0):
        """`tip`: what the slider does, after "softer to the left, louder to the right"."""
        self.title = title
        self.name, self.icon, self.text = QWidget(), QLabel(), QLabel(title)
        self.icon.setPixmap(swatch(colour).pixmap(ICON, ICON))
        line = QHBoxLayout(self.name)
        line.setContentsMargins(inset, 0, 0, 0)
        line.setSpacing(6)
        line.addWidget(self.icon)
        line.addWidget(self.text, 1)
        self.fader = Fader(colour)
        self.fader.setAccessibleName(title)
        self.fader.setToolTip(f"{title}: softer to the left, louder to the right{tip}, and a double-click goes there.\n"
                              "The bar below shows how loud it is right now")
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


class ChangingRow(Row):
    """A row in which one player follows another. Under its title it says who plays now, and the slider and the square are in their
    colour."""

    def __init__(self, title: str, tip: str):
        super().__init__(title, NOBODY_COLOUR, tip)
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
        self.show_who(None, False)

    def show_who(self, who: str | None, playing: bool = True) -> None:
        """Who plays, or None for nobody. `playing`: whether there is a now at all."""
        colour = NOBODY_COLOUR if who is None else COLOURS[who]
        if colour != self.fader.colour:
            self.icon.setPixmap(swatch(colour).pixmap(ICON, ICON))
            self.fader.show_colour(colour)
        self.now.setText(f"{'nobody' if who is None else label(who).lower()} now" if playing else " ")


class MixerRows(QWidget):
    moved = Signal(str, float)          # a slider, by hand: whose, and the gain
    offClicked = Signal(str, bool)
    aloneClicked = Signal(str, bool)

    def __init__(self, full: str = "as recorded", parent=None):
        """`full`: what a slider at its mark gives."""
        super().__init__(parent)
        self._full = full
        self.names: tuple[str, ...] = ()        # from top to bottom
        self.rows: dict[str, Row] = {}          # made when first needed; those of `names` are seen
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(3)
        self._grid.setColumnStretch(1, 1)
        self.line = QFrame(self, frameShape=QFrame.Shape.HLine)       # under whoever leads, who is one of those below
        self.line.setStyleSheet("color: gray;")
        self.line.hide()

    def show_rows(self, names: Sequence[str], titles: Mapping[str, str] | None = None, changing: Collection[str] = (LEAD,),
                  players: Mapping[str, str] | None = None) -> None:
        """The parts of another song, or the lanes of another walk. `titles`: what they are called, if not as always; `changing`:
        those in which one player follows another; `players`: who plays in each of the others, if it is not called after them."""
        titles = {name: (titles or {}).get(name) or (WHOEVER_LEADS if name == LEAD else label(name)) for name in names}
        as_they_are = [name for name in names if name in self.rows and self.rows[name].title == titles[name]]
        if tuple(names) == self.names and len(as_they_are) == len(names):
            return
        for name in self.names:
            for widget in self.rows[name].widgets:
                self._grid.removeWidget(widget)
                widget.hide()
                if name in names and name not in as_they_are:
                    widget.deleteLater()
        self.names = tuple(names)
        self._grid.removeWidget(self.line)
        self.line.setVisible(LEAD in self.names)
        if LEAD in self.names:                  # (always the first)
            self._grid.addWidget(self.line, 1, 0, 1, -1)
        for i, name in enumerate(self.names):
            i += LEAD in self.names and name != LEAD
            if name not in as_they_are:
                self.rows[name] = self._made(name, titles[name], name in changing, (players or {}).get(name, name))
            for column, widget in enumerate(self.rows[name].widgets):
                self._grid.addWidget(widget, i, column)
                widget.show()

    def _made(self, name: str, title: str, changing: bool, player: str) -> Row:
        tip = f". At the mark it is {self._full}"
        if name == LEAD:
            row = ChangingRow(title, ", on top of their own slider" + tip)
            row.text.setToolTip("Whoever carries the tune, one after the other: the singer, an instrument, or in a solo of theirs "
                                "the bass or the drums")
        elif changing:
            row = ChangingRow(title, ", whoever plays there" + tip)
        else:
            together = {"rest": ", all its instruments together", "voice": ", everybody who sings together"}.get(player, "")
            row = Row(title, COLOURS[player], together + tip, INSET * (player == name and name not in PARTS))
            row.text.setToolTip(ABOUT.get(player, ""))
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

    def show_who(self, who: Mapping[str, str | None], playing: bool = True) -> None:
        """Who plays now in the rows where that changes; nobody in those that are not named."""
        for name in self.names:
            if isinstance(self.rows[name], ChangingRow):
                self.rows[name].show_who(who.get(name), playing)

    def show_levels(self, levels: Mapping[str, float]) -> None:
        """How loud each is now, in dB beside the song's loudness; nothing for those that are not named."""
        for name in self.names:
            self.rows[name].fader.show_level(levels.get(name))

    def panel_size(self) -> QSize:
        """What a panel with these rows asks for, its margins and a scroll bar included."""
        return QSize(max(360, self.sizeHint().width() + 40), 400)
