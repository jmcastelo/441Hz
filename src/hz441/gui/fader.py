"""A mixer's slider: how loud one part is, from off to 6 dB above full, with a bar under it that shows how loud it is right now.

The values go from 0 to `TOP`, `FULL` is as recorded, and the gain is their cube: as on a mixing desk, most of the way is for the
loud end, where the ear tells small steps apart. The mark at full holds the knob a little, as off does, and a double-click goes
there.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QSizePolicy, QSlider

from ..mix import HIGHEST

FULL = 100                                      # the value at which a part is as recorded
TOP = round(FULL * HIGHEST ** (1 / 3))          # … and as loud as it can be
HOLD = 2                # so near to the mark, or to off, the knob goes to it
KNOB = 6.5              # pixels: its radius
LOUDNESS = (-36.0, 12.0)        # dB beside the song's own loudness: from an empty bar to a full one
PALE = 0.35             # how much of its colour is left to a slider that does nothing now


def to_gain(value: int) -> float:
    return min(HIGHEST, (value / FULL) ** 3)


def to_value(gain: float) -> int:
    return min(TOP, round(FULL * max(0.0, gain) ** (1 / 3)))


class Fader(QSlider):
    moved = Signal(float)       # the gain, by hand

    def __init__(self, colour: QColor, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.colour, self.pale, self._share = QColor(colour), False, 0.0
        self._grip = 0.0        # from the knob to where it was taken
        self.setRange(0, TOP)
        self.setValue(FULL)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.valueChanged.connect(lambda value: self.moved.emit(to_gain(value)))

    @property
    def gain(self) -> float:
        return to_gain(self.value())

    def show_gain(self, gain: float, pale: bool) -> None:
        """Set by the program: nobody is told."""
        with QSignalBlocker(self):
            self.setValue(to_value(gain))
        self.pale = pale
        self.update()

    def show_colour(self, colour: QColor) -> None:
        if colour != self.colour:
            self.colour = QColor(colour)
            self.update()

    def show_level(self, db: float | None) -> None:
        """How loud it is now, in dB beside the song's loudness; None for nothing."""
        low, high = LOUDNESS
        share = 0.0 if db is None else min(1.0, max(0.0, (db - low) / (high - low)))
        if abs(share - self._share) * self._room() >= 0.5 or (share == 0) != (self._share == 0):
            self._share = share
            self.update()

    @property
    def level(self) -> float:
        """The share of the bar that is filled."""
        return self._share

    # --- places ----------------------------------------------------------------------------

    def _room(self) -> float:
        return max(1.0, self.width() - 2 * KNOB - 2)

    def x_of(self, value: float) -> float:
        return KNOB + 1 + self._room() * value / TOP

    def _go(self, x: float) -> None:
        value = round((x - KNOB - 1) / self._room() * TOP)
        self.setValue(next((held for held in (0, FULL) if abs(value - held) <= HOLD), value))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(150, 26)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(60, 26)

    # --- hands -----------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        """The knob is taken where it is; anywhere else, it goes there."""
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        x, knob = event.position().x(), self.x_of(self.value())
        self._grip = x - knob if abs(x - knob) <= KNOB + 2 else 0.0
        self.setSliderDown(True)
        if not self._grip:
            self._go(x)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.isSliderDown():
            self._go(event.position().x() - self._grip)

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        self.setSliderDown(False)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(FULL)

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Only once it has been clicked: else the wheel scrolls the panel."""
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    # --- painting --------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink, colour = self.palette().color(QPalette.ColorRole.WindowText), QColor(self.colour)
        groove, mark = QColor(ink), QColor(ink)
        groove.setAlphaF(0.2)
        mark.setAlphaF(0.6)
        left, right, x, y = self.x_of(0), self.x_of(TOP), self.x_of(self.value()), self.height() / 2 - 2
        p.setPen(QPen(mark, 1))
        full = round(self.x_of(FULL)) + 0.5
        p.drawLine(QPointF(full, y - 9), QPointF(full, y - 5))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(groove)
        p.drawRoundedRect(QRectF(left, y - 2, right - left, 4), 2, 2)
        bar = self.height() - 5
        groove.setAlphaF(0.1)
        p.fillRect(QRectF(left, bar, right - left, 3), groove)
        colour.setAlphaF(0.8)
        p.fillRect(QRectF(left, bar, (right - left) * self._share, 3), colour)
        colour.setAlphaF(PALE if self.pale else 1.0)
        p.setBrush(colour)
        p.drawRoundedRect(QRectF(left, y - 2, x - left, 4), 2, 2)
        p.setBrush(self.palette().color(QPalette.ColorRole.Window))
        rim = self.palette().color(QPalette.ColorRole.Highlight) if self.hasFocus() else QColor("#202024")
        p.setPen(QPen(rim, 2 if self.hasFocus() else 1))
        p.drawEllipse(QPointF(x, y), KNOB, KNOB)        # (over the groove, which a pale knob would let through)
        p.setBrush(QColor(240, 240, 244, 110 if self.pale else 255))
        p.drawEllipse(QPointF(x, y), KNOB, KNOB)
