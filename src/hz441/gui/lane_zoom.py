"""How much of a mixed walk is seen (`part_lanes`, and the rows of wishes above its lanes), and how a hand moves along it.

It is the same hand as in the Timelines: the wheel zooms, with what is under the pointer staying there, and a drag pulls the picture along. Zooming out
stops when all of the walk is in sight; if the walk is to have a length, all of it then stays in sight, also in a wider or narrower panel and in
the next walk, until one zooms in. The three buttons in the corner beside the ruler do the same.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QHBoxLayout, QScrollBar, QToolButton, QWidget

USUAL, MOST = 12.0, 240.0       # pixels a second
STEP = 1.25                     # times closer with each notch of the wheel
PRESS = STEP ** 2               # … and with each press of a button
BUTTON = 17                     # pixels: the width of one
CORNER = 3 * BUTTON + 4         # of all, and the room after them
STILL = 4                       # so far the hand may move before the picture does
SCALE, WHOLE = "walks/lanes_scale", "walks/lanes_whole"


class LaneZoom:
    """How many pixels a second has. What it takes to have all in sight (`fits`) is told by who knows the walk and the panel."""

    def __init__(self):
        saved = QSettings().value(SCALE, USUAL, type=float)
        self.scale = min(saved, MOST) if isinstance(saved, float) and saved > 0 else USUAL
        self.whole = bool(QSettings().value(WHOLE, False, type=bool))       # all of the walk is to be in sight

    def set(self, scale: float, fits: float) -> None:
        """By hand. A walk so short that it would fit when it is closer than usual can be seen as small as usual."""
        self.scale = min(max(scale, min(fits, USUAL, self.scale)), MOST)
        self.whole = self.is_whole(fits)
        QSettings().setValue(SCALE, self.scale)
        QSettings().setValue(WHOLE, self.whole)

    def fit(self, fits: float) -> None:
        self.scale = min(fits, MOST)

    def is_whole(self, fits: float) -> bool:
        """Whether all is in sight, and no smaller than it need be."""
        return abs(self.scale / min(fits, MOST) - 1) < 1e-6


class Pull:
    """The hand that pulls the picture along. It goes by the screen."""

    def __init__(self, bar: QScrollBar):
        self.bar = bar
        self._from: tuple[float, int] | None = None         # where it took the picture, and where that was then
        self.moved = False

    @property
    def held(self) -> bool:
        return self._from is not None

    def take(self, x: float) -> None:
        self._from, self.moved = (x, self.bar.value()), False

    def to(self, x: float) -> None:
        if self._from is not None:
            self.moved = self.moved or abs(x - self._from[0]) > STILL
            if self.moved:
                self.bar.setValue(round(self._from[1] - (x - self._from[0])))

    def leave(self) -> bool:
        """Lets go; whether the picture had been held, and not moved: a click."""
        click, self._from, self.moved = self.held and not self.moved, None, False
        return click


class ZoomButtons(QWidget):
    """Less close, closer, and all of it, in the corner over the lanes' names."""

    def __init__(self, view, parent=None):
        """`view`: the lanes (`part_lanes.LanesView`)."""
        super().__init__(parent)
        self.view = view
        self.out = self._button("−", "More of the walk in sight. The wheel does it too", lambda: view.zoom_by(1 / PRESS), repeat=True)
        self.closer = self._button("+", "Closer. The wheel does it too, where the pointer is", lambda: view.zoom_by(PRESS), repeat=True)
        self.all = self._button("↔", "All of the walk in sight. So does a double-click on the ruler", view.show_whole)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        for button in (self.out, self.closer, self.all):
            row.addWidget(button)
        self.setFixedWidth(3 * BUTTON)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        view.moved.connect(self._show)
        self._show()

    def _button(self, text: str, tip: str, does, repeat: bool = False) -> QToolButton:
        button = QToolButton(self)
        button.setText(text)
        button.setToolTip(tip)
        button.setAutoRaise(True)
        button.setAutoRepeat(repeat)
        button.setFixedWidth(BUTTON)
        button.clicked.connect(lambda: does())
        return button

    def _show(self) -> None:
        """What would do nothing is grey."""
        zoom, fits = self.view.zoom, self.view.fits
        self.out.setEnabled(zoom.scale > min(fits, USUAL) * (1 + 1e-6))
        self.closer.setEnabled(zoom.scale < MOST)
        self.all.setEnabled(not zoom.is_whole(fits))
