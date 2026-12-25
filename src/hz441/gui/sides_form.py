"""Who is on each side of a song's question and answer: a button that opens a form with a row for each part, which goes above the line,
below it, or stays out. What is chosen is shown at once; *Auto* goes back to what the program proposes."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QRadioButton, QToolButton, QVBoxLayout

from ..analysis.parts import label
from ..analysis.turns import Sides
from .controls import open_under
from .part_colours import COLOURS

PLACES = {"above": "Above", "below": "Below", "out": "Out"}
TIPS = {"above": "{} goes above the line", "below": "{} goes below the line", "out": "{} is left out"}
SWATCH = 10             # pixels


class SidesForm(QFrame):
    changed = Signal(object)        # `Sides` chosen by hand, or None: as proposed

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.rows: dict[str, dict[str, QRadioButton]] = {}         # part → place → its button
        self._table: QFrame | None = None
        self.said = QLabel()
        self.said.setWordWrap(True)
        self.auto = QPushButton("Auto")
        self.auto.setToolTip("The sides that the program proposes: those that take turns most")
        self.auto.clicked.connect(lambda: self.changed.emit(None))
        foot = QHBoxLayout()
        foot.addWidget(self.said, 1)
        foot.addWidget(self.auto)
        self._layout = QVBoxLayout(self)
        self._layout.addLayout(foot)

    def show_sides(self, names: Sequence[str], sides: Sides | None, by_hand: bool, said: str = "") -> None:
        """The parts that can be on a side, from the top down, and where each is; `said`: how much they take turns."""
        if list(names) != list(self.rows):
            self._make_rows(names)
        sides = sides or Sides()
        for name, buttons in self.rows.items():
            buttons["above" if name in sides.above else "below" if name in sides.below else "out"].setChecked(True)
        self.auto.setEnabled(by_hand)
        self.said.setText(said)

    def sides(self) -> Sides:
        """As the buttons are."""
        return Sides.of(*([name for name, buttons in self.rows.items() if buttons[place].isChecked()] for place in ("above", "below")))

    def _make_rows(self, names: Sequence[str]) -> None:
        if self._table is not None:
            self._layout.removeWidget(self._table)
            self._table.hide()
            self._table.deleteLater()
        self._table = QFrame()
        grid = QGridLayout(self._table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        self.rows = {}
        for row, name in enumerate(names):
            patch = QLabel()
            patch.setFixedSize(SWATCH, SWATCH)
            patch.setStyleSheet(f"background: {COLOURS[name].name()}; border-radius: 2px;")
            grid.addWidget(patch, row, 0)
            grid.addWidget(QLabel(label(name)), row, 1)
            group = QButtonGroup(self._table)
            self.rows[name] = {}
            for column, (place, text) in enumerate(PLACES.items(), 2):
                button = self.rows[name][place] = QRadioButton(text)
                button.setToolTip(TIPS[place].format(label(name)))
                button.clicked.connect(lambda _on: self.changed.emit(self.sides()))
                group.addButton(button)
                grid.addWidget(button, row, column)
        self._layout.insertWidget(0, self._table)
        self._table.show()


class SidesButton(QToolButton):
    """The button, with its form."""

    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText("Sides… ▾")
        self.setToolTip("Question and answer: who is above the line and who below it. The program proposes the two sides that take turns "
                        "most; what you choose is kept for the song until the program is closed")
        self.form = SidesForm(self)
        self.form.changed.connect(self.changed)
        self.clicked.connect(self.open)

    def open(self) -> None:
        open_under(self.form, self)
