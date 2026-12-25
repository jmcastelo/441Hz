"""The controls of the pictures side by side: which pictures (`PictureChooser`), and how they are laid (`SideOptions`)."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QLabel, QToolButton, QVBoxLayout, QWidget

from .controls import choice, edited, number, open_under, tick
from .flow_layout import FlowLayout, pair

FIRST = ("lead", "wheel", "tapestry")       # the pictures ticked before anybody chooses
WAYS = {"across": "Across", "down": "Down"}
FIT, SMALLEST, LARGEST, STEP = 180, 200, 900, 20        # the size of a picture: the lowest value of the control stands for "Fit"


class PictureChooser(QToolButton):
    """A button that opens a form with a box for each of `pictures` ({key: (name, tip)}). At least one stays ticked. The choice is
    kept in the setting `key`."""

    changed = Signal()

    def __init__(self, pictures: Mapping[str, tuple[str, str]], key: str = "side/pictures", parent=None):
        super().__init__(parent)
        self._key = key
        self.setText("Pictures… ▾")
        self.setToolTip("Tick the pictures to show of each song")
        self.form = QFrame(self, Qt.WindowType.Popup)
        self.form.setFrameShape(QFrame.Shape.StyledPanel)
        column = QVBoxLayout(self.form)
        self.boxes: dict[str, QCheckBox] = {}
        for name, (label, tip) in pictures.items():
            box = self.boxes[name] = tick(label, tip)
            box.clicked.connect(self._clicked)
            column.addWidget(box)
        saved = QSettings().value(key)
        chosen = [name for name in self.boxes if name in str(saved).split(",")] if saved is not None else []
        self._chosen: tuple[str, ...] = ()
        self._tick(chosen or [name for name in self.boxes if name in FIRST])
        self.clicked.connect(self.open)

    def chosen(self) -> tuple[str, ...]:
        """The keys of the pictures ticked, in their order."""
        return self._chosen

    def choose(self, names) -> None:
        """Tick these; none at all is no choice, and changes nothing."""
        old = self._chosen
        self._tick([name for name in self.boxes if name in names] or old)
        if self._chosen != old:
            QSettings().setValue(self._key, ",".join(self._chosen))
            self.changed.emit()

    def open(self) -> None:
        open_under(self.form, self)

    def _tick(self, names) -> None:
        self._chosen = tuple(names)
        for name, box in self.boxes.items():
            box.setChecked(name in names)

    def _clicked(self) -> None:
        self.choose([name for name, box in self.boxes.items() if box.isChecked()])


class SideOptions(QWidget):
    """The row over the grid: the pictures, which way the songs go, the size of a picture, and how many songs there are."""

    changed = Signal()              # other pictures, or the other way round
    sideChanged = Signal(int)       # the side of a picture in pixels, 0 to fit

    def __init__(self, pictures: Mapping[str, tuple[str, str]], parent=None):
        super().__init__(parent)
        self.pictures = PictureChooser(pictures)
        self.way = choice(WAYS, "Across: a column for each song, a row for each picture. Down: the other way round, better for two "
                          "songs in many pictures", "side/songs")
        self.size_box = number(FIT, LARGEST, "The size of each picture. Fit: as large as the panel lets everything be seen, but not "
                               f"under {SMALLEST} pixels: from there on it scrolls", STEP, " px", "Fit", key="side/size")
        self.count = QLabel()
        self.count.setToolTip("The songs checked in Songs, in the order in which they were checked")
        self.count.setMinimumHeight(self.way.sizeHint().height())       # (in line with the others)
        row = FlowLayout(self)
        row.setContentsMargins(4, 4, 4, 4)
        for w in (self.pictures, pair("Songs:", self.way), pair("Size:", self.size_box), self.count):
            row.addWidget(w)
        self.pictures.changed.connect(self.changed)
        edited(self.way).connect(lambda _i: self.changed.emit())
        edited(self.size_box).connect(lambda _v: self.sideChanged.emit(self.side()))

    def across(self) -> bool:
        """The songs go from left to right."""
        return self.way.currentData() == "across"

    def side(self) -> int:
        """The side of a picture in pixels; 0: as fits."""
        value = self.size_box.value()
        return 0 if value == FIT else value

    def tell_songs(self, shown: int, checked: int) -> None:
        many = "song" if checked == 1 else "songs"
        self.count.setText(f"{checked} checked {many}" if shown == checked else f"{shown} of {checked} checked {many}")
