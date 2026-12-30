"""The card of a mark in the strip of wishes (`wish_rows`): everything about it, to be typed or chosen.

From when on, as a time or as a share of the walk; the value, with controls of its own for a key, a number, how busy and who plays; whether
it glides to the next mark, where there is one; whether the walk is free from there on, which takes the value away. Every change is
done at once, so that one sees it in the strip while the card is open.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit, QPushButton, QRadioButton, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)

from ..analysis.parts import label
from ..parts.instruments import INSTRUMENTS
from ..parts_walk import SOURCES
from ..wish_words import KEYS, STEPS, clock, moment, row_name, step_name, value_name
from ..wishes import GLIDES, LIMITS, Mark, Row
from .controls import choice, choose, number, tick

USUAL = {"key": 0, "tempo": 100.0, "loudness": 0.0, "busy": 0.5}        # what a mark that was free asks for first


class KeyEditor(QWidget):
    """A key by its name, or by how far it is from the one before."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.named, self.stepped = QRadioButton("the key"), QRadioButton()
        self.stepped.setToolTip("So far from the key of the mark before, or, if that asks for none, from the one in which the walk is then")
        self.keys = choice(enumerate(KEYS), "A major key and the minor key that has the same notes")
        self.steps = choice({step: f"{name} from the one before" for step, name in STEPS.items()},
                            "From near to far: a fifth away, six of the seven notes are the same; a tritone away, two")
        both = QButtonGroup(self)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        for line, (button, box) in enumerate(((self.named, self.keys), (self.stepped, self.steps))):
            both.addButton(button)
            grid.addWidget(button, line, 0)
            grid.addWidget(box, line, 1, Qt.AlignmentFlag.AlignLeft)
            box.currentIndexChanged.connect(lambda _i, button=button: self._chosen(button))
        both.buttonClicked.connect(lambda _b: self.changed.emit())

    def _chosen(self, button: QRadioButton) -> None:
        """Who chooses from a list means it."""
        button.setChecked(True)
        self.changed.emit()

    def show_mark(self, mark: Mark, key: int | None) -> None:
        """`key`: the one that a step leads to, if it is known."""
        value = int(float(mark.value or 0))
        with QSignalBlocker(self.keys), QSignalBlocker(self.steps):
            choose(self.keys, value if not mark.step else key or 0)
            choose(self.steps, next((step for step in STEPS if step_name(step) == step_name(value)), 7) if mark.step else 7)
        (self.stepped if mark.step else self.named).setChecked(True)

    def read(self) -> dict:
        step = self.stepped.isChecked()
        return {"value": (self.steps if step else self.keys).currentData(), "step": step}


class NumberEditor(QWidget):
    """Beats a minute, or decibels."""
    changed = Signal()

    def __init__(self, what: str, suffix: str, tip: str, parent=None):
        super().__init__(parent)
        low, high = LIMITS[what]
        self.box: QSpinBox = number(int(low), int(high), tip, suffix=suffix)
        self.box.setKeyboardTracking(False)
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.box)
        line.addStretch(1)
        self.box.valueChanged.connect(lambda _v: self.changed.emit())

    def show_mark(self, mark: Mark, _key: int | None) -> None:
        with QSignalBlocker(self.box):
            self.box.setValue(round(float(mark.value or 0)))

    def read(self) -> dict:
        return {"value": float(self.box.value())}


class BusyEditor(QWidget):
    """From calm to busy."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setPageStep(10)
        self.slider.setFixedWidth(140)
        self.slider.setToolTip("Among the places of the walk's songs: at the left end those where this part has the fewest notes, at the right end "
                               "those with the most")
        self.words = QLabel()
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        for widget in (QLabel("calm"), self.slider, QLabel("busy"), self.words):
            line.addWidget(widget)
        line.addStretch(1)
        self.slider.valueChanged.connect(self._moved)

    def _moved(self, value: int) -> None:
        self._tell(value)
        self.changed.emit()

    def _tell(self, value: int) -> None:
        self.words.setText(f"({value} %)")

    def show_mark(self, mark: Mark, _key: int | None) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(100 * float(mark.value or 0)))
        self._tell(self.slider.value())

    def read(self) -> dict:
        return {"value": self.slider.value() / 100}


class WhoEditor(QWidget):
    """Who may play in a lane: its own part, instruments that the walk's songs have, or nobody."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lane = "voice"
        self.ticks = {name: tick(label(name)) for name in dict.fromkeys(name for names in SOURCES.values() for name in names)}
        self.nobody = tick("Nobody", "The lane rests")
        self.along = tick("It brings the harmony of its own song", "Where the instrument leads, the harmony of its song comes with it, as that is what it was played to")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(2)
        for box in self.ticks.values():
            box.setParent(self)
            box.toggled.connect(self._ticked)
        for box in (self.nobody, self.along):
            box.setParent(self)
        self.nobody.toggled.connect(self._rests)
        self.along.toggled.connect(lambda _on: self.changed.emit())

    def lay(self, lane: str, songs: Mapping[str, int], mark: Mark) -> None:
        """The ticks of a lane: whom some song of the walk has (`songs`: how many), and whom the mark names already."""
        self.lane = lane
        named = str(mark.value or "").split(",")
        there = [name for name in SOURCES[lane] if name not in INSTRUMENTS or songs.get(name, 0) or name in named]
        for box in (*self.ticks.values(), self.nobody, self.along):
            self.grid.removeWidget(box)
            box.hide()
        boxes = [*(self.ticks[name] for name in there), self.nobody]
        for i, box in enumerate(boxes):
            self.grid.addWidget(box, i // 2, i % 2)
            box.show()
        for name in there:
            n = songs.get(name, 0)
            self.ticks[name].setToolTip(f"{n} of the walk's songs {'has' if n == 1 else 'have'} it" if name in INSTRUMENTS else "")
        self.grid.addWidget(self.along, len(boxes) // 2 + 1, 0, 1, 2)

    def show_mark(self, mark: Mark, _key: int | None) -> None:
        named = str(mark.value or "").split(",")
        for name, box in self.ticks.items():
            with QSignalBlocker(box):
                box.setChecked(name in named)
        with QSignalBlocker(self.nobody), QSignalBlocker(self.along):
            self.nobody.setChecked(not mark.value)
            self.along.setChecked(mark.along)
        self._apply()

    def _ticked(self, _on: bool) -> None:
        """Somebody plays, or the last one was taken away: nobody."""
        with QSignalBlocker(self.nobody):
            self.nobody.setChecked(not self._names())
        self._apply()
        self.changed.emit()

    def _rests(self, on: bool) -> None:
        """Nobody plays; if that is taken away, the lane's own part."""
        for name, box in self.ticks.items():
            with QSignalBlocker(box):
                box.setChecked(not on and name == self.lane)
        self._apply()
        self.changed.emit()

    def _names(self) -> list[str]:
        return [name for name in SOURCES[self.lane] if self.ticks[name].isChecked()]

    def _apply(self) -> None:
        """Only an instrument that plays the tune brings something along."""
        self.along.setVisible(self._can_bring())

    def _can_bring(self) -> bool:
        return self.lane == "voice" and any(name in INSTRUMENTS for name in self._names())

    def read(self) -> dict:
        return {"value": ",".join(self._names()), "along": self.along.isChecked() and self._can_bring()}


class WishCard(QFrame):
    edited = Signal(object)         # the mark, by hand
    removed = Signal()
    closed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.row, self.k, self.length = Row("tempo", (Mark(0.0, 100.0),)), 0, None
        self.heading = QLabel()
        self.time = QLineEdit()
        self.time.setFixedWidth(self.fontMetrics().horizontalAdvance("00:00.0") + 16)
        self.time.setToolTip("Minutes and seconds, or seconds alone")
        self.share = number(0, 100, "The share of the walk that comes before; a walk of another length keeps it", suffix=" %")
        self.share.setKeyboardTracking(False)
        self.alternative = QLabel("or")
        self.editors: dict[str, KeyEditor | NumberEditor | BusyEditor | WhoEditor] = {
            "key": KeyEditor(),
            "tempo": NumberEditor("tempo", " beats a minute", "How fast the walk is from here on"),
            "loudness": NumberEditor("loudness", " dB", "Beside what is usual: 0 is as usual, −10 about half as loud"),
            "busy": BusyEditor(), "who": WhoEditor()}
        self.glide = tick("Glide to the next mark", "From here on it goes evenly to the value of the next mark, and is there when that comes")
        self.free = tick("Free from here", "The walk does as it likes again")
        self.remove = QPushButton("Remove")
        self.remove.setToolTip("Take this mark away: the one before holds on")
        when = QHBoxLayout()
        for widget in (QLabel("From"), self.time, self.alternative, self.share, QLabel("on")):
            when.addWidget(widget)
        when.addStretch(1)
        column = QVBoxLayout(self)
        column.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)       # (as large as what it shows)
        column.addWidget(self.heading)
        column.addLayout(when)
        for widget in (*self.editors.values(), self.glide, self.free):
            column.addWidget(widget)
        column.addWidget(self.remove, alignment=Qt.AlignmentFlag.AlignLeft)
        self.time.editingFinished.connect(self._typed)
        self.share.valueChanged.connect(lambda v: self._move(v / 100 * (self.length or 0.0)))
        for editor in self.editors.values():
            editor.changed.connect(self._edit)
        self.glide.toggled.connect(lambda _on: self._edit())
        self.free.toggled.connect(lambda _on: self._edit())
        self.remove.clicked.connect(self._remove)

    @property
    def mark(self) -> Mark:
        return self.row.marks[self.k]

    @property
    def editor(self):
        return self.editors[self.row.what]

    def open(self, row: Row, k: int, at: QPoint, length: float | None, lanes: Mapping[str, str], songs: Mapping[str, int], key: int | None = None) -> None:
        """The card of mark k beside a place on the screen. `lanes`: what the lanes are called, `songs`: how many songs of the walk have each
        instrument, `key`: the one a mark's step leads to."""
        self.row, self.k, self.length = row, k, length
        self.heading.setText(f"<b>{row_name(row.what, row.lane, lanes)}</b>")
        who = self.editors["who"]
        if row.what == "who" and isinstance(who, WhoEditor):
            who.lay(row.lane, songs, self.mark)
        shown = self.mark if self.mark.value is not None else dataclasses.replace(self.mark, value=USUAL.get(row.what, row.lane), step=False)
        self.editor.show_mark(shown, key)
        for widget in (self.alternative, self.share):
            widget.setVisible(bool(length))
        self._refresh()
        self._place(at)
        self.show()
        self._place(at)                 # (its size is only known for sure once it is seen)

    def _place(self, at: QPoint) -> None:
        self.adjustSize()
        room = (self.parentWidget() or self).screen().availableGeometry()
        self.move(max(room.left(), min(at.x() + 8, room.right() - self.width())),
                  at.y() + 12 if at.y() + 12 + self.height() < room.bottom() else max(room.top(), at.y() - 12 - self.height()))

    def _refresh(self) -> None:
        """When it is, and only the controls that have something to do."""
        mark, row = self.mark, self.row
        self.time.setText(clock(mark.at + 0.5))
        with QSignalBlocker(self.share), QSignalBlocker(self.glide), QSignalBlocker(self.free):
            self.share.setValue(round(100 * mark.at / self.length) if self.length else 0)
            self.glide.setChecked(mark.glide)
            self.free.setChecked(mark.value is None)
        for what, editor in self.editors.items():
            editor.setVisible(what == row.what and mark.value is not None)
        self.glide.setVisible(row.what in GLIDES and mark.value is not None and self.k + 1 < len(row.marks) and row.marks[self.k + 1].value is not None)
        if self.glide.isVisibleTo(self):
            self.glide.setToolTip(f"From here on it goes evenly to {value_name(row.what, row.marks[self.k + 1].value)}, and is there at "
                                  f"{clock(row.marks[self.k + 1].at + 0.5)}")

    def _typed(self) -> None:
        t = moment(self.time.text())
        if t is not None and clock(t + 0.5) != clock(self.mark.at + 0.5):
            self._move(t)
        else:
            self._refresh()

    def _move(self, t: float) -> None:
        low, high = self.row.room(self.k - 1, self.k + 1, self.length)
        self._say(dataclasses.replace(self.mark, at=min(max(t, low), high)))

    def _edit(self) -> None:
        if self.free.isChecked():
            self._say(Mark(self.mark.at))
        else:
            values = {"step": False, "along": False} | self.editor.read()
            self._say(dataclasses.replace(self.mark, glide=self.glide.isChecked() and self.row.what in GLIDES, **values))

    def _say(self, mark: Mark) -> None:
        if mark != self.mark:
            self.row = self.row.replaced(self.k, mark)
            self.edited.emit(mark)
        self._refresh()

    def _remove(self) -> None:
        self.removed.emit()
        self.hide()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self.closed.emit()
