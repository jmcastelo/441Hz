"""The card of a mark in the strip of wishes (`wish_rows`): everything about it, to be typed or chosen.

From when on, as a time or as a share of the walk; the value, with controls of its own for a section, a key, chords (`chords_editor`), a number, how
busy and who plays; how many songs of the walk can do that; whether it glides to the next mark, where there is one; whether it holds here only, where its section comes more than once; whether
the walk is free from there on, which takes the value away. Every change is done at once, so that one sees it in the strip while the card
is open.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit, QPushButton, QRadioButton, QSlider,
                               QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..analysis.parts import label
from ..parts.instruments import INSTRUMENTS
from ..lanes import FOUR
from ..sections import sections
from ..wish_marks import Place, letters
from ..who_can import Span
from ..wish_words import KEYS, MORE, STEPS, clock, comes_back, listed, moment, row_name, songs_named, step_name, value_name
from ..wishes import GLIDES, LETTERS, LIMITS, Mark, Row, Wishes
from .chords_editor import ChordsEditor
from .controls import choice, choose, number, tick
from .wish_paint import letter_colour
from .wish_rows import FIRST_CHORDS

TIMES = {2: "twice"}
A_LINE = 8                  # letters of sections side by side
USUAL = {"key": 0, "chords": FIRST_CHORDS, "tempo": 100.0, "loudness": 0.0, "busy": 0.5}        # what a mark that was free asks for first


class SectionEditor(QWidget):
    """Which section it is: one that is there elsewhere too, so that it comes back, or one of its own."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.buttons, self._one = {letter: QToolButton() for letter in LETTERS}, QButtonGroup(self)
        self.words = QLabel()
        self.grid = QGridLayout()
        self.grid.setSpacing(4)
        self.grid.setColumnStretch(A_LINE, 1)
        for letter, button in self.buttons.items():
            patch = QPixmap(12, 12)
            patch.fill(letter_colour(letter))
            button.setIcon(QIcon(patch))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setCheckable(True)
            button.setParent(self)
            self._one.addButton(button)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self.grid)
        column.addWidget(self.words)
        self._one.buttonClicked.connect(lambda _button: self.changed.emit())

    def lay(self, place: Place) -> None:
        """The letters that it can have."""
        others, new = letters(place.wishes, place.k)
        own = place.mark.value if place.mark.value is not None and place.mark.value not in others else new
        there = [letter for letter in LETTERS if letter in others or letter == own]
        for letter, button in self.buttons.items():
            button.setText(letter if letter in others else f"{letter} (new)")
            button.setToolTip("" if letter in others else "A section that is not there yet")
            self.grid.removeWidget(button)
            button.setVisible(letter in there)
            if letter in there:
                self.grid.addWidget(button, *divmod(there.index(letter), A_LINE))
        self.tell(place)

    def tell(self, place: Place) -> None:
        """What that means."""
        found = sections(place.wishes)
        here = next((one for one in found if one.mark == place.k), None)
        again = [clock(one.start + 0.5) for one in found if here is not None and one.first == here]
        self.words.setText("" if here is None else comes_back(here, place.wishes.back) or (
            f"It comes back at {listed(again)}" if again else "It comes once"))

    def show_mark(self, mark: Mark, _key: int | None) -> None:
        self.buttons[str(mark.value)].setChecked(True)

    def read(self) -> dict:
        return {"value": next(letter for letter, button in self.buttons.items() if button.isChecked())}


class KeyEditor(QWidget):
    """A key by its name, or by how far it is from the one before."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.named, self.stepped = QRadioButton("the key"), QRadioButton()
        self.stepped.setToolTip("So far from the key of the mark before, or, if that asks for none, from the one in which the walk is then")
        self.keys = choice(enumerate(KEYS), "A major key and the minor key that has the same notes. First the one that holds before this mark, then the others "
                           "from near to far, where songs that change their key go more often than further away")
        self.keys.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._before: int | None = None         # the key before this mark, if it is known,
        self._songs: tuple[int, ...] = ()       # and how many songs can play in each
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

    def advise(self, before: int | None, songs: Sequence[int]) -> None:
        """`before`: the key that this one follows; `songs`: how many can play here in each key; nothing if that is not known."""
        if (before, tuple(songs)) == (self._before, self._songs):
            return
        self._before, self._songs = before, tuple(songs)
        now, keys = self.keys.currentData(), range(12) if before is None else [before, *((before + step) % 12 for step in STEPS)]
        with QSignalBlocker(self.keys):
            self.keys.clear()
            for key in keys:
                said = [KEYS[key], "" if before is None else "as before" if key == before else step_name(key - before), songs_named(self._songs[key]) if self._songs else ""]
                self.keys.addItem(" – ".join(filter(None, said)), key)
            choose(self.keys, now)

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
        self.ticks = {name: tick(label(name)) for name in dict.fromkeys(name for lane in FOUR.values() for name in lane.sources)}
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
        there = [name for name in FOUR[lane].sources if name not in INSTRUMENTS or songs.get(name, 0) or name in named]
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
                box.setChecked(not on and name == FOUR[self.lane].part)
        self._apply()
        self.changed.emit()

    def _names(self) -> list[str]:
        return [name for name in FOUR[self.lane].sources if self.ticks[name].isChecked()]

    def _apply(self) -> None:
        """Only an instrument that plays the tune brings something along."""
        self.along.setVisible(self._can_bring())

    def _can_bring(self) -> bool:
        return self.lane == "voice" and any(name in INSTRUMENTS for name in self._names())

    def read(self) -> dict:
        return {"value": ",".join(self._names()), "along": self.along.isChecked() and self._can_bring()}


class WishCard(QFrame):
    edited = Signal(object)         # the mark's `Place`, by hand
    removed = Signal()
    closed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.place, self.new = Place(Wishes((Row("tempo", (Mark(0.0, 100.0),)),)), "tempo", "", 0), False
        self.heading = QLabel()
        self.time = QLineEdit()
        self.time.setFixedWidth(self.fontMetrics().horizontalAdvance("00:00.0") + 16)
        self.time.setToolTip("Minutes and seconds, or seconds alone")
        self.share = number(0, 100, suffix=" %")
        self.share.setKeyboardTracking(False)
        self.alternative = QLabel("or")
        self.sections, self.key, self.chords, self.who = SectionEditor(), KeyEditor(), ChordsEditor(), WhoEditor()
        self.editors: dict[str, SectionEditor | KeyEditor | ChordsEditor | NumberEditor | BusyEditor | WhoEditor] = {
            "section": self.sections, "key": self.key, "chords": self.chords,
            "tempo": NumberEditor("tempo", " beats a minute", "How fast the walk is from here on"),
            "loudness": NumberEditor("loudness", " dB", "Beside what is usual: 0 is as usual, −10 about half as loud"),
            "busy": BusyEditor(), "who": self.who}
        self.can = QLabel()                     # how many songs can do that
        self.can.setWordWrap(True)
        self.can.setStyleSheet("color: gray;")
        self.can.setToolTip(MORE)
        self.glide = tick("Glide to the next mark", "From here on it goes evenly to the value of the next mark, and is there when that comes")
        self.here = tick("Here only")
        self.free = tick("")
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
        for widget in (*self.editors.values(), self.can, self.glide, self.here, self.free):
            column.addWidget(widget)
        column.addWidget(self.remove, alignment=Qt.AlignmentFlag.AlignLeft)
        self.time.editingFinished.connect(self._typed)
        self.share.valueChanged.connect(lambda v: self._move(v / 100 * (self.place.wishes.length or 0.0)))
        for editor in self.editors.values():
            editor.changed.connect(self._edit)
        self.glide.toggled.connect(lambda _on: self._edit())
        self.here.toggled.connect(lambda on: self._say(self.place.alone(on, self.new)))
        self.free.toggled.connect(lambda _on: self._edit())
        self.remove.clicked.connect(self._remove)

    @property
    def editor(self):
        return self.editors[self.place.what]

    def open(self, place: Place, at: QPoint, new: bool, lanes: Mapping[str, str], songs: Mapping[str, int], key: int | None = None) -> None:
        """The card of a mark beside a place on the screen. `new`: it was put just now, `lanes`: what the lanes are called, `songs`: how many
        songs of the walk have each instrument, `key`: the one a mark's step leads to, or in which its chords sound."""
        self.place, self.new, mark, others = place, new, place.mark, place.others
        named = f"<b>{'Section' if place.what == 'section' else row_name(place.what, place.lane, lanes)}</b>"
        self.heading.setText(f"{named} in {others[0].letter}, which comes {TIMES.get(len(others) + 1, f'{len(others) + 1} times')}" if others else named)
        usual = USUAL.get(place.what, place.lane)
        if place.what == "who":
            self.who.lay(place.lane, songs, mark)
        elif place.what == "section":
            self.sections.lay(place)
            usual = letters(place.wishes, place.k)[1] or LETTERS[0]
        self.editor.show_mark(mark if mark.value is not None else dataclasses.replace(mark, value=usual, step=False), key)
        self.here.setToolTip(f"Not each time that {others[0].letter} comes" if others else "")
        self.free.setText("No section from here" if place.what == "section" else "Free from here")
        self.free.setToolTip("Until the next one begins" if place.what == "section" else "The walk does as it likes again")
        self.share.setToolTip("The share of the walk that comes before; a walk of another length " + (
            "has the mark at the same moment, as it goes with the song that plays a part itself" if place.wishes.keeps else "keeps it"))
        for widget in (self.alternative, self.share):
            widget.setVisible(bool(place.wishes.length))
        self._refresh()
        self._place(at)
        self.show()
        self._place(at)                 # (its size is only known for sure once it is seen)

    def advise(self, words: str, span: Span | None, before: int | None) -> None:
        """What is known of the songs for this mark, and how to say it. `before`: of a key, the one that it follows."""
        self.can.setText(words)
        self.can.setVisible(bool(self.can.text()))
        if self.place.what == "key":
            self.key.advise(before, () if span is None or span.over is None else [int(n) for n in span.over])

    def _place(self, at: QPoint) -> None:
        self.adjustSize()
        room = (self.parentWidget() or self).screen().availableGeometry()
        self.move(max(room.left(), min(at.x() + 8, room.right() - self.width())),
                  at.y() + 12 if at.y() + 12 + self.height() < room.bottom() else max(room.top(), at.y() - 12 - self.height()))

    def _refresh(self) -> None:
        """When it is, and only the controls that have something to do."""
        mark, row, at, length = self.place.mark, self.place.row, self.place.at, self.place.wishes.length
        self.time.setText(clock(at + 0.5))
        with QSignalBlocker(self.share), QSignalBlocker(self.glide), QSignalBlocker(self.here), QSignalBlocker(self.free):
            self.share.setValue(round(100 * at / length) if length else 0)
            self.glide.setChecked(mark.glide)
            self.here.setChecked(self.place.only)
            self.free.setChecked(mark.value is None)
        for what, editor in self.editors.items():
            editor.setVisible(what == row.what and mark.value is not None)
        if row.what == "section":
            self.sections.tell(self.place)
        self.here.setVisible(bool(self.place.others))
        after = row.marks[self.place.k + 1] if self.place.k + 1 < len(row.marks) else None
        self.glide.setVisible(row.what in GLIDES and mark.value is not None and after is not None and after.value is not None)
        if after is not None:
            self.glide.setToolTip(f"From here on it goes evenly to {value_name(row.what, after.value)}, and is there at {clock(after.at + self.place.shift + 0.5)}")

    def _typed(self) -> None:
        t = moment(self.time.text())
        if t is not None and clock(t + 0.5) != clock(self.place.at + 0.5):
            self._move(t)
        else:
            self._refresh()

    def _move(self, t: float) -> None:
        self._say(self.place.moved(t))

    def _edit(self) -> None:
        mark = self.place.mark
        if self.free.isChecked():
            self._say(self.place.replaced(Mark(mark.at, here=mark.here)))
        else:
            values = {"step": False, "along": False} | self.editor.read()
            self._say(self.place.replaced(dataclasses.replace(mark, glide=self.glide.isChecked() and self.place.what in GLIDES, **values)))

    def _say(self, place: Place) -> None:
        if place != self.place:
            self.place = place
            self.edited.emit(place)
        self._refresh()

    def _remove(self) -> None:
        self.removed.emit()
        self.hide()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self.closed.emit()
