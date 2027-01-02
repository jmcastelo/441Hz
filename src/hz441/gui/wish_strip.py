"""The strip of wishes above the lanes of a mixed walk (M57): what should happen in it, and when.

It starts as one button, **Add a wish…**, which adds a row (`wish_rows`). With rows there are more controls: how much the wishes count,
whether how many songs can do what is asked for is seen behind them, and what the walk did beside them; and where a section comes back, how. Where the walk has been planned by other wishes
than these, **Plan again** says from when on. The strip knows nothing of planning: it says what was changed (`changed`, and `sectioned` when
there is a first section) and that one wants it planned (`againRequested`). The wishes are remembered between sessions.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping

from PySide6.QtCore import QPoint, QSettings, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QMenu, QScrollArea, QSizePolicy, QToolButton, QPushButton, QVBoxLayout, QWidget

from ..sections import sections
from ..wish_marks import Place
from ..wish_words import BACK, MORE, WHAT, clock, listed, row_name, songs_can
from ..wishes import Row, Wishes, can_be_wished, from_data
from .controls import choice, choose, number, tick
from .flow_layout import FlowLayout
from .lane_height import NAMES
from .walk_advice import Advice
from .wish_card import WishCard
from .wish_rows import BETWEEN, CLOSE, WishRows

SAVED = "walks/wishes"
TITLE = 24                          # letters of a song's title on the button
LEAST = 2 * (NAMES + BETWEEN)       # pixels: of the rows stay in sight, however small the panel; the rest is scrolled


class _Window(QScrollArea):
    """The rows, as high as they are if there is room."""

    def __init__(self, rows: WishRows, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setWidgetResizable(True)
        self.setWidget(rows)
        self._room = math.inf
        rows.heightened.connect(self.fit)

    def fit(self) -> None:
        self.setMaximumHeight(self.rows.sizeHint().height())
        self.updateGeometry()

    def give(self, room: float) -> None:
        """So much of the panel's height (pixels) is left beside the lanes, if these are as high as a hand made them."""
        if room != self._room:
            self._room = room
            self.updateGeometry()

    @property
    def least(self) -> int:
        """So much of the rows stays in sight."""
        return min(LEAST, self.rows.sizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(200, int(max(self.least, min(self.rows.sizeHint().height(), self._room))))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(100, self.least)


class WishStrip(QWidget):
    changed = Signal(object)        # the wishes, by hand
    sectioned = Signal()            # after that: they have sections now, and had none
    againRequested = Signal()
    likeRequested = Signal()        # a song that the walk is to be like is to be chosen
    keepsChanged = Signal(object)   # the song that plays a part itself (`Wishes.keeps`) is another, or none

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.songs: Callable[[], Mapping[str, int]] = dict      # how many songs of the walk have each instrument
        self.titles: Callable[[int], str] = str                 # what a song is called
        self.rows = WishRows(view)
        self.window_ = _Window(self.rows)
        self.card = WishCard(self)
        self._open: Place | None = None         # the mark in the card
        self.add = QToolButton()
        self.add.setText("Add a wish…")
        self.add.setToolTip("What should happen in the walk, and when: a row for each thing")
        self.add.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QMenu(self.add)
        self.add.setMenu(self.menu)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.like = QPushButton()
        self.like.clicked.connect(self.likeRequested)
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Take all wishes away")
        self.clear.clicked.connect(lambda: self._by_hand(dataclasses.replace(self.wishes, rows=(), like=None)))
        self.again = QPushButton()
        self.again.setToolTip("Plan the walk anew from there, by these wishes and with Few songs as it is set now. What comes before stays, and so do "
                              "the lanes that the wishes do not concern")
        self.follow = number(0, 100, "How much the wishes count against what fits together. At 50 % as much as sounded well when it was tried; "
                             "nobody, and a steady tempo, are always done", step=10, suffix=" %", value=50)
        self.follow_label = QLabel("Follow the wishes:")
        self.back = choice({name: said for name, (said, _) in BACK.items()}, "What is played when a letter that was there before comes back. Its marks "
                           "come back in any case", tips={name: tip for name, (_, tip) in BACK.items()})
        self.back_label = QLabel("When a section comes back:")
        self.did = tick("What the walk did", "In grey: the walk's own tempo, how busy its pieces are and where it fades out; under a key how much of the "
                        "harmony lies in it, under chords how much of it is on them; under a section that comes back how much of its notes are those of the first time", on=True,
                        key="walks/wishes_did")
        self.can = tick("How many songs can", "In blue, the darker the more: how many of the walk's songs have a place that does what is asked for along with all else "
                        "that is asked for then. Behind numbers for each height, above names for what they say. " + MORE, on=True, key="walks/wishes_can")
        self.buttons = QWidget()
        flow = FlowLayout(self.buttons)
        flow.setContentsMargins(0, 3, 0, 4)
        for group in ((self.add, self.like, self.clear, self.again), (self.back_label, self.back), (self.follow_label, self.follow), (self.can,), (self.did,)):
            flow.add_group(group, apart=False)
        for low in (self.back_label, self.follow_label, self.can, self.did):
            low.setMinimumHeight(self.follow.sizeHint().height())           # (in line with the others)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.window_)
        column.addWidget(self.buttons)
        self.again.hide()
        self.rows.show_did(self.did.isChecked())
        self.rows.show_can(self.can.isChecked())
        self.rows.changed.connect(self._by_hand)
        self.rows.cardRequested.connect(self._open_card)
        self.card.edited.connect(self._edited)
        self.card.removed.connect(self._removed)
        self.card.closed.connect(self._closed)
        self.again.clicked.connect(self.againRequested)
        self.follow.valueChanged.connect(lambda v: self._by_hand(dataclasses.replace(self.wishes, follow=v / 100)))
        self.back.currentIndexChanged.connect(lambda _i: self._by_hand(dataclasses.replace(self.wishes, back=self.back.currentData())))
        self.did.toggled.connect(self.rows.show_did)
        self.can.toggled.connect(self.rows.show_can)
        self.show_wishes(_remembered())

    # --- what is shown ----------------------------------------------------------------------

    @property
    def wishes(self) -> Wishes:
        return self.rows.wishes

    def show_wishes(self, wishes: Wishes) -> None:
        """These from now on; not by hand."""
        was = self.wishes.keeps
        self.rows.show_wishes(wishes)
        self._sections = sections(wishes)
        with QSignalBlocker(self.follow), QSignalBlocker(self.back):
            self.follow.setValue(round(100 * wishes.follow))
            choose(self.back, wishes.back)
        self._refresh()
        QSettings().setValue(SAVED, json.dumps(wishes.to_data()))
        if wishes.keeps != was:
            self.keepsChanged.emit(wishes.keeps)

    def set_length(self, length: float | None) -> None:
        """How long (s) the walk is to be (`Wishes.over`). None: it has no end, and they stay where they are."""
        self.view.length = length
        wishes = self.wishes.over(length) if length else dataclasses.replace(self.wishes, length=None)
        if wishes != self.wishes:
            self.show_wishes(wishes)
        self.view.grown()

    def show_again(self, t: float | None) -> None:
        """From which moment on the walk was planned by other wishes; none: it goes by these."""
        self.again.setVisible(t is not None)
        if t is not None:
            self.again.setText(f"Plan again from {clock(t)}")

    def _refresh(self) -> None:
        rows = self.wishes.rows
        like = self.wishes.like
        title = self.titles(like.track_id) if like else ""
        self.like.setText(f"Like {self.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, TITLE * self.fontMetrics().averageCharWidth())}…"
                          if like else "Like a song…")
        self.like.setToolTip(("The marks say what this song does. " + (
            f"It plays its {listed(self.view.names[lane].lower() for lane in like.keep)} itself, other songs the rest" if like.keep
            else "Other songs play it: it is not heard itself") + ". Click to choose another song, or what is taken over from it") if like else
            "Make marks of what a song does: its sections, chords, tempo, who rests and when. Then others play them")
        self.clear.setVisible(bool(rows) or like is not None)
        self.window_.setVisible(bool(rows))
        self.window_.fit()
        for control in (self.follow_label, self.follow, self.can, self.did):
            control.setVisible(bool(rows))
        for control in (self.back_label, self.back):
            control.setVisible(any(one.first is not None for one in self._sections))
        self.name_rows()

    def name_rows(self) -> None:
        """The rows are called after the lanes, which may have other names now: that is how wide the names' column has to be."""
        self.view.labels = tuple(CLOSE + row_name(row.what, row.lane, self.view.names, short=True) for row in self.wishes.rows)
        self.view.grown()

    # --- by hand ----------------------------------------------------------------------------

    def _by_hand(self, wishes: Wishes) -> None:
        had = bool(self._sections)
        self.show_wishes(wishes)
        self.changed.emit(wishes)
        if self._sections and not had:
            self.sectioned.emit()

    def _fill_menu(self) -> None:
        """What has no row yet, and would do something: of the whole walk, then of each lane."""
        self.menu.clear()
        there = [(what, lane) for what, lane in can_be_wished() if self.wishes.row(what, lane) is None and self.wishes.heeds(what, lane)]
        for what, lane in there:
            if not lane:
                self._entry(self.menu, what, lane)
        self.menu.addSeparator()
        for lane in self.view.names:
            if left := [what for what, one in there if one == lane]:
                below = self.menu.addMenu(self.view.names[lane])
                for what in left:
                    self._entry(below, what, lane)

    def _entry(self, menu: QMenu, what: str, lane: str) -> None:
        menu.addAction(WHAT[what].capitalize(), lambda: self._by_hand(self.wishes.put(Row(what, (), lane))))

    # --- the card ---------------------------------------------------------------------------

    def offer(self, advice: Advice) -> None:
        """Who counts the songs."""
        self.rows.offer(advice)
        advice.counted.connect(self._advise)

    def _open_card(self, place: Place, at: QPoint, new: bool) -> None:
        self._open = place
        self.rows.advice.wake()
        self.rows.wonder()
        self.card.open(place, at, new, self.view.names, self.songs(), self.rows.key_at(place))
        self._advise()

    def _advise(self) -> None:
        """What the songs of the walk say to the mark in the card."""
        if place := self._in_card():
            self.card.advise(songs_can(span := self.rows.span_of(place), self.view.names), span, self.rows.key_before(place) if place.what == "key" else None)

    def _in_card(self) -> Place | None:
        """The mark in the card, if it is still there: a walk may have come with wishes of its own."""
        return self._open if self._open is not None and self._open.wishes == self.wishes else None

    def _edited(self, place: Place) -> None:
        """The mark in the card is another now."""
        if self._in_card() is not None:
            self._open = place
            self._by_hand(place.wishes)
            self._advise()

    def _removed(self) -> None:
        if place := self._in_card():
            self._by_hand(place.removed())
        self._open = None

    def _closed(self) -> None:
        """A new mark that says nothing new after all goes."""
        place = self._in_card()
        if self.card.new and place is not None and not place.says:
            self._by_hand(place.removed())
        self._open = None


def _remembered() -> Wishes:
    """The wishes of the last session; none if they cannot be read."""
    try:
        return from_data(json.loads(str(QSettings().value(SAVED, "{}"))))
    except (ValueError, TypeError, KeyError, AttributeError):
        return Wishes()
