"""The strip of wishes above the lanes of a mixed walk (M57): what should happen in it, and when.

It starts as one button, **Add a wish…**, which adds a row (`wish_rows`). With rows there are two more controls: how much the wishes count,
and whether what the walk did is seen beside them. Where the walk has been planned by other wishes than these, **Plan again** says from
when on. The strip knows nothing of planning: it says what was changed (`changed`) and that one wants it planned (`againRequested`). The
wishes are remembered between sessions.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping

from PySide6.QtCore import QPoint, QSettings, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QMenu, QScrollArea, QSizePolicy, QToolButton, QPushButton, QVBoxLayout, QWidget

from ..parts import PARTS
from ..wish_words import WHAT, clock, row_name
from ..wishes import ORDER, Mark, Row, Wishes, from_data
from .controls import number, tick
from .flow_layout import FlowLayout
from .wish_card import WishCard
from .wish_rows import BETWEEN, CLOSE, NAMES, WishRows

SAVED = "walks/wishes"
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

    def fit(self) -> None:
        self.setMaximumHeight(self.rows.sizeHint().height())
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(200, self.rows.sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(100, min(LEAST, self.rows.sizeHint().height()))


class WishStrip(QWidget):
    changed = Signal(object)        # the wishes, by hand
    againRequested = Signal()

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.songs: Callable[[], Mapping[str, int]] = dict      # how many songs of the walk have each instrument
        self.rows = WishRows(view)
        self.window_ = _Window(self.rows)
        self.card = WishCard(self)
        self._open: tuple[str, str, int, bool] | None = None        # the mark in the card: its row, which one, whether it is new
        self.add = QToolButton()
        self.add.setText("Add a wish…")
        self.add.setToolTip("What should happen in the walk, and when: a row for each thing")
        self.add.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QMenu(self.add)
        self.add.setMenu(self.menu)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.again = QPushButton()
        self.again.setToolTip("Plan the walk anew from there, by these wishes. What comes before stays, and so do the lanes that they do not concern")
        self.follow = number(0, 100, "How much the wishes count against what fits together. At 50 % as much as sounded well when it was tried; "
                             "nobody, and a steady tempo, are always done", step=10, suffix=" %", value=50)
        self.follow_label = QLabel("Follow the wishes:")
        self.did = tick("What the walk did", "In grey: the walk's own tempo, how busy its pieces are and where it fades out; under a key how much of the "
                        "harmony lies in it", on=True, key="walks/wishes_did")
        self.buttons = QWidget()
        flow = FlowLayout(self.buttons)
        flow.setContentsMargins(0, 3, 0, 4)
        for group in ((self.add, self.again), (self.follow_label, self.follow), (self.did,)):
            flow.add_group(group, apart=False)
        for low in (self.follow_label, self.did):
            low.setMinimumHeight(self.follow.sizeHint().height())           # (in line with the others)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.window_)
        column.addWidget(self.buttons)
        self.again.hide()
        self.rows.show_did(self.did.isChecked())
        self.rows.changed.connect(self._by_hand)
        self.rows.cardRequested.connect(self._open_card)
        self.card.edited.connect(self._edited)
        self.card.removed.connect(self._removed)
        self.card.closed.connect(self._closed)
        self.again.clicked.connect(self.againRequested)
        self.follow.valueChanged.connect(lambda v: self._by_hand(dataclasses.replace(self.wishes, follow=v / 100)))
        self.did.toggled.connect(self.rows.show_did)
        self.show_wishes(_remembered())

    # --- what is shown ----------------------------------------------------------------------

    @property
    def wishes(self) -> Wishes:
        return self.rows.wishes

    def show_wishes(self, wishes: Wishes) -> None:
        """These from now on; not by hand."""
        self.rows.show_wishes(wishes)
        with QSignalBlocker(self.follow):
            self.follow.setValue(round(100 * wishes.follow))
        self._refresh()
        QSettings().setValue(SAVED, json.dumps(wishes.to_data()))

    def set_length(self, length: float | None) -> None:
        """How long (s) the walk is to be: each mark keeps its share of it. None: it has no end, and they stay where they are."""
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
        self.view.labels = tuple(CLOSE + row_name(row.what, row.lane, self.view.names, short=True) for row in rows)
        self.window_.setVisible(bool(rows))
        self.window_.fit()
        for control in (self.follow_label, self.follow, self.did):
            control.setVisible(bool(rows))
        self.view.grown()

    # --- by hand ----------------------------------------------------------------------------

    def _by_hand(self, wishes: Wishes) -> None:
        self.show_wishes(wishes)
        self.changed.emit(wishes)

    def _fill_menu(self) -> None:
        """What has no row yet: of the whole walk, then of each lane."""
        self.menu.clear()
        for what, lane in ORDER:
            if not lane and self.wishes.row(what) is None:
                self._entry(self.menu, what, lane)
        self.menu.addSeparator()
        for lane in PARTS:
            if left := [what for what, one in ORDER if one == lane and self.wishes.row(what, lane) is None]:
                below = self.menu.addMenu(self.view.names[lane])
                for what in left:
                    self._entry(below, what, lane)

    def _entry(self, menu: QMenu, what: str, lane: str) -> None:
        menu.addAction(WHAT[what].capitalize(), lambda: self._by_hand(self.wishes.put(Row(what, (), lane))))

    # --- the card ---------------------------------------------------------------------------

    def _open_card(self, row: Row, k: int, at: QPoint, new: bool) -> None:
        self._open = row.what, row.lane, k, new
        self.card.open(row, k, at, self.view.length, self.view.names, self.songs(), self.rows.key_of(row, k) if row.what == "key" else None)

    def _edited(self, mark: Mark | None) -> None:
        """The mark in the card is another now, or none."""
        what, lane, k, _ = self._open or ("", "", 0, False)
        row = self.wishes.row(what, lane)
        if row is not None and k < len(row.marks):
            self._by_hand(self.wishes.put(row.replaced(k, mark)))

    def _removed(self) -> None:
        self._edited(None)
        self._open = None

    def _closed(self) -> None:
        """A new mark that says nothing new after all goes."""
        what, lane, k, new = self._open or ("", "", 0, False)
        row = self.wishes.row(what, lane)
        if new and row is not None and k < len(row.marks) and not row.changes(k):
            self._edited(None)
        self._open = None


def _remembered() -> Wishes:
    """The wishes of the last session; none if they cannot be read."""
    try:
        return from_data(json.loads(str(QSettings().value(SAVED, "{}"))))
    except (ValueError, TypeError, KeyError, AttributeError):
        return Wishes()
