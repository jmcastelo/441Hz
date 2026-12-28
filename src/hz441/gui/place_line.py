"""A line that says something, and then where: the place gets shorter when there is no room for it, so that a long folder name
does not make its window wider."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import QLabel, QSizePolicy

LEAST = "in …/music"     # what of a place there is always room for


class PlaceLine(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._head, self._place = "", ""

    def say(self, head: str, place: str) -> None:
        self._head, self._place = head, place
        self.updateGeometry()
        self._fit()

    def _room_for(self, place: str) -> int:
        """The width with this much of the place."""
        bold = QFont(self.font())
        bold.setBold(True)
        return QFontMetrics(bold).horizontalAdvance(self._head) + self.fontMetrics().horizontalAdvance("   " + place) + 4

    def _fit(self) -> None:
        room = max(self.width() - self._room_for(""), 0)
        place = self.fontMetrics().elidedText(self._place, Qt.TextElideMode.ElideMiddle, room)
        self.setText(f"<b>{escape(self._head)}</b>&nbsp;&nbsp; {escape(place)}")

    def sizeHint(self) -> QSize:
        return QSize(self._room_for(self._place), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(self._room_for(LEAST if self._place else ""), super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()
