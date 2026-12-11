"""The application's look on top of Fusion: controls sized to what they show, tooltips wrapped.

- Drop-down lists are as wide as their longest entry (Qt's measure, icons included, updated when
  the entries change), up to `MAX_CHARS` characters: longer entries (song or album names) are cut
  in the closed list only; the list that opens shows them whole.
- Buttons are as wide as their text (Fusion makes every text button at least 80 px wide), and
  buttons with a menu leave room for its arrow.
- Push buttons do not stretch to fill a row: they keep their size, and the row's spare room goes
  elsewhere.
- Tooltips longer than `TIP_CHARS` characters a line are wrapped, wherever they come from (widgets,
  list items, menus, plots).
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QSize
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import (QApplication, QComboBox, QLabel, QProxyStyle, QPushButton, QSizePolicy, QStyle,
                               QStyleOptionToolButton)

MAX_CHARS = 60     # a drop-down list is at most this many average characters wide (longer entries are elided)
BUTTON_PAD = 8     # px of extra room around a button's text
MENU_ARROW = 16    # px for the arrow of a tool button whose menu opens on a click
TIP_CHARS = 70     # tooltips wrap at about this many average characters

CT = QStyle.ContentsType
Feature = QStyleOptionToolButton.ToolButtonFeature


class FitStyle(QProxyStyle):
    def sizeFromContents(self, ct, opt, size: QSize, widget=None) -> QSize:  # noqa: N802 - Qt API
        if ct == CT.CT_ComboBox and widget is not None:
            icon = widget.iconSize().width() + 4 if any(not widget.itemIcon(i).isNull()
                                                        for i in range(widget.count())) else 0
            cap = MAX_CHARS * widget.fontMetrics().averageCharWidth() + icon
            if size.width() > cap:
                size = QSize(cap, size.height())
            return super().sizeFromContents(ct, opt, size, widget)
        base = super().sizeFromContents(ct, opt, size, widget)
        if ct == CT.CT_PushButton and getattr(opt, "text", ""):
            margin = self.pixelMetric(QStyle.PixelMetric.PM_ButtonMargin, opt, widget)
            frame = 2 * self.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, opt, widget)
            fit = max(size.width() + margin + frame + BUTTON_PAD, base.height())
            return QSize(min(base.width(), fit), base.height())
        if (ct == CT.CT_ToolButton and opt.features & Feature.HasMenu
                and not opt.features & Feature.MenuButtonPopup and opt.text):
            return QSize(base.width() + MENU_ARROW, base.height())
        return base

    def polish(self, arg):
        """Each widget as it gets the style: drop-down lists measure their longest entry (whatever
        a panel set: some asked for a fixed number of characters, which cut longer entries); push
        buttons keep their width."""
        if isinstance(arg, QComboBox):
            arg.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        elif isinstance(arg, QPushButton) and not arg.property("_fit"):
            arg.setProperty("_fit", True)
            policy = arg.sizePolicy()
            if policy.horizontalPolicy() == QSizePolicy.Policy.Minimum:     # the default: may grow
                policy.setHorizontalPolicy(QSizePolicy.Policy.Fixed)
                arg.setSizePolicy(policy)
        return super().polish(arg)


class TipWrap(QObject):
    """Wraps long tooltips: Qt shows a plain-text tooltip on one line per line of text, however
    long, so its label (Qt's `qtooltip_label`) is narrowed and given the height it then needs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._moved = False

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if (kind in (QEvent.Type.Resize, QEvent.Type.Show) and not self._busy
                and isinstance(obj, QLabel) and obj.objectName() == "qtooltip_label"):
            self._busy = True
            try:
                if kind == QEvent.Type.Resize:
                    self._moved = self._wrap(obj) or self._moved
                elif self._moved:
                    self._place(obj)
                    self._moved = False
            finally:
                self._busy = False
        return False

    @staticmethod
    def _wrap(label: QLabel) -> bool:
        m = label.contentsMargins()
        extra = m.left() + m.right() + 2 * label.margin()
        limit = TIP_CHARS * label.fontMetrics().averageCharWidth() + extra
        if label.width() <= limit + 1:
            return False
        label.setWordWrap(True)
        label.resize(limit, label.heightForWidth(limit))
        return True

    @staticmethod
    def _place(label: QLabel) -> None:
        """A narrowed tooltip back beside the pointer (Qt placed it for its old width) and on screen."""
        cursor = QCursor.pos()
        screen = QGuiApplication.screenAt(cursor) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        pos = cursor + QPoint(2, 16)
        if pos.y() + label.height() > area.bottom():
            pos.setY(cursor.y() - label.height() - 4)
        pos.setX(max(area.left(), min(pos.x(), area.right() - label.width())))
        pos.setY(max(area.top(), pos.y()))
        label.move(pos)


def install(app: QApplication) -> None:
    app.setStyle(FitStyle("Fusion"))
    app._tip_wrap = TipWrap(app)          # kept alive with the application
    app.installEventFilter(app._tip_wrap)
