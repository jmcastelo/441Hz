"""A layout that places widgets left to right and wraps onto further lines when space runs out,
so a panel's controls stay usable when the panel is narrow (e.g. two 3D views side by side), with
groups of related controls kept together."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QWidget


GROUP_GAP = 17     # px between two groups on a line (a thin separator in the middle)


class FlowLayout(QLayout):
    """Widgets left to right, wrapping onto further lines. Widgets added with `add_group` are kept
    together: a group that does not fit on the rest of a line starts a new one, and only a group
    wider than the whole layout breaks inside. Groups on a line are divided by a thin separator."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._group: list[int] = []          # per item: its group (items added alone are groups of their own)
        self._separated: set[int] = set()    # groups added with add_group: separators between them
        self._separators: dict[int, QFrame] = {}
        self._collect: int | None = None
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)
        self._group.append(self._collect if self._collect is not None else self._new_group())

    def add_group(self, widgets, apart: bool = True) -> None:
        """Widgets kept together on one line when they fit; `apart`: set apart from the other groups
        by a thin line."""
        self._collect = self._new_group()
        if apart:
            self._separated.add(self._collect)
        if apart and self.parentWidget() is not None:   # the line that sets it apart (placed in _arrange)
            line = QFrame(self.parentWidget())
            line.setFrameShape(QFrame.Shape.VLine)
            line.setFrameShadow(QFrame.Shadow.Sunken)
            line.setGeometry(QRect())
            if self.parentWidget().isVisible():      # (otherwise it shows with its parent)
                line.show()
            self._separators[self._collect] = line
        try:
            for w in widgets:
                self.addWidget(w)
        finally:
            self._collect = None

    def _new_group(self) -> int:
        return (max(self._group) + 1) if self._group else 0

    def addStretch(self, _stretch: int = 0) -> None:  # noqa: N802 - accepted for QHBoxLayout compatibility
        pass

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):  # noqa: N802
        if not 0 <= i < len(self._items):
            return None
        self._group.pop(i)
        return self._items.pop(i)

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _groups(self) -> list[tuple[int, list]]:
        """(group, [its visible items]) in order, groups with nothing visible left out."""
        out: list[tuple[int, list]] = []
        for item, g in zip(self._items, self._group):
            if item.widget() is not None and item.widget().isHidden():
                continue
            if out and out[-1][0] == g:
                out[-1][1].append(item)
            else:
                out.append((g, [item]))
        return out

    @staticmethod
    def _fit(item, full: int) -> QSize:
        """An item's size, narrowed to a line's width if wider (then as tall as a wrapping label needs)."""
        hint = item.sizeHint()
        label = item.widget()
        if isinstance(label, QLabel) and label.wordWrap():       # on one line when there is room
            m = label.contentsMargins()
            one = label.fontMetrics().horizontalAdvance(label.text()) + m.left() + m.right() + 2
            hint = QSize(one, label.heightForWidth(min(one, full)))
        if hint.width() <= full:
            return hint
        height = item.heightForWidth(full) if item.hasHeightForWidth() else hint.height()
        return QSize(full, max(height, hint.height()))

    def _arrange(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line = area.x(), area.y(), 0
        space = self.spacing()
        used: set[int] = set()
        after_break = False
        for g, items in self._groups():
            full = area.width()                          # an item wider than a line is narrowed to it
            hints = [self._fit(item, full) for item in items]
            width = sum(h.width() for h in hints) + space * (len(hints) - 1)
            apart = g in self._separated and x > area.x()            # a separator before it, if on this line
            start = x - space + GROUP_GAP if apart else x
            if (after_break or start + width > area.right() + 1) and line > 0:   # a new line
                x, y, line, apart, start = area.x(), y + line + space, 0, False, area.x()
            if apart and apply:
                sep = self._separators.get(g)
                if sep is not None:
                    height = max(h.height() for h in hints)
                    sep.setGeometry(QRect(start - GROUP_GAP // 2 - 3, y + 2, 6, max(1, height - 4)))
                    used.add(g)
            x, broke = start, False
            for item, hint in zip(items, hints):
                if x + hint.width() > area.right() + 1 and x > area.x():   # wider than a line: it breaks
                    x, y, line, broke = area.x(), y + line + space, 0, True
                if apply:
                    item.setGeometry(QRect(QPoint(x, y), hint))
                x += hint.width() + space
                line = max(line, hint.height())
            after_break = broke                         # the next group then starts on a line of its own
        if apply:
            for g, sep in self._separators.items():
                if g not in used:
                    sep.setGeometry(QRect())                           # at a line's start: not drawn
        return y + line - rect.y() + m.bottom()


def wrap_row(*items, spacing: int = 6) -> QWidget:
    """A row of widgets that wraps onto more lines when narrow, as one widget (it takes the height its
    lines need). An item may be a list of widgets, kept together on a line when they fit."""
    holder = QWidget()
    flow = FlowLayout(holder, spacing)
    for item in items:
        if isinstance(item, (list, tuple)):
            flow.add_group(item, apart=False)
        else:
            flow.addWidget(item)
    policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    holder.setSizePolicy(policy)
    return holder


def pair(label: str, widget: QWidget) -> QWidget:
    """A label and its control kept together on one line."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    row.addWidget(QLabel(label))
    row.addWidget(widget)
    return box


class ColumnFlowLayout(QLayout):
    """Widgets top to bottom, on to the next column when the height runs out (newspaper columns);
    a widget is never split, and those of a column share its width. The parent's minimum width
    follows the columns, so in a scroll area it scrolls sideways when they do not fit."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def _visible(self) -> list:
        return [it for it in self._items if it.widget() is None or not it.widget().isHidden()]

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        """As wide as the widest widget, as tall as the tallest (each must fit in a column)."""
        size = QSize()
        for item in self._visible():
            size = size.expandedTo(item.sizeHint())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def columns(self, height: int) -> list[list]:
        """The visible items in columns for this height (inside the margins)."""
        cols: list[list] = []
        y = 0
        for item in self._visible():
            h = item.sizeHint().height()
            if not cols or (cols[-1] and y + h > height):
                cols.append([])
                y = 0
            cols[-1].append(item)
            y += h + self.spacing()
        return cols

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = area.x()
        for col in self.columns(area.height()):
            width = max(item.sizeHint().width() for item in col)
            y = area.y()
            for item in col:
                h = item.sizeHint().height()
                item.setGeometry(QRect(x, y, width, h))
                y += h + self.spacing()
            x += width + self.spacing()
        parent = self.parentWidget()
        need = x - self.spacing() - area.x() + m.left() + m.right()
        if parent is not None and need > 0 and parent.minimumWidth() != need:
            parent.setMinimumWidth(need)
