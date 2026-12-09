"""Song names on a pyqtgraph axis, one per image row.

pyqtgraph silently leaves out a tick label wider than its axis, so the axis is sized to the names
(up to `max_width` pixels) and names that would still not fit are shortened with "…".
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics

MAX_NAMES_WIDTH = 320


def label_rows(axis, names: list[str], fallback_font: QFont, max_width: int = MAX_NAMES_WIDTH) -> None:
    """Label rows 0, 1, … (ticks at i + 0.5) of a left axis with `names`, all of them visible."""
    metrics = QFontMetrics(axis.style.get("tickFont") or fallback_font)
    if not names:
        axis.setTicks([[]])
        return
    room = min(max(metrics.horizontalAdvance(n) for n in names) + 4, max_width)
    names = [metrics.elidedText(n, Qt.TextElideMode.ElideRight, room) for n in names]
    axis.setWidth(room + 16)
    axis.setTicks([[(i + 0.5, n) for i, n in enumerate(names)]])
