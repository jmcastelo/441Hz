"""Controls made in a line: a list to choose from, a number, a share in per cent. Panels and forms repeat them many times.

Each takes its tooltip, and the setting (`key`) it is remembered under between sessions, if any (`persist.remember`: so make
them before connecting their signals).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QSpinBox

from .persist import remember


def choice(items: Mapping | Iterable[tuple], tip: str = "", key: str | None = None, tips: Mapping | None = None) -> QComboBox:
    """A list of `items`: {data: name}, or (data, name) pairs. `tips`: {data: the tooltip of that item}."""
    box = QComboBox()
    for data, name in items.items() if isinstance(items, Mapping) else items:
        box.addItem(name, data)
        if tips and data in tips:
            box.setItemData(box.count() - 1, tips[data], Qt.ItemDataRole.ToolTipRole)
    box.setToolTip(tip)
    return remember(box, key) if key else box


def choose(box: QComboBox, data) -> None:
    """Select the item with this data; the first one if there is none."""
    box.setCurrentIndex(max(0, box.findData(data)))


def number(low: int, high: int, tip: str = "", step: int = 1, suffix: str = "", zero: str = "", value: int | None = None,
           key: str | None = None) -> QSpinBox:
    """A whole number from `low` to `high`; `zero`: what the lowest is called ("off", "auto")."""
    box = QSpinBox(minimum=low, maximum=high, singleStep=step, suffix=suffix, specialValueText=zero)
    if value is not None:
        box.setValue(value)
    box.setToolTip(tip)
    return remember(box, key) if key else box


def percent(tip: str = "", step: int = 10, high: int = 100) -> QSpinBox:
    """A share in per cent; "off" at 0."""
    return number(0, high, tip, step, " %", "off")


def tick(text: str, tip: str = "", on: bool = False, key: str | None = None) -> QCheckBox:
    box = QCheckBox(text)
    box.setChecked(on)
    box.setToolTip(tip)
    return remember(box, key) if key else box
