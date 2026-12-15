"""Remember a control's state between sessions: restore it from QSettings now, save it on every change.

Call ``remember`` right after making the control and before connecting its own handlers, so that
restoring does not set off work (a redraw, an analysis) before the panel is ready.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QAbstractSlider, QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox, QSplitter,
                               QTabWidget, QWidget)


def remember(widget: QWidget, key: str) -> QWidget:
    """Restore ``widget`` from the setting ``key`` (if saved) and save it there whenever it changes."""
    saved = QSettings().value(key)
    if isinstance(widget, QCheckBox):
        if saved is not None:
            widget.setChecked(saved in (True, "true"))
        widget.toggled.connect(lambda on: QSettings().setValue(key, on))
    elif isinstance(widget, QComboBox):
        if saved is not None:
            restore_combo(widget, saved)
        widget.currentIndexChanged.connect(lambda _i: _save_combo(widget, key))
    elif isinstance(widget, QDoubleSpinBox):
        if saved is not None:
            widget.setValue(_number(saved, widget.value(), float))
        widget.valueChanged.connect(lambda v: QSettings().setValue(key, v))
    elif isinstance(widget, (QSpinBox, QAbstractSlider)):
        if saved is not None:
            widget.setValue(_number(saved, widget.value(), int))
        widget.valueChanged.connect(lambda v: QSettings().setValue(key, v))
    elif isinstance(widget, QSplitter):
        if saved is not None:
            widget.restoreState(saved)
        widget.splitterMoved.connect(lambda *_a: QSettings().setValue(key, widget.saveState()))
    elif isinstance(widget, QTabWidget):
        if saved is not None:
            widget.setCurrentIndex(_number(saved, widget.currentIndex(), int))
        widget.currentChanged.connect(lambda i: QSettings().setValue(key, i))
    else:
        raise TypeError(f"cannot remember a {type(widget).__name__}")
    return widget


def restore_combo(box: QComboBox, saved) -> bool:
    """Select the item whose data (compared as text: QSettings may give back strings) is ``saved``."""
    for i in range(box.count()):
        if str(box.itemData(i)) == str(saved):
            box.setCurrentIndex(i)
            return True
    return False


def _save_combo(box: QComboBox, key: str) -> None:
    if box.currentData() is not None:
        QSettings().setValue(key, box.currentData())


def _number(value, default, kind):
    try:
        return kind(float(value)) if kind is int else kind(value)
    except (TypeError, ValueError):
        return default

