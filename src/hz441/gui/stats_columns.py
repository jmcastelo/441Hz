"""Which columns the table of the Statistics panel shows (`ColumnChooser`): a preset, or any ticked by hand.

There are some 40 statistics, too many to read at once. A preset (`PRESETS`) shows those that answer one question, and *Overview*,
the first, a few of each kind that are easy to read. *Choose…* opens a form with every column, by groups; what is ticked there can
be saved as a preset of one's own.
"""

from __future__ import annotations

import json

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout,
                               QWidget)

from ..analysis.song_stats import GROUPS, KEYS, STATS
from .controls import open_under, tick

HOME = "home"                       # the column of the home key, which is a place and no statistic
HOME_TIP = ("The most common key of the song's clear beats: a place on the circle of fifths, a major key with its relative minor "
            "(sorted round the circle: C, G, D…)")
COLUMNS = (HOME, *KEYS)             # all that can be chosen, in the order of the table (after the artist and the title)
BY_GROUP = {group: [(s.key, s.label, s.tip) for s in STATS if s.group == group] for group in GROUPS}
BY_GROUP["Key"].insert(0, (HOME, "Home key", HOME_TIP))
PRESETS = {
    "Overview": (HOME, "sections", "repetition", "bpm", "loudness", "dynamic_range", "brightness", "tune_pitch", "voice_share",
                 "drums_share", "duration"),
    "Key and harmony": (HOME, "clear", "home_share", "places", "key_changes", "hold", "major", "harmonic_change", "tune_pitch"),
    "Form and repeats": ("sections", "section_beats", "parts_per_minute", "repetition", "sounds", "repeats", "stays",
                         "repeat_length", "tune_returns", "bass_returns", "duration"),
    "Rhythm": ("bpm", "unsteadiness", "drift", "jitter", "onsets", "drums_share"),
    "Sound": ("loudness", "dynamic_range", "loudness_smoothness", "brightness", "brightness_smoothness", "bass", "onsets",
              "sounds", "state_changes"),
    "Who plays": ("voice_share", "drums_share", "bass_share", "winds_share", "guitars_share", "keyboards_share", "strings_share",
                  "turns", "tune_pitch"),
    "All": COLUMNS,
}
CUSTOM = "Custom"
LONGEST = 14                        # rows in a column of the form


class ColumnForm(QFrame):
    """A box to tick for each column, by groups; a group's own box ticks them all, or none. Below, saving what is ticked."""

    changed = Signal()              # another choice, by hand
    saved = Signal(str)             # … to be kept under this name
    removed = Signal()              # the preset shown is to be removed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.boxes: dict[str, QCheckBox] = {}
        self.groups: dict[str, QCheckBox] = {}
        across = QHBoxLayout()
        across.setSpacing(16)
        column, rows = None, 0
        for group, items in BY_GROUP.items():
            if column is None or rows + 1 + len(items) > LONGEST:
                column, rows = QVBoxLayout(), 0
                column.setSpacing(2)
                across.addLayout(column)
                across.setAlignment(column, Qt.AlignmentFlag.AlignTop)
            rows += 1 + len(items)
            head = self.groups[group] = tick(group, f"Tick all of {group}, or none")
            head.setStyleSheet("font-weight: bold;")
            head.clicked.connect(lambda _on, group=group: self._group_clicked(group))
            column.addWidget(head)
            for key, label, tip in items:
                box = self.boxes[key] = tick(label, tip)
                box.clicked.connect(self._clicked)
                line = QHBoxLayout()
                line.setContentsMargins(14, 0, 0, 0)
                line.addWidget(box)
                column.addLayout(line)
        self.name = QLineEdit()
        self.name.setPlaceholderText("a name")
        self.name.setToolTip("The name of a preset of your own with the columns ticked; a name already used is saved over")
        self.save = QPushButton("Save")
        self.save.setToolTip("Keep the columns ticked as a preset, under this name")
        self.remove = QPushButton("Remove this preset")
        self.remove.setToolTip("Forget the preset shown (one of your own)")
        self.name.textChanged.connect(lambda _t: self._refresh())
        self.name.returnPressed.connect(self._save)
        self.save.clicked.connect(self._save)
        self.remove.clicked.connect(self.removed.emit)
        below = QHBoxLayout()
        for w in (QLabel("Save as a preset:"), self.name, self.save, self.remove):
            below.addWidget(w)
        below.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addLayout(across)
        layout.addLayout(below)
        self.show_choice((), own=False)

    def ticked(self) -> tuple[str, ...]:
        return tuple(key for key in COLUMNS if self.boxes[key].isChecked())

    def show_choice(self, keys, own: bool) -> None:
        """Tick these; `own`: they are a preset that can be removed."""
        for key, box in self.boxes.items():
            box.setChecked(key in keys)
        for group, head in self.groups.items():
            on = [self.boxes[key].isChecked() for key, *_ in BY_GROUP[group]]
            head.setCheckState(Qt.CheckState.Checked if all(on) else Qt.CheckState.PartiallyChecked if any(on) else
                               Qt.CheckState.Unchecked)
        self.remove.setVisible(own)
        self._refresh()

    def show_known(self, known) -> None:
        """Grey the columns no song has a value for."""
        for key, box in self.boxes.items():
            box.setEnabled(key in known)

    def _refresh(self) -> None:
        name = self.name.text().strip()
        self.save.setEnabled(bool(name) and name not in PRESETS and name != CUSTOM and bool(self.ticked()))

    def _clicked(self) -> None:
        self.changed.emit()

    def _group_clicked(self, group: str) -> None:
        keys = [key for key, *_ in BY_GROUP[group]]
        on = not all(self.boxes[key].isChecked() for key in keys)
        for key in keys:
            self.boxes[key].setChecked(on)
        self.changed.emit()

    def _save(self) -> None:
        if self.save.isEnabled():
            name = self.name.text().strip()
            self.name.clear()
            self.saved.emit(name)


class ColumnChooser(QWidget):
    """The list of presets, and the button that opens the form. The choice is kept in the settings (`stats/columns`), and so are the
    presets of one's own (`stats/presets`)."""

    changed = Signal()              # other columns are to be shown

    def __init__(self, parent=None):
        super().__init__(parent)
        settings = QSettings()
        self.own = self._read(settings.value("stats/presets"))
        saved = settings.value("stats/columns")
        chosen = tuple(key for key in COLUMNS if key in str(saved).split(",")) if saved is not None else ()
        self._keys = chosen or PRESETS["Overview"]
        self.preset = QComboBox()
        self.preset.setToolTip("The columns the table shows: a few of each kind (Overview), those about one thing, all of them, or a "
                               "choice of your own (Choose…)")
        self.button = QToolButton()
        self.button.setText("Choose… ▾")
        self.button.setToolTip("Tick the columns to show, and save them as a preset of your own")
        self.form = ColumnForm()
        self.form.setParent(self, Qt.WindowType.Popup)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.preset)
        row.addWidget(self.button)
        self._fill()
        self.preset.activated.connect(lambda _i: self._on_preset())
        self.button.clicked.connect(self.open)
        self.form.changed.connect(lambda: self.set_keys(self.form.ticked()))
        self.form.saved.connect(self.save)
        self.form.removed.connect(self.remove)

    @staticmethod
    def _read(saved) -> dict[str, tuple[str, ...]]:
        """The presets of one's own; columns that are no more are left out."""
        try:
            own = {str(name): tuple(key for key in COLUMNS if key in keys) for name, keys in json.loads(saved or "{}").items()}
        except (TypeError, ValueError, AttributeError):
            return {}
        return {name: keys for name, keys in own.items() if keys and name not in PRESETS}

    def keys(self) -> tuple[str, ...]:
        """The columns chosen, in the order of the table."""
        return self._keys

    def set_keys(self, keys) -> None:
        """Show these; none at all is no choice, and changes nothing."""
        keys = tuple(key for key in COLUMNS if key in keys)
        other = bool(keys) and keys != self._keys
        if other:
            self._keys = keys
            QSettings().setValue("stats/columns", ",".join(keys))
        self._fill()
        if other:
            self.changed.emit()

    def name(self) -> str:
        """The preset that shows these columns, or `CUSTOM`."""
        return next((name for name, keys in {**self.own, **PRESETS}.items() if set(keys) == set(self._keys)), CUSTOM)

    def open(self) -> None:
        open_under(self.form, self.button)

    def save(self, name: str) -> None:
        """Keep the columns shown as a preset of one's own."""
        self.own[name] = self._keys
        self._keep_own()

    def remove(self) -> None:
        """Forget the preset shown; its columns stay."""
        self.own.pop(self.name(), None)
        self._keep_own()

    def _keep_own(self) -> None:
        QSettings().setValue("stats/presets", json.dumps(self.own))
        self._fill()

    def _on_preset(self) -> None:
        name = self.preset.currentData()
        self.set_keys({**self.own, **PRESETS}.get(name, self._keys))

    def _fill(self) -> None:
        """The list of presets, with the one shown; the form's ticks."""
        name = self.name()
        self.preset.clear()
        for item in (*PRESETS, *self.own, *([CUSTOM] if name == CUSTOM else [])):
            self.preset.addItem(item, item)
        self.preset.setCurrentIndex(self.preset.findData(name))
        self.form.show_choice(self._keys, own=name in self.own)
