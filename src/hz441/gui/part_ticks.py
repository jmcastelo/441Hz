"""The parts and instruments of a song as a row of boxes to tick, each in its colour and with a share beside its name.

*All* ticks them all, and stays the choice from song to song whatever their instruments. Else the names ticked are kept: a song
that has some of them shows those, and one that has none of them shows everything, while the choice waits for the next.

The *Tune*, where it is given, is no part: it is what whoever leads plays. So *All* goes without it, and ticking it beside
everything leaves it alone, as everything has it already. With some parts it goes together.
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QCheckBox, QLabel, QWidget

from ..analysis.comes_back import TUNE
from ..analysis.parts import KINDS, from_top, label
from ..parts.voices import BACKING
from .controls import tick
from .flow_layout import FlowLayout
from .part_colours import COLOURS

EVERYBODY = from_top([BACKING, *(name for kind in KINDS.values() for name in kind if name != "voice")])     # from top to bottom
ALL = "all"             # the setting, when everything is ticked
SWATCH = 10             # pixels


def swatch(colour: QColor) -> QIcon:
    """A small square of this colour."""
    pix = QPixmap(4 * SWATCH, 4 * SWATCH)       # (sharp on a dense screen)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawRoundedRect(QRectF(2, 2, 4 * SWATCH - 4, 4 * SWATCH - 4), 8, 8)
    p.end()
    return QIcon(pix)


class PartTicks(QWidget):
    changed = Signal()          # another choice, by hand

    def __init__(self, tip: str = "", key: str | None = None, tune: str = "", parent=None) -> None:
        """`tip`: what the share beside a name is, with {name} and {share} (in per cent); `key`: the setting of the choice; `tune`:
        another name for the *Tune*."""
        super().__init__(parent)
        self._tune_name = tune or label(TUNE)
        self._tip, self._key = tip, key
        self._names: list[str] = []             # of the parts of the song shown …
        self._tune = False                      # … and whether it has a tune
        self._chosen: set[str] | None = None    # None: every part
        saved = QSettings().value(key) if key else None
        if saved is not None and saved != ALL:
            self._chosen = {name for name in str(saved).split(",") if name in (TUNE, *EVERYBODY)}
        row = FlowLayout(self, spacing=10)
        self.all = tick("All", "Tick every part, or none")
        self.all.clicked.connect(self._all_clicked)
        self.tune = tick(self._tune_name)
        self.tune.clicked.connect(self._tune_clicked)
        row.addWidget(self.tune)
        row.addWidget(self.all)
        self.boxes: dict[str, QCheckBox] = {}
        for name in EVERYBODY:
            box = self.boxes[name] = tick(label(name))
            box.setIcon(swatch(COLOURS[name]))
            box.clicked.connect(self._clicked)
            row.addWidget(box)
        self.note = QLabel()
        self.note.setStyleSheet("color: gray;")
        row.addWidget(self.note)
        self.show_parts({})

    def show_parts(self, shares: Mapping[str, float], note: str = "") -> None:
        """The parts of another song, and its `TUNE`, each with its share (NaN: none given); `note`: said beside them, as why there
        are none."""
        self._names, self._tune = [name for name in EVERYBODY if name in shares], TUNE in shares
        for name, box in ((TUNE, self.tune), *self.boxes.items()):
            box.setVisible(name in shares)
            share = shares.get(name, float("nan"))
            known, called = share == share, self._tune_name if name == TUNE else label(name)
            box.setText(f"{called} {100 * share:.0f} %" if known else called)
            box.setToolTip(self._tip.format(name=called, share=f"{100 * share:.0f}") if known else "")
        self.all.setVisible(len(self._names) > 1)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self._show_choice()

    def _here(self) -> list[str]:
        """What can be ticked in this song."""
        return [TUNE, *self._names] if self._tune else self._names

    def ticked(self) -> list[str]:
        """What to show: the tune, then the parts from top to bottom."""
        if self._chosen is None or (self._chosen and not self._chosen.intersection(self._here())):
            return list(self._names)
        return [name for name in self._here() if name in self._chosen]

    def _show_choice(self) -> None:
        on = self.ticked()
        for name in self._names:
            self.boxes[name].setChecked(name in on)
        self.tune.setChecked(TUNE in on)
        parts = len(on) - (TUNE in on)
        self.all.setCheckState(Qt.CheckState.Checked if parts == len(self._names) else
                               Qt.CheckState.PartiallyChecked if parts else Qt.CheckState.Unchecked)

    def _choose(self, chosen: set[str] | None) -> None:
        self._chosen = chosen
        if self._key:
            QSettings().setValue(self._key, ALL if chosen is None else ",".join(sorted(chosen)))
        self._show_choice()
        self.changed.emit()

    def _waiting(self) -> set[str]:
        """What is ticked but not in this song; nothing if none of what is ticked is, as a click then makes a new choice."""
        chosen = self._chosen or set()
        return chosen.difference(self._here()) if chosen.intersection(self._here()) else set()

    def _all_clicked(self) -> None:
        # (whatever the click has made of the box: a third state is only for showing)
        tune = {TUNE}.intersection(self.ticked())
        self._choose(tune if len(self.ticked()) - len(tune) == len(self._names) else None)

    def _tune_clicked(self) -> None:
        on = set(self.ticked())
        if TUNE in on:
            self._choose((on - {TUNE}) | self._waiting() or None)       # (nothing else: every part)
        else:
            self._choose({TUNE} if len(on) == len(self._names) else on | self._waiting() | {TUNE})

    def _clicked(self) -> None:
        here = {name for name in self._names if self.boxes[name].isChecked()}
        tune = {TUNE}.intersection(self.ticked())
        if here and (tune or len(here) < len(self._names)):
            self._choose(here | tune | self._waiting())
        else:
            self._choose(None if here else tune)
