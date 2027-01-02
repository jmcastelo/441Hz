"""What the Mixer panel shows while a walk that mixes parts plays: a slider for each of its lanes (`lane_mixer.LaneMixer`).

A lane is called as in the picture of the walk. Where instruments may take the place of a part, as in *Harmony* and *Tune*, or an added
lane has several players, the row says who plays there now, and wears their colour.
"""

from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..lanes import lane_names, others_may
from .lane_mixer import LaneMixer
from .mixer_rows import MixerRows, scrolled


class LanesPanel(QWidget):
    def __init__(self, mixer: LaneMixer, parent=None):
        super().__init__(parent)
        self.mixer, self.state = mixer, mixer.state
        self.title = QLabel("The lanes of the walk")
        self.full = QPushButton("All at full")
        self.full.setToolTip("Every lane as the walk has it, and none off or alone")
        self.full.clicked.connect(mixer.full)
        self.rows = MixerRows(full="as the walk has it")
        self.rows.moved.connect(lambda lane, gain: mixer.move(lane, gain, self.rows.names))
        self.rows.offClicked.connect(lambda lane, off: mixer.turn_off(lane, off, self.rows.names))
        self.rows.aloneClicked.connect(lambda lane, alone: mixer.leave_alone(lane, alone, self.rows.names))
        self.note = QLabel("Every walk begins with all of them at full", wordWrap=True)
        self.note.setStyleSheet("color: gray;")
        self._lay_out()
        mixer.begun.connect(self._on_walk)
        mixer.changed.connect(self._show_sliders)
        self.state.walkTimeChanged.connect(lambda _t: self._show_now())
        self._on_walk()

    def _lay_out(self) -> None:
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.full)
        layout = QVBoxLayout(self)
        layout.addWidget(scrolled(top, self.rows, self.note))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.rows.panel_size()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._show_now()

    def _on_walk(self) -> None:
        plan = self.mixer.plan
        names, players = (lane_names(), {}) if plan is None else (plan.names, {key: lane.part for key, lane in plan.kinds.items()})
        self.rows.show_rows(self.mixer.rows, names, changing=[lane for lane in names if others_may(lane, names)], players=players)
        self._show_sliders()

    def _show_sliders(self) -> None:
        self.rows.show_sliders(self.mixer.sliders, heard=True)
        self._show_now()

    def _show_now(self) -> None:
        """Where the walk plays."""
        if self.mixer.plan is None or not self.isVisible():
            return
        t = self.state.walk_time
        self.rows.show_levels(self.mixer.levels(t))
        self.rows.show_who(self.mixer.who(t))
