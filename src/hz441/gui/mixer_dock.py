"""The Mixer panel: the sliders of what is heard. Those of a song (`MixerPanel`), or, once a walk that mixes parts plays, those of
its lanes (`LanesPanel`), until something else does.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QStackedWidget

from .lanes_panel import LanesPanel
from .mixer_panel import MixerPanel


class MixerDock(QStackedWidget):
    def __init__(self, song: MixerPanel, lanes: LanesPanel, walking: Callable[[], bool], parent=None):
        """`walking`: whether the walk plays now."""
        super().__init__(parent)
        self.song, self.lanes = song, lanes
        self.addWidget(song)
        self.addWidget(lanes)
        state = song.state
        state.soundStarted.connect(lambda source: self.show_lanes() if source == "walk" else self.show_song())
        state.focusChanged.connect(lambda *_: None if walking() else self.show_song())      # (Play acts on that song now)
        lanes.mixer.begun.connect(lambda: lanes.mixer.plan is None and self.show_song())

    def show_song(self) -> None:
        self.setCurrentWidget(self.song)

    def show_lanes(self) -> None:
        """Those of the walk, if it is one that mixes parts."""
        self.setCurrentWidget(self.song if self.lanes.mixer.plan is None else self.lanes)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.currentWidget().sizeHint()
