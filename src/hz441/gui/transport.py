"""Play/pause, seek slider, time and current track."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QToolButton, QWidget

from .player import Player
from .persist import remember
from .state import AppState


def fmt(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Transport(QWidget):
    def __init__(self, state: AppState, player: Player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.duration = 0.0

        self.play = QPushButton()
        self.play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.play.setEnabled(False)
        self.play.setShortcut(Qt.Key.Key_Space)
        self.play.setToolTip("Play / pause (Space)")

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.time = QLabel("0:00 / 0:00")
        self.title = QLabel("No track")
        self.title.setMinimumWidth(200)

        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setFixedWidth(90)
        self.volume.setToolTip("Volume")
        remember(self.volume, "volume")
        player.set_volume(self.volume.value() / 100.0)

        self.layout_ = layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.addWidget(self.play)
        layout.addWidget(self.title)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.time)
        layout.addWidget(QLabel("Vol"))
        layout.addWidget(self.volume)

        self.play.clicked.connect(player.toggle)
        self.slider.sliderReleased.connect(lambda: player.seek(self.slider.value() / 10.0))
        # Paused (or a song only cued), dragging moves the playhead along; playing, it seeks on release.
        self.slider.sliderMoved.connect(lambda v: None if player.playing else player.seek(v / 10.0))
        self.volume.valueChanged.connect(lambda v: player.set_volume(v / 100.0))
        player.playingChanged.connect(self._on_playing)
        player.durationChanged.connect(self._on_duration)
        state.positionChanged.connect(self._on_position)
        state.currentTrackChanged.connect(lambda _t: self._on_track())
        state.focusChanged.connect(lambda _t: self._on_track())

    def add_toggle(self, action: QAction) -> QToolButton:
        """A button for a checkable action (the shadow voice), before the volume."""
        button = QToolButton()
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.layout_.insertWidget(self.layout_.indexOf(self.volume) - 1, button)
        return button

    def _on_track(self) -> None:
        """The title names what Play acts on: the playing song, else the focused one."""
        playing = self.player.playing
        tid = self.state.current_track if playing or self.state.focus < 0 else self.state.focus
        self.play.setEnabled(tid >= 0)
        self.title.setText(self.state.label(tid) if tid >= 0 else "No song")
        self.title.setToolTip(self.title.text())

    def _on_duration(self, seconds: float) -> None:
        self.duration = seconds
        self.slider.setRange(0, int(seconds * 10))

    def _on_position(self, seconds: float) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(int(seconds * 10))
        # The Audition board drives the position of songs the player has not loaded: no duration then.
        loaded = self.duration > 0 and self.state.current_track == self.player.loaded_track
        self.time.setText(f"{fmt(seconds)} / {fmt(self.duration)}" if loaded else fmt(seconds))

    def _on_playing(self, playing: bool) -> None:
        self._on_track()
        icon = QStyle.StandardPixmap.SP_MediaPause if playing else QStyle.StandardPixmap.SP_MediaPlay
        self.play.setIcon(self.style().standardIcon(icon))
