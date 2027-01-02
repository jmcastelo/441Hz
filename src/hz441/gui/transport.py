"""Play/pause, seek slider, time, current track, and what is heard of it: the whole song, my mix, or one part."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QToolButton, QWidget

from ..analysis.parts import from_top, label
from .player import MIX, Player
from .persist import remember
from .state import AppState


def fmt(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Transport(QWidget):
    mixChosen = Signal()            # *My mix*, by hand: the mixer is wanted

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

        self.part = QComboBox()                 # hidden until a song has been separated into parts
        self.part.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._list_parts(())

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
        layout.addWidget(self.part)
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
        self.part.activated.connect(self._choose_part)
        player.partChanged.connect(self._show_part)
        state.libraryChanged.connect(self._on_parts)      # (also when parts are made or removed)
        self._on_parts()

    def add_toggle(self, action: QAction) -> QToolButton:
        """A button for a checkable action (the shadow voice), before the volume."""
        button = QToolButton()
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.layout_.insertWidget(self.layout_.indexOf(self.volume) - 1, button)
        return button

    def _on_track(self) -> None:
        """The title names what Play acts on."""
        tid = self.player.at_hand
        self.play.setEnabled(tid >= 0)
        self.title.setText(self.state.label(tid) if tid >= 0 else "No song")
        self.title.setToolTip(self.title.text())
        self._show_part()

    def _on_parts(self) -> None:
        self.part.setVisible(bool(self.state.project.parts.ids()))
        self._show_part()

    def _list_parts(self, own: tuple[str, ...]) -> None:
        """The whole song, my mix of its parts, each of them and, under the voice and the rest, its `own`: voices and instruments."""
        self._own = own
        self.part.clear()
        self.part.addItem("Whole song", "")
        self.part.addItem("My mix", MIX)
        for name in from_top(own):
            self.part.addItem(("    " if name in own else "") + label(name), name)

    def _choose_part(self) -> None:
        part = self.part.currentData()
        self.player.set_part(part)
        self._show_part()
        if part == MIX:
            self.mixChosen.emit()

    def _show_part(self) -> None:
        """The part heard of the song Play acts on; a song that has not been separated is heard whole."""
        if self.part.isHidden():
            return
        tid = self.player.at_hand
        parts = self.state.project.parts
        separated = tid >= 0 and parts.exists(tid)
        instruments, voices = (parts.instruments(tid), parts.voices(tid)) if separated else ((), ())
        if (*voices, *instruments) != self._own:
            self._list_parts((*voices, *instruments))
        self.part.setEnabled(separated)
        self.part.setCurrentIndex(self.part.findData(self.player.heard_part(tid)))
        one = ["one part", *["one instrument"] * bool(instruments), *["the lead or the backing voices"] * bool(voices)]
        self.part.setToolTip(f"Hear {' or '.join(one)} in place of the song, or your own mix "
                             "of them (Mixer), from the same moment on" if separated else
                             "This song has not been separated into parts: it is heard whole")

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
