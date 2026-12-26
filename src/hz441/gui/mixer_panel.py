"""The Mixer panel (M53): a slider for each part of the song at hand, to hear it softer, louder, off or alone.

It shows the song that Play acts on, as the bar does. The rows are pale while something else than the mix is heard, and moving any
of them chooses it (`mixer.Mixer`). The bars under the sliders show how loud each part is in what is heard, where the playhead is.
"""

from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..analysis.parts import label
from ..mix import Loudness, player_levels
from .mixer import Mixer
from .mixer_rows import MixerRows
from .player import MIX

NOTHING_SEPARATED = "No song has been separated into its parts yet: Music → Separate into parts…"
NOT_SEPARATED = "This song has not been separated into its parts: it is heard whole"
NO_SONG = "No song"


class MixerPanel(QWidget):
    def __init__(self, mixer: Mixer, parent=None):
        super().__init__(parent)
        self.mixer, self.player, self.state = mixer, mixer.player, mixer.state
        self.track = -1                             # the song whose rows are shown
        self.loudness: Loudness | None = None       # … and how loud they are, if it has been separated
        self._late = True                           # to be looked at again, once seen

        self.recorded = QPushButton("As recorded")
        self.recorded.setToolTip("Every slider at full, and nothing off or alone: the song as it was recorded")
        self.recorded.clicked.connect(mixer.as_recorded)
        self.rows = MixerRows()
        self.rows.moved.connect(lambda part, gain: mixer.move(part, gain, self.rows.names))
        self.rows.offClicked.connect(mixer.turn_off)
        self.rows.aloneClicked.connect(mixer.leave_alone)
        self.note = QLabel(wordWrap=True)
        self.note.setStyleSheet("color: gray;")
        self._lay_out()

        mixer.changed.connect(self._show_sliders)
        self.player.partChanged.connect(self._show_sliders)
        for signal in (self.player.playingChanged, self.state.currentTrackChanged, self.state.focusChanged):
            signal.connect(lambda *_: self._on_song())
        self.state.libraryChanged.connect(self._on_library)     # (also when parts are made or removed)
        self.state.positionChanged.connect(lambda _s: self._show_levels())

    def _lay_out(self) -> None:
        self.top = QHBoxLayout()
        self.top.addStretch(1)
        self.top.addWidget(self.recorded)
        inside = QWidget()
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self.top)
        column.addWidget(self.rows)
        column.addWidget(self.note)         # (below, so that the rows stay where they are when it changes)
        column.addStretch(1)
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(inside)
        for ground in (inside, scroll.viewport()):
            ground.setAutoFillBackground(False)         # that of the panel, all over
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(max(360, self.rows.sizeHint().width() + 40), 400)      # (with the margins, and a scroll bar)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if self._late:
            self._read()

    # --- the song ----------------------------------------------------------------------------

    def _on_song(self) -> None:
        if self.player.at_hand != self.track:
            self._on_library()

    def _on_library(self) -> None:
        self._late = True
        if self.isVisible():
            self._read()

    def _read(self) -> None:
        """The rows of the song at hand."""
        self._late, self.track, self.loudness = False, self.player.at_hand, None
        parts = self.state.project.parts
        if self.mixer.recipe(self.track) is not None:
            try:
                self.loudness = Loudness(*player_levels(parts, self.track))
            except (OSError, ValueError, KeyError):         # removed meanwhile, or damaged
                pass
        self.rows.show_rows(self.loudness.rows if self.loudness is not None else ())
        for widget in (self.rows, self.recorded):
            widget.setVisible(self.loudness is not None)
        self._why = NO_SONG if self.track < 0 else NOT_SEPARATED if parts.ids() else NOTHING_SEPARATED
        self._show_sliders()

    # --- what is shown of it -------------------------------------------------------------------

    def _show_sliders(self) -> None:
        if self._late:
            return
        if self.loudness is None:
            self.note.setText(self._why)
            return
        self._heard = self.player.heard_part(self.track)
        self.rows.show_sliders(self.mixer.sliders, self._heard == MIX)
        self._gains = self.mixer.gains(self._heard, self.loudness.names, self.loudness.rows)
        self.note.setText("" if self._heard == MIX else
                          f"Heard now: {label(self._heard).lower() if self._heard else 'the whole song'}. Move a slider to hear your mix")
        self._show_levels()

    def _show_levels(self) -> None:
        """Where the playhead is, if it is in this song."""
        if self._late or self.loudness is None or not self.isVisible():
            return
        here = self.state.current_track == self.track
        self.rows.show_levels(self.loudness.at(self.state.position, self._gains) if here else {})
