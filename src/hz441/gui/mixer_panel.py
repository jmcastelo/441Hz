"""The Mixer panel (M53): a slider for each part of the song at hand, to hear it softer, louder, off or alone.

It shows the song that Play acts on, as the bar does. The rows are pale while something else than the mix is heard, and moving any
of them chooses it (`mixer.Mixer`). The bars under the sliders show how loud each part is in what is heard, where the playhead is.
Above them, the list of the mixes, and *Save WAV…*.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QSize
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..analysis.parts import label
from ..mix import RECORDED, Loudness
from .mix_choice import MINE, MixChoice
from .mixer import Mixer
from .mixer_rows import MixerRows
from .player import MIX

NOTHING_SEPARATED = "No song has been separated into its parts yet: Music → Separate into parts…"
NOT_SEPARATED = "This song has not been separated into its parts: it is heard whole"
NO_SONG = "No song"
FOLDER = "mixer/save_dir"       # the setting: where the last mix was saved


class MixerPanel(QWidget):
    def __init__(self, mixer: Mixer, parent=None):
        super().__init__(parent)
        self.mixer, self.player, self.state = mixer, mixer.player, mixer.state
        self.track = -1                             # the song whose rows are shown
        self.loudness: Loudness | None = None       # … and how loud they are, if it has been separated
        self._late = True                           # to be looked at again, once seen

        self.choice = MixChoice()
        self.choice.chosen.connect(mixer.choose)
        self.recorded = QPushButton("As recorded")
        self.recorded.setToolTip("Every slider at full, and nothing off or alone: the song as it was recorded. Your own mix stays in "
                                 "the list")
        self.recorded.clicked.connect(lambda: mixer.choose(RECORDED))
        self.save = QPushButton("Save WAV…")
        self.save.setToolTip("Write the whole song as mixed to a file")
        self.save.clicked.connect(self._ask_where)
        self.saved = QLabel(wordWrap=True)          # what became of it
        self.saved.setStyleSheet("color: gray;")
        mixer.writer.done.connect(self._on_saved)
        self.rows = MixerRows()
        self.rows.moved.connect(lambda part, gain: mixer.move(part, gain, self.rows.names))
        self.rows.offClicked.connect(lambda part, off: mixer.turn_off(part, off, self.rows.names))
        self.rows.aloneClicked.connect(lambda part, alone: mixer.leave_alone(part, alone, self.rows.names))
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
        self.top.addWidget(self.choice)
        self.top.addStretch(1)
        self.top.addWidget(self.recorded)
        self.top.addWidget(self.save)
        inside = QWidget()
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self.top)
        column.addWidget(self.rows)
        column.addWidget(self.note)         # (below, so that the rows stay where they are when it changes)
        column.addWidget(self.saved)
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
        if self.player.at_hand != self.track:
            self.saved.clear()              # (that was another song)
        self._late, self.track, self.loudness = False, self.player.at_hand, None
        parts, recipe = self.state.project.parts, self.mixer.recipe(self.track)
        if recipe is not None:
            try:
                self.loudness = Loudness(*recipe.players())
            except (OSError, ValueError, KeyError):         # removed meanwhile, or damaged
                pass
        self.rows.show_rows(self.loudness.rows if self.loudness is not None else ())
        for widget in (self.choice, self.recorded, self.save, self.rows):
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
        mix, own = self.mixer.mix, self.mixer.own
        self.choice.show_mix(mix, own, self.loudness.rows)
        self.rows.show_sliders(self.mixer.sliders, self._heard == MIX)
        self._gains = self.mixer.gains(self._heard, self.loudness.names, self.loudness.rows)
        if self._heard != MIX:
            heard = label(self._heard).lower() if self._heard else "the whole song"
            self.note.setText(f"Heard now: {heard}. Choose a mix or move a slider to hear it")
        elif mix not in (RECORDED, MINE) and not self.mixer.sliders.changes(self.loudness.rows):
            self.note.setText(f"{mix} changes nothing here: {self.choice.why_not(mix, own)}")
        else:
            self.note.clear()
        self._show_levels()

    def _show_levels(self) -> None:
        """Where the playhead is, if it is in this song."""
        if self._late or self.loudness is None or not self.isVisible():
            return
        here, at, leading = self.state.current_track == self.track, self.state.position, self.loudness.leading
        self.rows.show_levels(self.loudness.at(at, *self._gains) if here else {})
        self.rows.show_leader(leading.who(at) if here and leading is not None else None, here)

    # --- as a file -----------------------------------------------------------------------------

    def suggested(self) -> str:
        """A name for the file: the song's, and the mix."""
        song, mix = self.state.label(self.track).replace("/", "-"), "my mix" if self.mixer.mix == MINE else self.mixer.mix
        return str(Path(str(QSettings().value(FOLDER, str(Path.home())))) / f"{song} ({mix}).wav")

    def _ask_where(self) -> None:
        track = self.track          # (another song may come while the dialogue is open)
        path, _ = QFileDialog.getSaveFileName(self, "Save the mix", self.suggested(), "WAV audio (*.wav)")
        if path:
            QSettings().setValue(FOLDER, str(Path(path).parent))
            self.save_to(path, track)

    def save_to(self, path: str, track: int) -> None:
        wrong = self.mixer.save(path, track)
        self.save.setEnabled(not self.mixer.writer.busy)
        self.saved.setText(wrong or f"Saving {Path(path).name}…")

    def _on_saved(self, path: str, error: str) -> None:
        self.save.setEnabled(True)
        self.saved.setText(f"Could not save: {error}" if error else f"Saved {path}")
