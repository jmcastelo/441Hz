"""Who plays in a patchwork of parts: a form with a tick for every part and instrument that may carry the harmony, the tune or
the drums, and how many of the walk's songs have each.

`BandForm` holds the three walk options (`mix_harmony`, `mix_tune`, `mix_drums`) as ticks. An instrument that no song of the
walk has is greyed, and keeps its tick for other songs. Somebody has to carry the harmony: its last tick stays.
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QLabel, QWidget

from ..analysis.parts import label
from ..parts.instruments import INSTRUMENTS
from ..parts_walk import OWN_PARTS, SOURCES
from ..walk import WalkOptions

LANES = {"mix_harmony": "rest", "mix_tune": "voice", "mix_drums": "drums"}      # option → the lane whose sources it lists
HEADINGS = {"mix_harmony": "Harmony", "mix_tune": "Tune", "mix_drums": "Drums"}
TIPS = {
    "mix_harmony": "{} may carry the harmony, the chords under the tune, wherever it plays nearly all the time",
    "mix_tune": "{} may carry the tune, wherever it leads its own song",
    "mix_drums": "{} may take the place of the drums"}
SOMEBODY = "Somebody has to carry the harmony."


class BandForm(QWidget):
    changed = Signal()          # a tick by hand
    said = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ticks: dict[str, dict[str, QCheckBox]] = {option: {} for option in LANES}
        self.names: dict[str, QLabel] = {}
        self.counts: dict[str, QLabel] = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(1)
        middle, right = Qt.AlignmentFlag.AlignHCenter, Qt.AlignmentFlag.AlignRight
        for k, heading in enumerate((*HEADINGS.values(), "Songs"), 1):
            grid.addWidget(QLabel(heading), 0, k, right if heading == "Songs" else middle)
        for row, source in enumerate((*OWN_PARTS.values(), *INSTRUMENTS), 1):
            self.names[source] = QLabel(label(source))
            grid.addWidget(self.names[source], row, 0)
            for column, (option, lane) in enumerate(LANES.items(), 1):
                if source in SOURCES[lane]:
                    box = self.ticks[option][source] = QCheckBox()
                    box.setToolTip(TIPS[option].format(label(source)))
                    box.toggled.connect(lambda _on, option=option, box=box: self._ticked(option, box))
                    grid.addWidget(box, row, column, middle)
            if source in INSTRUMENTS:
                self.counts[source] = QLabel()
                self.counts[source].setToolTip("How many of the walk's songs have it, among those whose instruments have been separated")
                grid.addWidget(self.counts[source], row, len(LANES) + 1, right)
        grid.setColumnStretch(len(LANES) + 2, 1)
        self.show_band(OWN_PARTS)

    def band(self) -> dict[str, str]:
        """The ticks as walk options."""
        return {option: ",".join(source for source, box in boxes.items() if box.isChecked()) for option, boxes in self.ticks.items()}

    def show_band(self, options: Mapping[str, str]) -> None:
        """Tick those these options name; no edit. What is no source of a lane is left out, and if nobody is left for the harmony
        the rest carries it."""
        for option, boxes in self.ticks.items():
            wanted = set(options[option].split(",")) & set(boxes)
            if option == "mix_harmony" and not wanted:
                wanted = {OWN_PARTS[option]}
            for source, box in boxes.items():
                box.blockSignals(True)
                box.setChecked(source in wanted)
                box.blockSignals(False)

    def count(self, songs: Mapping[str, int]) -> None:
        """How many songs of the walk have each instrument; one that none has is greyed."""
        for source, count in self.counts.items():
            n = songs.get(source, 0)
            count.setText(str(n))
            for widget in (self.names[source], count, *(boxes[source] for boxes in self.ticks.values() if source in boxes)):
                widget.setEnabled(n > 0)

    def _ticked(self, option: str, box: QCheckBox) -> None:
        if option == "mix_harmony" and not any(b.isChecked() and b.isEnabled() for b in self.ticks[option].values()):
            box.blockSignals(True)
            box.setChecked(True)
            box.blockSignals(False)
            self.said.emit(SOMEBODY)
        else:
            self.changed.emit()


def band_in(options: WalkOptions) -> dict[str, str]:
    """Who plays, of a walk's options."""
    return {option: getattr(options, option) for option in LANES}
