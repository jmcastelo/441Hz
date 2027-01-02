"""The list of the mixes: the ready-made ones and *My own*. One that would change nothing in the song at hand is grey, and says why."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox

from ..mix import MIXES, RECORDED, Sliders

MINE = "My own"         # the mix that was last set by hand
TIPS = {
    RECORDED: "Everything at full: the song as it was recorded",
    "Sing along": "Without the voice: everybody who sings, in the background too",
    "Sing the lead": "Without the lead voice: the backing voices go on, in a song that has them",
    "Without the drums": "Everybody but the drums",
    "Without the bass": "Everybody but the bass",
    "Take the solos": "Whoever leads is off, the singer too: their place is yours",
    "Soloist forward": "Whoever leads is 6 dB louder beside the others",
    "Bass and drums": "Only these two",
    MINE: "The mix that you last set by hand",
}
MISSING = {**dict.fromkeys(("Sing along", "Sing the lead"), "nobody sings in this song"), "Without the drums": "this song has no drums",
           "Without the bass": "this song has no bass", "Bass and drums": "this song has neither",
           **dict.fromkeys(("Take the solos", "Soloist forward"), "it is not known who leads in this song")}


class MixChoice(QComboBox):
    chosen = Signal(str)        # by hand

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)        # (the wheel is the panel's, and Space is the player's)
        self.setToolTip("Ready-made mixes, and your own: moving a slider of any of them makes it yours")
        self.setAccessibleName("Mix")
        self.addItems(list(TIPS))
        self.activated.connect(lambda row: self.chosen.emit(self.itemText(row)))

    def show_mix(self, mix: str, own: Sliders, rows: Sequence[str]) -> None:
        """The one in force, and which can be chosen in a song with these `rows`."""
        for i, name in enumerate(TIPS):
            does = name == RECORDED or (own if name == MINE else MIXES[name]).changes(rows)
            self.model().item(i).setEnabled(does)
            self.setItemData(i, TIPS[name] if does else f"Changes nothing here: {self.why_not(name, own)}", Qt.ItemDataRole.ToolTipRole)
        self.setCurrentIndex(self.findText(mix))

    @staticmethod
    def why_not(mix: str, own: Sliders) -> str:
        """Why a mix changes nothing in a song in which it does not."""
        if mix == MINE:
            return "you have not set one yet" if own == Sliders() else "what you set is for parts that this song does not have"
        return MISSING[mix]

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.ignore()          # it scrolls the panel, and changes no mix by accident

