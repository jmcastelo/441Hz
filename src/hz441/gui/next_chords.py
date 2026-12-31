"""Which chord may come next, for who writes some in the strip of wishes (`chords_editor`; M57): what mostly comes after the last one in the walk's
songs, the most frequent first. A click adds it as a bar of its own; the button before it plays both, one after the other, from a song.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QToolButton, QWidget

from ..analysis.chord_habits import Next
from ..analysis.harmony import chord_name
from .chord_examples import ChordExamples, HearButton

SHOWN, A_LINE = 6, 3


class NextChords(QWidget):
    chosen = Signal(int)            # a chord (`harmony`)

    def __init__(self, examples: ChordExamples, parent=None):
        super().__init__(parent)
        self.nexts: Sequence[Next] = ()
        self.hears, self.adds = [HearButton(examples, self) for _ in range(SHOWN)], [QToolButton(self) for _ in range(SHOWN)]
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(0)
        grid.setVerticalSpacing(2)
        for i, (hear, add) in enumerate(zip(self.hears, self.adds)):
            add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            add.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            add.clicked.connect(lambda _on, i=i: self.chosen.emit(self.nexts[i].chord))
            line, column = divmod(i, A_LINE)
            grid.addWidget(hear, line, 2 * column)
            grid.addWidget(add, line, 2 * column + 1)
            grid.setColumnStretch(2 * column + 1, 1)

    def use(self, examples: ChordExamples) -> None:
        for hear in self.hears:
            hear.use(examples)

    def show_after(self, chord: int, nexts: Sequence[Next]) -> None:
        self.nexts, last = nexts[:SHOWN], chord_name(chord, short=True)
        for i, (hear, add) in enumerate(zip(self.hears, self.adds)):
            there = i < len(self.nexts)
            add.setVisible(there)
            if there:
                one = self.nexts[i]
                name = chord_name(one.chord, short=True)
                hear.play(f"{last} {name}")
                add.setText(f"{name}  {100 * one.share:.0f} %")
                add.setToolTip(f"After {last} comes {name} {100 * one.share:.0f} times in a hundred, in {one.songs} song{'s' * (one.songs > 1)}. Click: a bar of it at the end")
            hear.setVisible(there and hear.examples.can)
