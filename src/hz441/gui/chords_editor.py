"""The chords of a mark in the strip of wishes (`wish_card`): written by hand (`written_chords`), or taken from a list of rounds or from a song.

Whatever is chosen is written into the field, where it can be changed. Beneath it is what it means: how many bars, that they come again and again, and
in which key they sound; and which chord mostly comes after the last one (`next_chords`). All of it can be heard (`chord_examples`).
"""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QComboBox, QGridLayout, QLabel, QLineEdit, QSizePolicy, QWidget

from ..analysis.harmony import NONE, chord_name
from ..analysis.song_rounds import LENGTHS
from ..wish_words import HEARD_OFTEN, KEYS, clock
from ..wishes import Mark
from ..written_chords import MOST as MOST_BARS
from ..written_chords import read, sounding, tidy, written
from .chord_examples import ChordExamples, HearButton
from .next_chords import NextChords
from .picker import PickerCombo
from .walk_chords import SongChords, WalkChords

MOST = 60                   # rounds in the list
WIDE = 34                   # letters: how wide the field and the lists are
CHOOSE = "Choose…"


class ChordsEditor(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text, self.words = QLineEdit(), QLabel()
        self.rounds, self.songs, self.parts = PickerCombo(), PickerCombo(), QComboBox()
        self.parts_label, self.next_label = QLabel("its"), QLabel()
        self.examples = ChordExamples()
        self.hear, self.next, self.heard = HearButton(self.examples), NextChords(self.examples), QLabel()
        self.text.setPlaceholderText("C F C G")
        self.text.setToolTip("A chord for each bar: C F C G. Bars that are divided: C | Am F | G. A dash is a bar in which anything may sound.\n"
                             "Written as if in C major or A minor; the row Key says in which key they sound")
        for words in (self.words, self.heard):
            words.setWordWrap(True)
            words.setTextFormat(Qt.TextFormat.PlainText)
        self.heard.setStyleSheet("color: gray;")
        self.rounds.setToolTip("Chords that go round in songs, those of most songs first")
        self.songs.setToolTip("The chords of a song of the walk")
        self.parts.setToolTip("What goes round in it, and its sections as the portrait shows them")
        wide = WIDE * self.fontMetrics().averageCharWidth()
        for widget in (self.text, self.words, self.next, self.rounds, self.songs, self.parts, self.heard):
            widget.setFixedWidth(wide)
        for box in (self.rounds, self.songs, self.parts):
            box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        for line, (name, widget) in enumerate(((QLabel("Chords"), self.text), (QLabel(), self.words), (self.next_label, self.next), (QLabel("A round"), self.rounds),
                                               (QLabel("From a song"), self.songs), (self.parts_label, self.parts), (QLabel(), self.heard))):
            grid.addWidget(name, line, 0)
            grid.addWidget(widget, line, 1)
        grid.addWidget(self.hear, 0, 2)
        self._written, self._key, self._song = "C F C G", None, -1
        self.known = WalkChords(parent=self)
        self.text.editingFinished.connect(self._typed)
        self.text.textEdited.connect(self._typing)
        self.rounds.currentIndexChanged.connect(lambda _i: self._chosen(self.rounds))
        self.parts.currentIndexChanged.connect(lambda _i: self._chosen(self.parts))
        self.songs.currentIndexChanged.connect(self._song_chosen)
        self.next.chosen.connect(self._add)
        self.heard.hide()

    def offer(self, known: WalkChords, examples: ChordExamples | None = None) -> None:
        """Where the rounds and the songs come from, and what plays some chords."""
        self.known = known
        known.changed.connect(self._fill)
        if examples is not None:
            self.examples = examples
            self.hear.use(examples)
            self.next.use(examples)
            examples.changed.connect(self._show_heard)
            self._show_next()

    # --- the mark -----------------------------------------------------------------------------

    def show_mark(self, mark: Mark, key: int | None) -> None:
        """`key`: that in which its chords sound, if it is known."""
        self._written, self._key = str(mark.value), key
        self.text.setText(self._written)
        self._tell()
        self.examples.said = ""
        self._show_heard()
        self.known.refresh()
        self._fill()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Nobody writes chords any more: nor are they heard."""
        super().hideEvent(event)
        self.examples.stop()

    def read(self) -> dict:
        return {"value": self._written}

    def _typed(self) -> None:
        """What was written counts if it can be read."""
        try:
            text = tidy(self.text.text())
        except ValueError:
            return
        self._say(text)

    def _typing(self, text: str) -> None:
        try:
            self._tell(tidy(text))
        except ValueError as why:
            self.words.setText(f"{str(why)[0].upper()}{str(why)[1:]}")

    def _say(self, text: str) -> None:
        self.text.setText(text)
        new, self._written = text != self._written, text
        self._tell()
        self._mark_choice()
        self._show_next()
        if new:
            self.changed.emit()

    def _tell(self, text: str | None = None) -> None:
        text = text or self._written
        bars = len(read(text))
        said = f"{bars} bar{'s' * (bars > 1)}, again and again. "
        said += "They sound in the key that suits the walk's songs best, unless the row Key says which" if self._key is None else (
            f"They sound in {KEYS[self._key]}" + (f": {sounding(text, self._key)}" if self._key else ""))
        self.words.setText(said)

    # --- what comes next, and how it sounds ------------------------------------------------------

    def _show_next(self) -> None:
        """What mostly comes after the last chord."""
        self.hear.play(self._written)
        last = next((bar[-1] for bar in reversed(read(self._written)) if bar[-1] != NONE), NONE)
        nexts = self.known.habits.get(last, []) if len(read(self._written)) < MOST_BARS else []
        self.next_label.setText(f"After {chord_name(last, short=True)}")
        self.next_label.setVisible(bool(nexts))
        self.next.setVisible(bool(nexts))
        self.next.show_after(last, nexts)

    def _add(self, chord: int) -> None:
        self._say(written([*read(self._written), (chord,)]))

    def _show_heard(self) -> None:
        self.heard.setText(self.examples.said)
        self.heard.setVisible(bool(self.examples.said))

    # --- the lists ----------------------------------------------------------------------------

    def _fill(self) -> None:
        """The lists, with what is known by now."""
        known, songs = self.known.rounds, self.known.songs
        with QSignalBlocker(self.rounds), QSignalBlocker(self.songs):
            self.rounds.clear()
            self.rounds.add("Reading the songs' chords…" if known is None else CHOOSE)
            for text, said in HEARD_OFTEN.items():
                self.rounds.add(f"{text} – {said}", text, ("Known to many",))
            for bars in LENGTHS:
                for one in [one for one in known or () if one.bars == bars][:MOST // len(LENGTHS)]:
                    self.rounds.add(f"{one.text} – {one.songs} song{'s' * (one.songs > 1)}", one.text, (f"In the walk's songs: {bars} bars",))
            self.songs.clear()
            self.songs.add(CHOOSE, -1)
            for one in songs:
                self.songs.add(f"{one.title} – {one.artist}", one.track_id, (one.artist or "?",), one.title)
            self.songs.setCurrentIndex(max(0, self.songs.findData(self._song)))
        self.songs.setEnabled(bool(songs))
        self._show_song()
        self._mark_choice()
        self._show_next()

    def _song_chosen(self, _index: int) -> None:
        self._song = self.songs.currentData()
        self._show_song()

    def _show_song(self) -> None:
        """What a song plays; nothing as long as none is chosen."""
        there = self.songs.currentData()
        chosen = there is not None and there >= 0
        found: SongChords | None = self.known.song(there) if chosen else None
        with QSignalBlocker(self.parts):
            self.parts.clear()
            self.parts.addItem("Reading its chords…" if found is None else CHOOSE if found.rounds or found.sections else "No chords are known of it")
            for one in found.rounds if found else ():
                self.parts.addItem(f"Round: {one.text}", one.text)
            for part in found.sections if found else ():
                self.parts.addItem(f"{part.letter} {clock(part.start)}–{clock(part.end)}: {part.text}", part.text)
        self.parts.setVisible(chosen)
        self.parts_label.setVisible(chosen)

    def _chosen(self, box: QComboBox) -> None:
        if (text := box.currentData()) is not None:
            self._say(text)

    def _mark_choice(self) -> None:
        """A list shows its choice as long as that is what is written."""
        for box in (self.rounds, self.parts):
            if box.currentData() != self._written:
                with QSignalBlocker(box):
                    box.setCurrentIndex(max(0, box.findData(self._written)))
