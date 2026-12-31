"""Hearing some chords in a song of the walk (`gui.chord_examples`, M57), from the card of a mark of chords: which chord may come next
(`gui.next_chords`), and the buttons that play. Real clicks; where the places are found: `test_chord_habits.py`."""

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QStyle

from helpers import click, said
from hz441.analysis.chord_habits import Example, Next
from hz441.gui.chord_examples import NONE_PLAY, ChordExamples
from hz441.gui.walk_chords import SongChords, SongName, WalkChords
from hz441.wishes import Mark, Row
from hz441.written_chords import MOST, chord
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import lanes, settle  # noqa: F401 - fixture
from test_wish_strip import card, strip, typed  # noqa: F401 - fixtures

FEW = Row("chords", (Mark(20, "C G Am F"),))
HABITS = {chord(name): [Next(chord(after), share, songs) for after, share, songs in found] for name, found in {
    "F": [("C", 0.33, 40), ("G", 0.24, 30), ("Am", 0.08, 1)],
    "G": [("C", 0.4, 9), ("F", 0.2, 8), ("Am", 0.1, 7), ("Dm", 0.08, 6), ("Em", 0.05, 5), ("E", 0.04, 4), ("D", 0.03, 3)]}.items()}
PLACES = {"C G Am F": [Example(7, 31.0, 39.0, 9, 0.9), Example(8, 5.0, 13.0, 0, 0.7)], "F C": [Example(8, 61.0, 65.0, 3, 0.8)], "F G": []}


class Sound(QObject):
    """In place of the sound: what it is asked to play."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.playing, self.played = False, []

    def play(self, song, path, start, end):
        self.playing = True
        self.played.append((song, path, start, end))
        self.changed.emit()

    def pause(self):
        if self.playing:
            self.playing = False
            self.changed.emit()


class Known(WalkChords):
    """What is known of the songs, or `late`: what is still being looked for."""

    def __init__(self):
        super().__init__()
        self.habits, self.rounds, self.late = HABITS, [], set()
        self.songs = [SongName(7, "Radiohead", "Creep")]
        self._of = {7: SongChords([], [])}

    def examples(self, text):
        return None if text in self.late else PLACES.get(text, [])


@pytest.fixture
def heard(app):  # noqa: F811
    made = ChordExamples(Known(), Sound(), lambda tid: f"{tid}.ogg")
    made.told = said(made.changed)
    return made


@pytest.fixture
def chords(card, strip, heard):  # noqa: F811
    """The editor in the card of the mark C G Am F."""
    strip.card.chords.offer(heard.known, heard)
    return card(FEW).chords


def value(strip):  # noqa: F811
    return strip.wishes.row("chords").marks[0].value


def drawn(button):
    return button.icon().pixmap(16).toImage()


# --- what plays --------------------------------------------------------------------------------------------


def test_a_place_is_played_and_named(heard):
    """The song's own key, and what the chords are there."""
    heard.toggle("C G Am F")
    assert heard.sound.played == [(7, "7.ogg", 31.0, 39.0)] and heard.text == "C G Am F" and heard.told
    assert heard.said == "The harmony of Creep – Radiohead, 0:31: there A E F♯m D, in A / F♯m"


def test_asked_again_another_song_plays_it(heard):
    """Once it is over, or stopped; after the last one the first."""
    for song in (7, 8, 7):
        heard.toggle("C G Am F")
        assert heard.sound.played[-1][0] == song and heard.sound.playing
        heard.toggle("C G Am F")
        assert heard.text == "" and not heard.sound.playing
    heard.toggle("C G Am F")
    heard.sound.pause()                                             # (it is over)
    assert heard.text == "" and heard.said.startswith("The harmony of #8, 0:05")
    heard.toggle("C G Am F")
    assert heard.sound.played[-1][0] == 7


def test_others_in_place_of_those_that_sound(heard):
    heard.toggle("C G Am F")
    heard.toggle("F C")
    assert heard.text == "F C" and heard.sound.playing and [song for song, *_ in heard.sound.played] == [7, 8]


def test_nobody_plays_them(heard):
    heard.toggle("F G")
    assert heard.said == NONE_PLAY and heard.text == "" and not heard.sound.played


def test_a_song_whose_harmony_is_gone(heard):
    """Its parts were removed: the next one plays."""
    heard._file = lambda tid: None if tid == 7 else "8.ogg"
    heard.toggle("C G Am F")
    assert heard.sound.played == [(8, "8.ogg", 5.0, 13.0)]
    heard.stop()
    heard._file = lambda _tid: None
    heard.toggle("C G Am F")
    assert heard.said == NONE_PLAY and len(heard.sound.played) == 1


def test_the_next_after_one_that_is_gone(heard, monkeypatch):
    """It is left out each time, and the others take turns."""
    monkeypatch.setitem(PLACES, "C G Am F", [Example(song, 1.0, 9.0, 0, 0.9) for song in (4, 5, 6, 7)])
    heard._file = lambda tid: None if tid == 5 else f"{tid}.ogg"
    for _ in range(5):
        heard.toggle("C G Am F")
        heard.stop()
    assert [song for song, *_ in heard.sound.played] == [4, 6, 7, 4, 6]


def test_a_place_that_is_still_looked_for(heard):
    """It plays as soon as it is found; not if it was stopped meanwhile."""
    for stopped in (False, True):
        heard.known.late = {"F C"}
        heard.toggle("F C")
        assert heard.text == "F C" and heard.said.startswith("Looking for") and not heard.sound.playing
        if stopped:
            heard.toggle("F C")
        heard.known.late = set()
        heard.known.changed.emit()
        assert heard.sound.playing != stopped and len(heard.sound.played) == 1
        heard.stop()


def test_what_is_known_later_does_not_begin_it_again(heard):
    heard.toggle("C G Am F")
    heard.known.changed.emit()
    assert len(heard.sound.played) == 1


# --- in the card -------------------------------------------------------------------------------------------


def test_what_may_come_next(chords):
    """What mostly comes after the last chord, with how often."""
    there = [add.text() for add in chords.next.adds if add.isVisible()]
    assert chords.next_label.text() == "After F" and there == ["C  33 %", "G  24 %", "Am  8 %"] and len([one for one in chords.next.hears if one.isVisible()]) == 3
    assert "After F comes C 33 times in a hundred, in 40 songs" in chords.next.adds[0].toolTip() and "in 1 song." in chords.next.adds[2].toolTip()


def test_a_click_adds_a_bar(chords, strip):  # noqa: F811
    """And then it is what comes after that one; six at the most."""
    changed = said(strip.changed)
    click(chords.next.adds[1])
    settle()
    assert value(strip) == "C G Am F G" == chords.text.text() and len(changed) == 1 and chords.next_label.text() == "After G"
    assert [add.text() for add in chords.next.adds if add.isVisible()] == ["C  40 %", "F  20 %", "Am  10 %", "Dm  8 %", "Em  5 %", "E  4 %"]
    typed(chords.text, "C | F G")
    click(chords.next.adds[0])
    assert value(strip) == "C | F G | C"


def test_each_has_a_place_of_its_own(chords):
    """Three beside each other, each with its button before it."""
    typed(chords.text, "G")
    settle()
    places = [[one.geometry() for one in pair] for pair in zip(chords.next.hears, chords.next.adds)]
    assert all(hear.right() < add.left() and abs(hear.center().y() - add.center().y()) <= 1 for hear, add in places)
    lines = [[add for _, add in places[k:k + 3]] for k in (0, 3)]
    assert all(a.right() < b.left() for line in lines for a, b in zip(line, line[1:])) and lines[0][0].bottom() < lines[1][0].top()


def test_nothing_is_known_to_come_next(chords):
    """After a chord that no song goes on from; nor when there is no room for another bar. A dash is passed over."""
    typed(chords.text, "C E")
    assert not chords.next.isVisible() and not chords.next_label.isVisible()
    typed(chords.text, "C F -")
    assert chords.next.isVisible() and chords.next_label.text() == "After F"
    typed(chords.text, "F " * MOST)
    assert not chords.next.isVisible()


def test_what_is_written_is_heard(chords, heard):
    """The words say from where; a second click stops it."""
    assert not chords.heard.isVisible()
    icons = QStyle.StandardPixmap
    play, stop = (chords.hear.style().standardIcon(icon).pixmap(16).toImage() for icon in (icons.SP_MediaPlay, icons.SP_MediaStop))
    assert drawn(chords.hear) == play
    click(chords.hear)
    settle()
    assert heard.sound.played == [(7, "7.ogg", 31.0, 39.0)] and chords.heard.isVisible() and "Creep" in chords.heard.text() and drawn(chords.hear) == stop
    click(chords.hear)
    assert not heard.sound.playing and drawn(chords.hear) == play


def test_a_chord_that_may_come_next_is_heard_after_the_last(chords, heard):
    click(chords.next.hears[0])
    assert heard.text == "F C" and heard.sound.played == [(8, "8.ogg", 61.0, 65.0)]
    click(chords.next.hears[1])
    assert heard.said == NONE_PLAY == chords.heard.text() and not heard.sound.playing


def test_what_was_typed_is_heard(chords, heard):
    typed(chords.text, "F C")
    click(chords.hear)
    assert heard.text == "F C"


def test_with_the_card_the_sound_ends(chords, strip, heard):  # noqa: F811
    """And another card says nothing of it."""
    click(chords.hear)
    strip.card.hide()
    settle()
    assert not heard.sound.playing and heard.text == ""
    strip.card.show()
    chords.show_mark(FEW.marks[0], None)
    assert not chords.heard.isVisible()


def test_without_a_sound_there_is_nothing_to_click(card, strip, heard):  # noqa: F811
    """As in a strip that stands alone."""
    strip.card.chords.offer(heard.known)
    chords = card(FEW).chords
    assert not chords.hear.isVisible() and chords.next.isVisible() and not any(hear.isVisible() for hear in chords.next.hears)
