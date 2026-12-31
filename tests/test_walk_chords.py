"""What the songs of a mixed walk play, for who writes chords for it (`gui.walk_chords`, M57): asked once, in the planning thread; and in the Walks
panel, from the card of a mark to the walk that goes by it. The editor that shows it: `test_wish_chords.py`."""

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, pick, said, wait
from hz441.analysis.chord_habits import Example, Next
from hz441.analysis.song_rounds import Round
from hz441.gui.walk_chords import SongChords, SongName, WalkChords, _of_all
from hz441.wishes import Mark, Row
from test_gui_walks import in_parts  # noqa: F401 - fixture
from test_mixer import app  # noqa: F401 - fixture
from test_song_rounds import playing
from test_walk_wishes import KEY, ask, new_walk, panel, planned  # noqa: F401 - fixture
from test_wish_rows import mark, settle, spot


class Planner(QObject):
    """Notes what it is asked, and answers when it is told to."""
    answered = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.read, self.asked = 0, []

    def ask(self, what, emb, tracks, question):
        self.asked.append((what, emb, tracks, question))


class Track:
    def __init__(self, artist, title):
        self.artist, self.title = artist, title


SPACE, TRACKS = object(), {100: Track("B", "One"), 101: Track("a", "Two"), 102: Track(None, None)}
ANSWER = [Round("C F", 2, 1, (0,))], [SongName(100, "B", "One")], {0: [Next(5, 1.0, 1)]}


@pytest.fixture
def lore(app):  # noqa: F811
    made = WalkChords(Planner(), lambda: (SPACE, TRACKS, [100, 101]))
    made.said = said(made.changed)
    return made


# --- asked, and answered ----------------------------------------------------------------------------------


def test_rounds_are_asked_for_once(lore):
    """Until there is an answer they are being read."""
    assert lore.rounds == [] == lore.songs
    lore.refresh()
    lore.refresh()
    (what, emb, tracks, _question), = lore.planner.asked
    assert lore.rounds is None and emb is SPACE and tracks is TRACKS and not lore.said
    lore.planner.answered.emit(what, ANSWER)
    assert (lore.rounds, lore.songs, lore.habits) == ANSWER and len(lore.said) == 1
    lore.refresh()
    assert len(lore.planner.asked) == 1 and lore.rounds == ANSWER[0]


@pytest.mark.parametrize("change", ["space", "pool", "read"])
def test_asked_again_for_other_songs(lore, change):
    """Or if what is known of them has changed; an answer that comes too late is none."""
    lore.refresh()
    lore._of[100], lore._places["C F"] = SongChords([], []), []
    if change == "read":
        lore.planner.read += 1
    else:
        lore._walk = lambda: (object() if change == "space" else SPACE, TRACKS, None if change == "pool" else [101, 100])
    lore.refresh()
    late, now = lore.planner.asked
    lore.planner.answered.emit(late[0], ANSWER)
    assert lore.rounds is None and not lore.said and lore._of == {} == lore._places
    lore.planner.answered.emit(now[0], ANSWER)
    assert lore.rounds == ANSWER[0]


def test_a_song_is_asked_for_when_it_is_wanted(lore):
    lore.refresh()
    assert lore.song(100) is None and lore.song(100) is None and len(lore.planner.asked) == 2
    found = SongChords([Round("C F", 2, 1, (0,))], [])
    lore.planner.answered.emit(lore.planner.asked[1][0], found)
    assert lore.song(100) == found and len(lore.said) == 1 and lore.rounds is None


def test_where_some_chords_are_heard(lore):
    """Asked for once, when it is wanted: among the songs that may play and are in the collection still."""
    lore.refresh()
    assert lore.examples("C F") is None is lore.examples("C F") and len(lore.planner.asked) == 2
    what, _, _, question = lore.planner.asked[1]
    m = playing(*[("C F", 4, 0)] * 4)
    lore._walk = lambda: (SPACE, TRACKS, [100, 102, 103])
    assert [one.track_id for one in question(m)] == [100, 101]
    found = [Example(100, 0.0, 4.0, 0, 0.8)]
    lore.planner.answered.emit(what, found)
    assert lore.examples("C F") == found and lore.said and lore.rounds is None and lore.examples("C G") is None


def test_nothing_could_be_read(lore):
    """There is nothing to choose then, rather than being read for ever."""
    lore.refresh()
    lore.song(100)
    lore.examples("C F")
    for what, *_ in list(lore.planner.asked):
        lore.planner.answered.emit(what, None)
    assert lore.rounds == [] == lore.songs and lore.song(100) == ([], []) and lore.habits == {} and lore.examples("C F") == []


def test_the_answers_of_others_are_none(lore):
    other = WalkChords(lore.planner, lore._walk)
    for one in (lore, other):
        one.refresh()
    lore.planner.answered.emit(lore.planner.asked[1][0], ANSWER)
    assert lore.rounds is None and other.rounds == ANSWER[0]


def test_without_a_walk_nothing_is_asked(app):  # noqa: F811
    for lore in (WalkChords(Planner()), WalkChords()):
        lore.refresh()
        assert lore.song(100) is None and lore.examples("C F") == [] and lore.rounds == [] and lore._of == {} and not (lore.planner and lore.planner.asked)


# --- what is read -----------------------------------------------------------------------------------------


def test_the_songs_by_artist_and_title():
    """Those that may play, and are in the collection still."""
    m = playing(*[("C G Am F", 4, 0)] * 4)
    found, songs, habits = _of_all(m, TRACKS, [100, 101, 102, 103])
    assert songs == [SongName(102, "", ""), SongName(101, "a", "Two"), SongName(100, "B", "One")]
    assert [(one.text, one.songs) for one in found] == [("C G Am F", 4)] and _of_all(m, TRACKS, [101])[0][0].songs == 1
    assert len(_of_all(m, TRACKS, None)[1]) == 3 and habits[0] == [Next(7, 1.0, 4)] and _of_all(m, TRACKS, [101])[2][0] == [Next(7, 1.0, 1)]


def test_without_a_space_there_are_no_songs(panel, monkeypatch):  # noqa: F811
    assert panel._songs_to_ask()[0] is panel.chooser.embedding()
    monkeypatch.setattr(panel.chooser, "embedding", lambda: None)
    assert panel._songs_to_ask() is None


def test_a_question_that_fails_has_no_answer(app):  # noqa: F811
    """As that of songs whose chords cannot be read: the lists stay empty, and the planner goes on."""
    from hz441.gui.walks_panel import _Planner

    planner = _Planner(None, lambda *a: "the songs", None)
    planner._material_of = lambda emb, tracks: "the songs"
    answers = said(planner.answered)
    planner.ask("one", None, None, lambda m: 1 / 0)
    planner.ask("two", None, None, lambda m: m)
    wait(QApplication.instance(), lambda: len(answers) == 2)
    assert answers == [("one", None), ("two", "the songs")]
    planner.shutdown()


# --- in the panel -------------------------------------------------------------------------------------------


def opened(panel):  # noqa: F811
    """The card of the first mark of chords, by a click, when its lists are there."""
    QTest.mouseClick(panel.wishes.rows, Qt.MouseButton.LeftButton, pos=mark(panel.wishes.rows, "chords", 0))
    editor = panel.wishes.card.chords
    wait(QApplication.instance(), lambda: editor.known.rounds is not None)
    return editor


CHORDS = Row("chords", (Mark(20, "C G Am F"),))


@pytest.mark.slow("the test songs are separated, and a walk of them planned")
def test_the_lists_have_the_songs_of_the_walk(panel):  # noqa: F811
    """Also before there is one: those that it would be made of. Each plays C C♯ D E♭, over and over."""
    ask(panel, CHORDS)
    editor = opened(panel)
    assert editor.known.rounds and all(one.bars == 4 for one in editor.known.rounds) and len(editor.known.songs) == len(panel.state.embedding.track_ids)
    pick(editor.songs, panel.song)
    wait(QApplication.instance(), lambda: editor.known.song(panel.song))
    assert editor.parts.isVisible() and editor.parts.count() > 1
    editor.parts.setCurrentIndex(1)
    text = editor.parts.currentData()
    assert panel.wishes.wishes.row("chords").marks[0].value == text == editor.text.text()
    panel.wishes.card.hide()


@pytest.mark.slow("a walk played, whose lists are read again")
def test_the_songs_of_the_walk_there_is(panel):  # noqa: F811
    """Whatever is chosen meanwhile; and they are read again when their chords have changed."""
    ask(panel, CHORDS)
    new_walk(panel, whole=False)
    made = panel._made
    made.pool = [panel.song]
    editor = opened(panel)
    assert [one.track_id for one in editor.known.songs] == [panel.song]
    was = editor.known.rounds
    panel.wishes.card.hide()
    panel.planner.forget()
    assert opened(panel).known.rounds is not was
    panel.wishes.card.hide()


@pytest.mark.slow("a walk planned twice")
def test_a_walk_goes_by_them(panel):  # noqa: F811
    """A mark put with the mouse, a round chosen, *Plan again*: the tip says in which key they sound, and how much was met."""
    walk = new_walk(panel)
    ask(panel, Row("chords", ()))
    rows = panel.wishes.rows
    QTest.mouseClick(rows, Qt.MouseButton.LeftButton, pos=spot(rows, "chords", 20))
    card = panel.wishes.card
    assert card.isVisible() and card.new
    card.chords.text.selectAll()
    QTest.keyClicks(card.chords.text, "C C# D Eb")
    QTest.keyClick(card.chords.text, Qt.Key.Key_Return)
    card.hide()
    assert panel.wishes.again.isVisible()
    click(panel.wishes.again)
    planned(panel, walk)
    did, settled = panel.walk.plan.did, settle()
    assert settled is None and did.home is not None and np.nanmean(did.fit) > 0.7
    tip = rows.tip(spot(rows, "chords", 30))
    assert tip.startswith("Chords: C C♯ D E♭, again and again, in ") and "The harmony is on these chords for" in tip
    assert opened(panel).words.text().startswith("4 bars, again and again. They sound in ")
    card.hide()
