"""How many songs can do what the strip of wishes asks for, as it is asked in the planning thread (`gui.walk_advice`, M57): one question at a time;
and in the Walks panel, where the harmony of a song can be heard as an example too.
How it is counted: `test_who_can.py`; how it is seen: `test_wish_advice.py`."""

import dataclasses

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, pick, said, wait
from hz441.gui.walk_advice import Advice
from hz441.walk import WalkOptions
from hz441.wishes import Mark, Row, Wishes
from test_gui_walks import in_parts  # noqa: F401 - fixture
from test_mixer import app  # noqa: F401 - fixture
from test_walk_chords import SPACE, TRACKS, Planner
from test_walk_wishes import KEY, ask, new_walk, panel  # noqa: F401 - fixture
from test_who_can import AS_IT_IS, CHORDS, ROUND, TEMPO, music
from test_wish_rows import mark, spot


def wishes(bpm=100.0):
    return Wishes((Row("tempo", (Mark(0, bpm),)),))


@pytest.fixture
def advice(app):  # noqa: F811
    made = Advice(Planner(), lambda: (SPACE, TRACKS, None), lambda: AS_IT_IS)
    made.said = said(made.counted)
    made.wake()
    return made


def answer(advice, k=-1, m=None) -> None:
    what, _emb, _tracks, question = advice.planner.asked[k]
    advice.planner.answered.emit(what, question(music() if m is None else m))


def test_it_sleeps_until_somebody_wants_something(app):  # noqa: F811
    """The songs would have to be read for it."""
    advice = Advice(Planner(), lambda: (SPACE, TRACKS, None), lambda: AS_IT_IS)
    advice.wonder(wishes(), None, 60.0)
    assert not advice.planner.asked and advice.spans == {}
    advice.wake()
    advice.wonder(wishes(), None, 60.0)
    assert len(advice.planner.asked) == 1


def test_asked_and_answered(advice):
    advice.wonder(wishes(), None, 60.0)
    (_what, emb, tracks, _question), = advice.planner.asked
    assert emb is SPACE and tracks is TRACKS and not advice.said
    answer(advice)
    assert [span[:4] for span in advice.spans[TEMPO]] == [(0, 60, 1, 1)] and len(advice.said) == 1


def test_what_is_known_is_not_asked_again(advice):
    advice.wonder(wishes(), None, 60.0)
    advice.wonder(wishes(), None, 60.0)
    answer(advice)
    advice.wonder(wishes(), None, 60.0)
    assert len(advice.planner.asked) == 1 == len(advice.said)


def test_only_the_last_of_many_questions(advice):
    """While a mark is dragged: the first is answered, and then only the last, whatever was between."""
    for bpm in (100.0, 104.0, 110.0, 120.0):
        advice.wonder(wishes(bpm), None, 60.0)
    assert len(advice.planner.asked) == 1
    answer(advice)
    assert len(advice.planner.asked) == 2 and advice.spans[TEMPO][0].songs == 1             # (seen until the next comes)
    answer(advice)
    assert len(advice.planner.asked) == 2 and advice.spans[TEMPO][0].songs == 3


@pytest.mark.parametrize("change", ["space", "pool", "read", "options"])
def test_asked_again_for_other_songs(advice, change):
    """Or if more is known of them, or a piece may be moved further. An answer about the songs of before is none."""
    advice.wonder(wishes(), None, 60.0)
    if change == "read":
        advice.planner.read += 1
    elif change == "options":
        advice._options = lambda: dataclasses.replace(AS_IT_IS, mix_steady=True)
    else:
        advice._walk = lambda: (object() if change == "space" else SPACE, TRACKS, [101, 102] if change == "pool" else None)
    advice.wonder(wishes(), None, 60.0)
    answer(advice)
    assert advice.spans == {} and not advice.said and len(advice.planner.asked) == 2
    answer(advice)
    assert advice.spans[TEMPO][0].songs == {"pool": 0, "options": 1}.get(change, 1) and len(advice.said) == 1


def test_the_songs_are_kept_while_they_are_the_same(advice):
    advice.wonder(wishes(), None, 60.0)
    answer(advice)
    first = advice._songs[1]
    advice.wonder(wishes(120.0), None, 60.0)
    answer(advice)
    assert advice._songs[1] is first
    advice._options = lambda: WalkOptions(mix="patchwork")
    advice.wonder(wishes(120.0), None, 60.0)
    answer(advice)
    assert advice._songs[1] is not first


def test_the_key_in_which_chords_sound(advice):
    row = Row("chords", (Mark(0, ROUND),))
    for home, songs in ((None, 2), (3, 1)):
        advice.wonder(Wishes((row,)), home, 60.0)
        answer(advice)
        assert advice.spans[CHORDS][0].songs == songs


def test_nothing_could_be_read(advice):
    advice.wonder(wishes(), None, 60.0)
    advice.planner.answered.emit(advice.planner.asked[0][0], None)
    assert advice.spans == {} and len(advice.said) == 1


def test_the_answers_of_others_are_none(advice):
    advice.wonder(wishes(), None, 60.0)
    advice.planner.answered.emit((object(), None, None), {"x": 1})
    assert advice.spans == {} and not advice.said
    answer(advice)
    assert advice.said


def test_without_a_walk_nothing_is_asked(app):  # noqa: F811
    for planner, walk, options in ((None, (SPACE, TRACKS, None), AS_IT_IS), (Planner(), None, AS_IT_IS), (Planner(), (SPACE, TRACKS, None), None)):
        advice = Advice(planner, lambda walk=walk: walk, lambda options=options: options)
        advice.wake()
        advice.wonder(wishes(), None, 60.0)
        assert not (planner and planner.asked)


def test_the_walk_is_gone_meanwhile(advice):
    advice.wonder(wishes(), None, 60.0)
    advice.wonder(wishes(120.0), None, 60.0)
    advice._walk = lambda: None
    answer(advice)
    assert len(advice.planner.asked) == 1


# --- in the panel -------------------------------------------------------------------------------------------


def counted(panel, what="key"):  # noqa: F811
    """From the last mark of a row on, once all is counted that there is to count."""
    advice = panel.wishes.rows.advice
    wait(QApplication.instance(), lambda: advice._asked is None and advice.spans.get((what, "")))
    return advice.spans[what, ""][-1]


@pytest.mark.slow("the test songs are separated, and read for a walk")
def test_counted_once_the_strip_is_touched(panel):  # noqa: F811
    """Not before, as the songs are read for it; and again when an option is another: at a steady tempo the harmony is stretched further."""
    ask(panel, Row("tempo", (Mark(20, 100.0),)))
    rows, songs = panel.wishes.rows, len(panel.state.embedding.track_ids)
    assert rows.advice.spans == {} and rows.advice._asked is None
    QTest.mouseClick(rows, Qt.MouseButton.LeftButton, pos=mark(rows, "tempo", 0))
    follows = counted(panel, "tempo")
    assert panel.wishes.card.can.text() == "No song can do this" and set(follows.over) == {0, songs}        # (they are faster)
    panel.wishes.card.hide()
    rows.advice.spans = {}
    pick(panel.controls.parts.tempo, "start")
    assert (counted(panel, "tempo").over > 0).sum() > (follows.over > 0).sum()


@pytest.mark.slow("a walk planned")
def test_the_songs_and_options_of_the_walk_there_is(panel):  # noqa: F811
    """Whatever is chosen meanwhile for the next one."""
    ask(panel, KEY)
    walk = new_walk(panel, whole=False)
    span = counted(panel)
    before = panel.wishes.rows.advice._wanted
    panel.controls.parts.keys.setValue(0)
    QTest.mouseClick(panel.wishes.rows, Qt.MouseButton.RightButton, pos=spot(panel.wishes.rows, "key", 30))
    assert panel.wishes.rows.advice._wanted == before and before[0][-1] == walk.plan.options and counted(panel) is span


def test_an_answer_on_its_way_while_the_panel_closes(panel):  # noqa: F811
    """It leads to another question, as the wishes have changed meanwhile; but there is nobody to ask any more."""
    advice, made = panel.wishes.rows.advice, WalkOptions()
    of = (0, None, 0, made)
    advice._asked, advice._wanted = (of, ((), None, 60.0)), (of, ((), None, 30.0))
    panel.planner.shutdown()
    advice._answer((advice, of, None), {})                      # (as it comes from Qt's queue)
    assert advice._asked == advice._wanted


@pytest.mark.slow("a walk planned and played, and an example")
def test_an_example_is_heard(panel):  # noqa: F811
    """The harmony of a song, from its own file; the walk pauses for it, and it for the walk. Not a song whose parts are gone."""
    walk = new_walk(panel, whole=False)
    ask(panel, Row("chords", (Mark(20, "C C♯ D D♯"),)))
    rows, chords = panel.wishes.rows, panel.wishes.card.chords
    QTest.mouseClick(rows, Qt.MouseButton.LeftButton, pos=mark(rows, "chords", 0))
    panel.play()
    assert panel.playing
    click(chords.hear)
    wait(QApplication.instance(), lambda: panel.example.playing)
    assert not panel.playing and panel.walk is walk and "The harmony of " in chords.heard.text() and chords.heard.isVisible()
    assert panel._harmony_file(panel.example.song) == panel.example._sound.media.source().toLocalFile() and panel._harmony_file(-5) is None
    panel.play()
    assert not panel.example.playing and chords.examples.text == ""
    panel.pause()
    click(chords.hear)
    wait(QApplication.instance(), lambda: panel.example.playing)
    panel.wishes.card.hide()                    # (with the card one hears no more of it)
    assert not panel.example.playing
