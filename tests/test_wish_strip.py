"""The strip of wishes above the lanes of a mixed walk (M57): its buttons and menu, what it remembers (`gui.wish_strip`), and the card of a
mark (`gui.wish_card`). Its rows: `test_wish_rows.py`; in the Walks panel: `test_gui_walks.py`."""

import dataclasses
import json

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, pick, said, wait
from hz441.lanes import FOUR, lane_names
from hz441.wish_marks import Place
from hz441.wishes import Like, Mark, Row, Wishes
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LENGTH, TEMPO, TUNE, lanes, mark, settle, spot, walk  # noqa: F401 - fixture

SONGS = {"saxophone": 9, "trumpet": 1, "piano": 0}


@pytest.fixture
def strip(lanes):  # noqa: F811
    lanes.wishes.songs = lambda: SONGS
    return lanes.wishes


def tick(box) -> None:
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))


def entries(menu) -> dict:
    """{what the menu offers: whom one can wish it of}."""
    menu.aboutToShow.emit()
    return {a.text(): None if a.menu() is None else [b.text() for b in a.menu().actions()] for a in menu.actions() if not a.isSeparator()}


# --- the strip -----------------------------------------------------------------------------------------


def test_it_starts_as_one_button(strip):
    """The other controls come with the first row."""
    there = (strip.window_, strip.follow, strip.follow_label, strip.did)
    assert strip.add.isVisible() and not strip.again.isVisible() and not any(widget.isVisible() for widget in there)
    strip.show_wishes(Wishes((TEMPO,), LENGTH))
    assert all(widget.isVisible() for widget in there) and not strip.again.isVisible() and not strip.back.isVisible()


def test_the_menu_adds_rows(strip):
    """Each wish once: of the whole walk, and of each lane by its name."""
    lane = ["Who plays", "How busy", "Loudness"]
    assert entries(strip.menu) == {"Sections": None, "Key": None, "Chords": None, "Tempo": None, "Loudness": None, "Drums": lane, "Bass": lane, "Rest": lane, "Voice": lane}
    changed = said(strip.changed)
    next(a for a in strip.menu.actions() if a.text() == "Tempo").trigger()
    entries(strip.menu)
    next(a for a in strip.menu.actions() if a.text() == "Bass").menu().actions()[1].trigger()
    assert strip.wishes.rows == (Row("tempo", ()), Row("busy", (), "bass")) and len(changed) == 2 and not strip.wishes
    left = entries(strip.menu)
    assert "Tempo" not in left and left["Bass"] == ["Who plays", "Loudness"]


def test_a_click_opens_the_menu(strip):
    from PySide6.QtCore import QTimer

    seen = []
    QTimer.singleShot(0, lambda: (seen.append(strip.menu.isVisible()), strip.menu.hide()))
    click(strip.add)
    wait(QApplication.instance(), lambda: seen)
    assert seen == [True]


def test_a_lane_with_every_wish_is_not_offered(strip):
    strip.show_wishes(Wishes(tuple(Row(what, (), "bass") for what in ("who", "busy", "loudness")), LENGTH))
    assert "Bass" not in entries(strip.menu)


def test_only_what_a_song_that_plays_itself_heeds_is_offered(strip):
    strip.show_wishes(Wishes((), LENGTH, like=Like(7, 0.0, ("rest",))))
    there = entries(strip.menu)
    assert [name for name, below in there.items() if below is None] == ["Sections", "Loudness"]
    assert there["Rest"] == ["Who plays", "Loudness"] and there["Bass"] == ["Who plays", "How busy", "Loudness"]


def test_who_plays_itself_is_told_once(strip):
    told, own = said(strip.keepsChanged), Like(7, 0.0, ("voice",))
    for like in (Like(7), own, own, None):
        strip.show_wishes(Wishes((TEMPO,), LENGTH, like=like))
    assert told == [own, None]


def test_the_menu_has_the_lanes_names(lanes, strip):  # noqa: F811
    lanes.call(lane_names() | {"rest": "Harmony"})
    assert "Harmony" in entries(strip.menu) and "Rest" not in entries(strip.menu)


def test_the_names_have_room(lanes, strip):  # noqa: F811
    """The rows and the lanes share one axis, right of the longest name."""
    from PySide6.QtGui import QFontMetricsF

    bare = lanes.view.gutter
    strip.show_wishes(Wishes((Row("who", (), "drums"),), LENGTH))
    assert lanes.view.gutter > bare and lanes.view.gutter > QFontMetricsF(lanes.view.font()).horizontalAdvance("Drums: who")
    strip.set_length(None)
    assert lanes.view.horizontalScrollBar().maximum() > 0           # (there is room for marks to come)
    strip.show_wishes(Wishes())
    assert lanes.view.gutter == bare and not lanes.view.horizontalScrollBar().maximum()


def test_the_names_have_room_when_the_lanes_get_others(lanes, strip):  # noqa: F811
    """With a walk whose harmony may be anybody's, the rest is called harmony: its rows' names are longer then."""
    row = Row("loudness", (), "rest")
    strip.show_wishes(Wishes((row,), LENGTH))
    was = lanes.view.gutter
    plan = walk(row)
    for lane in plan.lanes.values():
        lane.options = dataclasses.replace(lane.options, mix_harmony="piano")
    lanes.set_plan(plan)
    assert "Harmony" in strip.view.labels[0] and lanes.view.gutter > was


def test_like_a_song(strip):
    """The button asks for a song, and is called after the one there is."""
    asked = said(strip.likeRequested)
    strip.titles = {7: "Moon", 8: "A title that is much, much longer than there is room for on a button"}.__getitem__
    click(strip.like)
    assert len(asked) == 1 and strip.like.text() == "Like a song…" and "Make marks" in strip.like.toolTip() and not strip.clear.isVisible()
    strip.show_wishes(Wishes((TEMPO,), LENGTH, like=Like(7)))
    assert strip.like.text() == "Like Moon…" and "not heard itself" in strip.like.toolTip()
    strip.show_wishes(Wishes((TEMPO,), LENGTH, like=Like(7, 0.0, ("bass", "rest", "voice"))))
    assert "plays its bass, rest and voice itself" in strip.like.toolTip()
    strip.show_wishes(Wishes((TEMPO,), LENGTH, like=Like(8)))
    assert strip.like.text().startswith("Like A title") and len(strip.like.text()) < 40


def test_all_wishes_are_cleared(strip):
    """The song goes with them; how much they count stays. Also with a song and no marks."""
    changed = said(strip.changed)
    for wishes in (Wishes((TEMPO, TUNE), LENGTH, 0.7, "same", Like(7)), Wishes(like=Like(7), length=LENGTH)):
        strip.show_wishes(wishes)
        assert strip.clear.isVisible()
        click(strip.clear)
        assert strip.wishes == dataclasses.replace(wishes, rows=(), like=None) == changed[-1] and not strip.clear.isVisible()
    assert len(changed) == 2


def test_a_song_is_remembered(lanes, strip):  # noqa: F811
    from hz441.gui.wish_strip import WishStrip

    wishes = Wishes((TEMPO,), LENGTH, like=Like(7, 1.5, ("voice",)))
    strip.show_wishes(wishes)
    again = WishStrip(lanes.view)
    assert again.wishes == wishes
    again.deleteLater()


def test_how_much_they_count(strip):
    strip.show_wishes(Wishes((TEMPO,), LENGTH, 0.7))
    changed = said(strip.changed)
    assert strip.follow.value() == 70
    strip.follow.setValue(20)
    assert strip.wishes.follow == 0.2 and changed == [strip.wishes] and strip.wishes.rows == (TEMPO,)


def test_what_the_walk_did_is_remembered(lanes, strip):  # noqa: F811
    from hz441.gui.wish_strip import WishStrip

    strip.show_wishes(Wishes((TEMPO,), LENGTH))
    assert strip.did.isChecked() and strip.rows.did
    tick(strip.did)
    assert not strip.rows.did and not WishStrip(lanes.view).rows.did


def test_the_wishes_are_remembered(lanes, strip):  # noqa: F811
    """Whoever changes them."""
    from hz441.gui.wish_strip import WishStrip

    strip.show_wishes(Wishes((TEMPO, TUNE), LENGTH, 0.3))
    settle()
    QTest.mouseClick(strip.rows, Qt.MouseButton.LeftButton, pos=spot(strip.rows, "tempo", 100))
    assert len(strip.wishes.row("tempo").marks) == 3 and WishStrip(lanes.view).wishes == strip.wishes


@pytest.mark.parametrize("saved", ["", "nonsense", "[1]", "3", json.dumps({"rows": [{"what": "tempo", "marks": [{"at": -1}]}]}), json.dumps({"rows": 3}),
                                   json.dumps({"rows": [{"what": "tempo", "marks": [{"value": 3}]}]})])
def test_what_cannot_be_read_is_no_wish(lanes, saved):  # noqa: F811
    from hz441.gui.wish_strip import SAVED, WishStrip

    QSettings().setValue(SAVED, saved)
    assert WishStrip(lanes.view).wishes == Wishes()


def test_marks_keep_their_share_of_the_length(lanes, strip):  # noqa: F811
    """And stay where they are once the walk has no end; then a length moves nothing."""
    strip.show_wishes(Wishes((TEMPO,), LENGTH))
    strip.set_length(240.0)
    assert [m.at for m in strip.wishes.rows[0].marks] == [40, 120] and lanes.view.length == lanes.view.extent == 240
    strip.set_length(None)
    assert strip.wishes.length is None and [m.at for m in strip.wishes.rows[0].marks] == [40, 120] and lanes.view.length is None
    strip.set_length(120.0)
    assert strip.wishes.length == 120 and [m.at for m in strip.wishes.rows[0].marks] == [40, 120]


def test_plan_again(strip):
    asked = said(strip.againRequested)
    strip.show_again(62.0)
    assert strip.again.isVisible() and strip.again.text() == "Plan again from 1:02"
    click(strip.again)
    assert len(asked) == 1
    strip.show_again(None)
    assert not strip.again.isVisible()


def test_little_room(lanes, strip):  # noqa: F811
    """Many rows can be scrolled, and the lanes are still seen; with room, all of them are."""
    rows = (Row("key", ()), TEMPO, Row("loudness", ()), *(Row(what, (), lane) for lane in ("drums", "bass") for what in ("who", "busy", "loudness")))
    strip.show_wishes(Wishes(rows, LENGTH))
    lanes.resize(600, 700)
    settle()
    assert strip.window_.height() == strip.rows.sizeHint().height() and not strip.window_.verticalScrollBar().maximum()
    lanes.resize(600, 420)
    settle()
    assert strip.window_.verticalScrollBar().maximum() > 0 and lanes.view.viewport().height() >= 4 * 20 and lanes.wishes.buttons.isVisible()


# --- the card -------------------------------------------------------------------------------------------


@pytest.fixture
def card(strip):
    """`card(row, k)`: the card of a mark, opened as by a right click on it."""
    def opened(*rows, k=0, new=False):
        strip.show_wishes(Wishes(rows, strip.wishes.length))
        settle()
        strip.rows.cardRequested.emit(Place(strip.wishes, rows[0].what, rows[0].lane, k), strip.mapToGlobal(QPoint(100, 100)), new)
        settle()
        return strip.card
    yield opened
    strip.card.hide()


def typed(line, text) -> None:
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key.Key_Return)


def shown(card) -> set[str]:
    """The kinds of wish that the card has controls for now."""
    return {what for what, editor in card.editors.items() if editor.isVisible()}


def test_a_click_on_a_mark_opens_its_card(strip):
    strip.show_wishes(Wishes((TEMPO, TUNE), LENGTH))
    settle()
    QTest.mouseClick(strip.rows, Qt.MouseButton.LeftButton, pos=mark(strip.rows, "tempo", 1))
    card = strip.card
    assert card.isVisible() and card.heading.text() == "<b>Tempo</b>" and shown(card) == {"tempo"}
    assert (card.time.text(), card.share.value(), card.editors["tempo"].box.value()) == ("1:00", 50, 120)
    card.hide()


def test_a_place_is_typed(card, strip):
    """As a time, or as a share of the walk; each shows the other."""
    changed = said(strip.changed)
    c = card(TEMPO, k=1)
    typed(c.time, "1:12")
    assert strip.wishes.rows[0].marks[1] == Mark(72, 120.0) and c.share.value() == 60 and len(changed) == 1
    c.share.setValue(75)
    assert strip.wishes.rows[0].marks[1].at == 90 and c.time.text() == "1:30"
    typed(c.time, "85")
    assert strip.wishes.rows[0].marks[1].at == 85 and c.time.text() == "1:25"


def test_a_typed_place_has_its_limits(card, strip):
    """It does not pass another mark, nor the end; what is no moment is taken back."""
    c = card(TEMPO, k=1)
    for text, at in (("0:05", 21), ("9:00", 119), ("soon", 119)):
        typed(c.time, text)
        assert strip.wishes.rows[0].marks[1].at == at and c.time.text() == ("0:21" if at == 21 else "1:59")


def test_what_the_share_does_in_another_length(card, strip):
    assert "keeps it" in card(TEMPO, k=1).share.toolTip()
    strip.show_wishes(Wishes((TEMPO,), LENGTH, like=Like(7, 0.0, ("voice",))))
    strip.rows.cardRequested.emit(Place(strip.wishes, "tempo", "", 1), strip.mapToGlobal(QPoint(100, 100)), False)
    assert "at the same moment" in strip.card.share.toolTip()


def test_no_share_without_an_end(card, strip):
    strip.set_length(None)
    c = card(TEMPO)
    assert not c.share.isVisible() and not c.alternative.isVisible() and c.time.isVisible()
    typed(c.time, "50")
    assert strip.wishes.rows[0].marks[0].at == 50


def test_leaving_the_card_moves_nothing(card, strip):
    """A mark that is not on a whole second stays there, though its time is read in seconds."""
    row = Row("tempo", (Mark(20.4, 100.0),))
    changed = said(strip.changed)
    c = card(row)
    QTest.keyClick(c.time, Qt.Key.Key_Return)
    c.hide()
    assert strip.wishes.rows == (row,) and not changed


@pytest.mark.parametrize("row, value", [(TEMPO, 90.0), (Row("loudness", (Mark(0, -3.0),), "bass"), -20.0)])
def test_a_number(card, strip, row, value):
    c = card(row)
    c.editor.box.setValue(int(value))
    assert strip.wishes.rows[0].marks[0] == dataclasses.replace(row.marks[0], value=value)


def test_a_number_that_is_typed(card, strip):
    """It counts when it is complete, not at every digit."""
    c, changed = card(TEMPO), said(strip.changed)
    typed(c.editor.box, "95")
    assert strip.wishes.rows[0].marks[0].value == 95 and len(changed) == 1


def test_how_busy(card, strip):
    c = card(Row("busy", (Mark(0, 0.2),), "bass"))
    assert c.editor.slider.value() == 20 and c.editor.words.text() == "(20 %)"
    c.editor.slider.setValue(75)
    assert strip.wishes.rows[0].marks[0] == Mark(0, 0.75) and (c.editor.slider.minimum(), c.editor.slider.maximum()) == (0, 100) and c.editor.words.text() == "(75 %)"


def test_a_key_by_name_and_by_steps(card, strip):
    """Whichever list one uses holds; each starts from what the other said."""
    c = card(Row("key", (Mark(0, 9), Mark(60, 7, step=True))), k=1)
    editor = c.editor
    assert editor.stepped.isChecked() and editor.keys.currentText() == "E / C♯m – a fifth up" and editor.steps.currentText() == "a fifth up from the one before"
    click(editor.named)
    assert strip.wishes.rows[0].marks[1] == Mark(60, 4)
    pick(editor.steps, 2)
    assert strip.wishes.rows[0].marks[1] == Mark(60, 2, step=True) and editor.stepped.isChecked()
    pick(editor.keys, 0)
    assert strip.wishes.rows[0].marks[1] == Mark(60, 0) and editor.named.isChecked()


@pytest.mark.parametrize("step, shown_as", [(9, -3), (-5, 7), (5, -7), (-6, 6)])
def test_a_step_by_its_shorter_way(card, step, shown_as):
    c = card(Row("key", (Mark(60, step, step=True),)))
    assert c.editor.steps.currentData() == shown_as


def test_a_key_by_name_offers_a_fifth_up(card):
    assert card(Row("key", (Mark(60, 9),))).editor.steps.currentData() == 7


def test_who_can_be_asked(card, strip):
    """The lane's own part, the instruments that some song has, those that the mark names already, and nobody."""
    who = card(Row("who", (Mark(0, "voice,organ"),), "voice")).editor
    there = {name for name, box in who.ticks.items() if box.isVisible()}
    assert there == {"voice", "saxophone", "trumpet", "organ"} and who.nobody.isVisible()
    assert "9 of the walk's songs have it" in who.ticks["saxophone"].toolTip() and "1 of the walk's songs has it" in who.ticks["trumpet"].toolTip()
    strip.card.hide()
    who = card(Row("who", (Mark(0, "drums"),), "drums")).editor
    assert {name for name, box in who.ticks.items() if box.isVisible()} == {"drums"}


def test_nobody_hides_another(card):
    """The boxes to tick, among them those of an earlier mark's lane, stand in their own places."""
    card(Row("who", (Mark(0, "drums"),), "drums"))
    who = card(Row("who", (Mark(0, "voice,organ"),), "voice")).editor
    boxes = [box.geometry() for box in (*who.ticks.values(), who.nobody, who.along) if box.isVisible()]
    assert len(boxes) == 6 and not any(a.intersects(b) for k, a in enumerate(boxes) for b in boxes[:k])


def test_who_plays(card, strip):
    """Several may; without anybody the lane rests, and *Nobody* takes all others away."""
    who = card(Row("who", (Mark(0, "voice"),), "voice")).editor
    tick(who.ticks["saxophone"])
    assert strip.wishes.rows[0].marks[0].value == "voice,saxophone"
    tick(who.nobody)
    assert strip.wishes.rows[0].marks[0].value == "" and not who.ticks["voice"].isChecked()
    tick(who.nobody)
    assert strip.wishes.rows[0].marks[0].value == "voice"
    tick(who.ticks["voice"])
    assert strip.wishes.rows[0].marks[0].value == "" and who.nobody.isChecked()
    tick(who.ticks["trumpet"])
    assert strip.wishes.rows[0].marks[0].value == "trumpet" and not who.nobody.isChecked()


def test_somebody_plays_again_where_the_lane_is_not_called_after_its_part(card, strip, monkeypatch):
    """A second singer, say: the voice."""
    monkeypatch.setitem(FOUR, "second", dataclasses.replace(FOUR["voice"], key="second"))
    strip.view.names = lane_names()
    who = card(Row("who", (Mark(0, ""),), "second")).editor
    tick(who.nobody)
    assert strip.wishes.rows[0].marks[0].value == "voice" and who.ticks["voice"].isChecked()


def test_a_solo_with_its_harmony(card, strip):
    """Only an instrument in the tune can bring one; hidden, the tick does nothing, and it is still there afterwards."""
    who = card(Row("who", (Mark(0, "voice"),), "voice")).editor
    assert not who.along.isVisible()
    tick(who.ticks["saxophone"])
    assert who.along.isVisible() and not strip.wishes.rows[0].marks[0].along
    tick(who.along)
    assert strip.wishes.rows[0].marks[0] == Mark(0, "voice,saxophone", along=True)
    tick(who.ticks["saxophone"])
    assert strip.wishes.rows[0].marks[0] == Mark(0, "voice") and not who.along.isVisible()
    strip.card.hide()
    who = card(Row("who", (Mark(0, "piano"),), "rest")).editor
    assert who.ticks["piano"].isVisible() and not who.along.isVisible()


def test_gliding(card, strip):
    """Where there is a next mark with a value to glide to."""
    c = card(TEMPO)
    assert c.glide.isVisible() and "to 120" in c.glide.toolTip() and "1:00" in c.glide.toolTip()
    tick(c.glide)
    assert strip.wishes.rows[0].marks[0] == Mark(20, 100.0, glide=True)
    c.hide()
    assert not card(TEMPO, k=1).glide.isVisible()
    strip.card.hide()
    assert not card(Row("tempo", (Mark(0, 90.0), Mark(60)))).glide.isVisible()
    strip.card.hide()
    assert not card(TUNE).glide.isVisible()


@pytest.mark.parametrize("row, value", [(TEMPO, 100.0), (TUNE, "voice"), (Row("key", (Mark(0, 7, step=True),)), 7)])
def test_free_from_here(card, strip, row, value):
    """The value goes away with its controls, and comes back with them."""
    c = card(row)
    tick(c.free)
    assert strip.wishes.rows[0].marks[0] == Mark(row.marks[0].at) and not shown(c) and not c.glide.isVisible()
    tick(c.free)
    assert strip.wishes.rows[0].marks[0].value == value and shown(c) == {row.what}


@pytest.mark.parametrize("row, value", [(Row("tempo", (Mark(0),)), 100.0), (Row("who", (Mark(0),), "bass"), "bass"), (Row("key", (Mark(0),)), 0),
                                        (Row("busy", (Mark(0),), "rest"), 0.5), (Row("loudness", (Mark(0),)), 0.0)])
def test_a_mark_that_was_free(card, strip, row, value):
    """It starts from something ordinary."""
    c = card(row)
    assert c.free.isChecked() and not shown(c)
    tick(c.free)
    assert strip.wishes.rows[0].marks[0].value == value


def test_removed(card, strip):
    changed = said(strip.changed)
    c = card(TEMPO, k=1)
    click(c.remove)
    assert strip.wishes.rows[0].marks == TEMPO.marks[:1] and not c.isVisible() and len(changed) == 1


def test_a_new_name_that_says_nothing_new_goes(strip):
    """A click puts a mark that says what holds there; if the card is closed without a change, it was nothing."""
    strip.show_wishes(Wishes((TUNE,), LENGTH))
    settle()
    there = spot(strip.rows, "who", 30, lane="voice")
    QTest.mouseClick(strip.rows, Qt.MouseButton.LeftButton, pos=there)
    assert strip.card.isVisible() and len(strip.wishes.rows[0].marks) == 3
    strip.card.hide()
    assert strip.wishes.rows == (TUNE,)
    QTest.mouseClick(strip.rows, Qt.MouseButton.LeftButton, pos=there)
    tick(strip.card.editor.ticks["trumpet"])
    strip.card.hide()
    assert [m.value for m in strip.wishes.rows[0].marks] == ["voice", "voice,trumpet", "saxophone"]


def test_an_old_mark_stays(card, strip):
    """Though it says nothing new."""
    row = Row("who", (Mark(0, "voice"), Mark(60, "voice")), "voice")
    card(row, k=1).hide()
    assert strip.wishes.rows == (row,)


def test_the_card_stays_on_the_screen(strip):
    strip.show_wishes(Wishes((TUNE,), LENGTH))
    room = strip.screen().availableGeometry()
    for at in (room.bottomRight(), room.topLeft()):
        strip.rows.cardRequested.emit(Place(strip.wishes, "who", "voice", 0), at, False)
        settle()
        assert room.contains(strip.card.geometry())
        strip.card.hide()
