"""Chords in the strip of wishes above the lanes of a mixed walk (M57): their row (`gui.wish_rows`), and their editor in a mark's card
(`gui.chords_editor`), with real clicks. Where its lists come from: `test_walk_chords.py`."""

import dataclasses

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, pick, said, wait
from hz441.analysis.song_rounds import Round, Stretch
from hz441.gui.chord_band import PALETTE
from hz441.gui.walk_chords import SongChords, SongName, WalkChords
from hz441.parts_wishes import Told
from hz441.sections import unfolded
from hz441.wish_marks import Place
from hz441.wish_words import HEARD_OFTEN
from hz441.wishes import Mark, Row, Wishes
from hz441.written_chords import read, tidy
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LEFT, LENGTH, at, drag, lanes, mark, marks, picture, rows, settle, show, spot, walk  # noqa: F401 - fixtures
from test_wish_strip import card, shown, strip, tick, typed  # noqa: F401 - fixtures

FEW = Row("chords", (Mark(20, "C G Am F"), Mark(60, "Dm Dm G G"), Mark(100)))
KEY = Row("key", (Mark(0, 2), Mark(60, 7, step=True)))


def told(row, *whys, home=None, fit=None):
    """A walk that was made by these chords."""
    plan = walk(row, told=[Told(0, k, m.at, why) for k, (m, why) in enumerate(zip(row.marks, whys))])
    plan.did = dataclasses.replace(plan.did, fit=np.full(60, 0.8) if fit is None else np.asarray(fit), home=home)
    return plan


# --- the row --------------------------------------------------------------------------------------------


def test_a_new_mark_has_chords_that_most_songs_can_play(rows):  # noqa: F811
    """And asks for its card. The next one says what holds there."""
    show(rows, Row("chords", ()))
    cards = said(rows.cardRequested)
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "chords", 20))
    assert marks(rows, "chords") == (Mark(20, "C F C G"),) and len(cards) == 1
    rows.parent().parent().parent().card.hide()
    show(rows, Row("chords", (Mark(20, "Am E"), Mark(60))))
    for t, there in ((40, "Am E"), (90, "C F C G")):
        QTest.mouseClick(rows, LEFT, pos=spot(rows, "chords", t))
        rows.parent().parent().parent().card.hide()
        assert Mark(t, there) in marks(rows, "chords")


def test_a_mark_is_dragged_in_time_only(rows):  # noqa: F811
    show(rows, FEW)
    drag(rows, mark(rows, "chords", 1), (25, -14))
    assert marks(rows, "chords")[1] == Mark(65, "Dm Dm G G")


def test_the_hand_says_the_chords(lanes, rows, monkeypatch):  # noqa: F811
    """As they are written: there is no room for the key."""
    from hz441.gui import wish_paint

    show(rows, FEW, KEY)
    said_, words = [], wish_paint.Paint.words
    monkeypatch.setattr(wish_paint.Paint, "words", lambda self, box, text, *more: (said_.append(text), words(self, box, text, *more)))
    drag(rows, mark(rows, "chords", 1), (25, 0), release=False)
    picture(rows)
    assert "1:05 (54 %): Dm Dm G G" in said_
    QTest.mouseRelease(rows, LEFT, pos=mark(rows, "chords", 1))


def test_the_cells_of_a_round(lanes, rows):  # noqa: F811
    """Bar by bar until the next mark, one chord that goes on in one piece; at half a second a beat."""
    show(rows, FEW)
    lanes.set_plan(told(FEW, "", ""))
    first = rows.cells(FEW, 0, 60.0)
    assert [(a, b, c) for a, b, c in first[:5]] == [(20, 22, 0), (22, 24, 7), (24, 26, 21), (26, 28, 5), (28, 30, 0)] and first[-1] == (58, 60, 5)
    assert rows.cells(FEW, 1, 71.0) == [(60, 64, 14), (64, 68, 7), (68, 71, 14)]


def test_cells_begin_where_the_mark_fell(lanes, rows):  # noqa: F811
    show(rows, FEW)
    plan = told(FEW, "", "")
    plan.told = (Told(0, 0, 24.0), Told(0, 1, 60.0))
    lanes.set_plan(plan)
    assert rows.cells(FEW, 0, 60.0)[0] == (24, 26, 0)


def test_before_there_is_a_walk_they_go_on_as_fast_as_is_asked(lanes, rows):  # noqa: F811
    """120 beats a minute if nothing is."""
    show(rows, FEW)
    assert rows.cells(FEW, 0, 25.0) == [(20, 22, 0), (22, 24, 7), (24, 25, 21)]
    show(rows, FEW, Row("tempo", (Mark(10, 60.0),)))
    assert rows.cells(FEW, 0, 30.0) == [(20, 24, 0), (24, 28, 7), (28, 30, 21)]
    lanes.set_plan(walk(FEW, beats=44))                                         # (planned until 22 s only)
    assert np.allclose(rows.beats_from(20, 25), [20, 20.5, 21, 21.5, 22, 23, 24, 25])
    show(rows, FEW)
    rows.view.plan.beat = 0.75                                                  # (a walk of slower songs, which happens to end here)
    assert np.allclose(rows.beats_from(21, 24), [21, 21.5, 22, 22.75, 23.5, 24.25])


def test_in_a_return_the_round_goes_on_as_in_the_first_time(rows):  # noqa: F811
    """It had two bars before A; the second A begins with the third too. One that begins inside A begins again inside the second."""
    form = Row("section", (Mark(24, "A"), Mark(41, "B"), Mark(61, "A"), Mark(78)))
    show(rows, form, Row("chords", (Mark(20, "C G Am F"), Mark(35, "Dm G"))))
    out = rows.out.wishes.row("chords")
    assert [(m.at, m.value) for m in out.marks] == [(20, "C G Am F"), (35, "Dm G"), (61, "C G Am F"), (72, "Dm G")]
    assert [c for _, _, c in rows.cells(out, 2, 68.0)] == [21, 5, 0, 7] and [c for _, _, c in rows.cells(out, 3, 76.0)] == [14, 7]


def test_after_chords_for_one_section_only_the_round_goes_on(rows):  # noqa: F811
    """As if they had not been there: it has had ten bars when B ends, of which three passed unheard."""
    form = Row("section", (Mark(24, "A"), Mark(34, "B"), Mark(40, "C")))
    show(rows, form, Row("chords", (Mark(20, "C G Am F"), Mark(34, "Dm", here=True))))
    out = rows.out.wishes.row("chords")
    assert [(m.at, m.value) for m in out.marks] == [(20, "C G Am F"), (34, "Dm"), (40, "C G Am F")]
    assert [c for _, _, c in rows.cells(out, 2, 48.0)] == [21, 5, 0, 7]


def at_scale(rows, scale):  # noqa: F811
    rows.view.scale = scale
    settle()
    return picture(rows)


def colour(chord) -> np.ndarray:
    return 255 * np.asarray(PALETTE)[chord, 2::-1]


def test_their_colours_are_those_of_the_timelines(lanes, rows):  # noqa: F811
    """With their names where there is room; or as a stripe, over it the text."""
    show(rows, Row("chords", (Mark(0, "C G Am F"),)))
    lanes.set_plan(told(Row("chords", (Mark(0, "C G Am F"),)), ""))
    near = at_scale(rows, 30.0)
    for t, chord in ((1.6, 0), (3.6, 7), (5.6, 21), (7.6, 5)):
        assert np.abs(at(near, spot(rows, "chords", t, 0.8)) - colour(chord)).max() < 12
    far = at_scale(rows, 6.0)
    assert np.abs(at(far, spot(rows, "chords", 41.0, 0.3)) - colour(7 if 41 // 2 % 4 == 1 else 0)).max() < 12
    block = at(far, spot(rows, "chords", 60.0, 0.7))
    assert np.ptp(block) < 12 and abs(block.mean() - at(far, spot(rows, "chords", 119.9, 1.05)).mean()) < 60
    stripe = far[spot(rows, "chords", 0, 0.3).y(), round(rows.view.x_of(40.0)) + 1:round(rows.view.x_of(42.0)) - 2]
    assert np.ptp(stripe, 0).max() < 6                                          # (and no names on it)


def test_names_or_all_of_them_in_a_line(lanes, rows, monkeypatch):  # noqa: F811
    """The last of a mark may be cut short: it does not count, unless it is the only one, as that of the second mark."""
    from hz441.gui import wish_paint

    row = Row("chords", (Mark(0, "C G"), Mark(8.6, "Am"), Mark(9.1)))
    show(rows, row)
    lanes.set_plan(told(row, "", "", "", home=0))
    said_, words = [], wish_paint.Paint.words
    monkeypatch.setattr(wish_paint.Paint, "words", lambda self, box, text, *more: (said_.append(text) if box.width() > 0 else 0, words(self, box, text, *more)))
    at_scale(rows, 12.0)
    assert [text for text in said_ if text in ("C", "G", "Am", "C G")] == ["C", "G", "C", "G", "C"]
    said_.clear()
    at_scale(rows, 4.0)
    assert "C G" in said_ and "C" not in said_ and "G" not in said_


def test_how_high_the_row_is(rows):  # noqa: F811
    """A little higher than one of names: it has names and, under them, a stripe."""
    show(rows, KEY, FEW)
    assert rows.rect_of(FEW).height() > rows.rect_of(KEY).height()


@pytest.mark.parametrize("room, named", [(4, False), (8, True)])
def test_names_only_where_all_have_room(lanes, rows, room, named):  # noqa: F811
    from PySide6.QtGui import QFontMetricsF

    row = Row("chords", (Mark(0, "C F Am G"),))
    show(rows, row)
    lanes.set_plan(told(row, ""))
    image = at_scale(rows, (QFontMetricsF(rows.font()).horizontalAdvance("Am") + room) / 2)
    there = image[spot(rows, "chords", 0, 0.88).y(), round(rows.view.x_of(6.0)) + 1:round(rows.view.x_of(8.0)) - 2]
    assert (np.abs(there - colour(7)).max(1) < 12).mean() == (1 if named else 0)


def test_what_was_not_met_is_pale(lanes, rows):  # noqa: F811
    row = Row("chords", (Mark(0, "Am"),))
    show(rows, row)
    seen = []
    for why in ("", "nobody has them"):
        lanes.set_plan(told(row, why))
        seen.append(np.ptp(at(at_scale(rows, 30.0), spot(rows, "chords", 5, 0.8))))
    assert seen[1] < 0.6 * seen[0]


def test_the_bar_under_them(lanes, rows):  # noqa: F811
    """Dark where the harmony is on them; nothing after they end, nor under a mark that the walk was not made by."""
    row = Row("chords", (Mark(0, "Am"), Mark(100)))
    show(rows, row)
    lanes.set_plan(told(row, "", "", fit=[1.0] * 30 + [0.0] * 20 + [np.nan] * 10))
    y = round(rows.rect_of(row).bottom()) - 2

    def under(t):
        return picture(rows)[y, round(rows.view.x_of(t))].mean()
    on, off = under(31), under(81)
    assert abs(on - off) > 80
    show(rows, Row("chords", (Mark(0, "E"), Mark(100), Mark(110, "E"))))
    assert abs(under(31) - on) > 40 and abs(under(31) - under(105)) < 6 > abs(under(115) - under(105))


def test_the_key_in_which_they_sound(lanes, rows):  # noqa: F811
    """That which is asked for when the mark begins; or the one that the walk has found, once there is one."""
    show(rows, KEY, FEW)
    assert [rows.home_of(FEW, k) for k in (0, 1)] == [2, 9]
    show(rows, FEW)
    assert rows.home_of(FEW, 0) is None
    lanes.set_plan(told(FEW, "", "", home=10))
    assert rows.home_of(FEW, 0) == 10
    show(rows, Row("key", (Mark(30, 4),)), FEW)
    assert rows.home_of(FEW, 0) == 10 and rows.home_of(FEW, 1) == 4
    show(rows, KEY, FEW, Row("tempo", (Mark(0, 98.0),)))
    assert [rows.key_at(Place(rows.wishes, what, "", 0)) for what in ("key", "chords", "tempo", "busy")] == [2, 2, None, None]


def test_tips(lanes, rows):  # noqa: F811
    show(rows, FEW)
    assert rows.tip(spot(rows, "chords", 30)).startswith("Chords: C G Am F, again and again, from 0:20 (17 %)\nDrag: another moment. Right-click")
    lanes.set_plan(told(FEW, "", "nobody has them", home=1, fit=[0.0] * 10 + [0.75] * 20 + [0.2] * 20 + [np.nan] * 10))
    first, second = (rows.tip(spot(rows, "chords", t)).split("\n") for t in (30, 90))
    assert first[:2] == ["Chords: C G Am F, again and again, in D♭ / B♭m: D♭ A♭ B♭m G♭, from 0:20 (17 %)", "The harmony is on these chords for 75 % of the time"]
    assert second[1] == "Not met: nobody has them" and "Chords: free" in rows.tip(spot(rows, "chords", 110))


def test_how_much_of_the_last_mark_was_met(lanes, rows):  # noqa: F811
    """To the end of the walk; its bars without a chord asked for do not count."""
    row = Row("chords", (Mark(60, "C"),))
    show(rows, row)
    lanes.set_plan(told(row, "", fit=[0.0] * 30 + [0.5] * 20 + [np.nan] * 10))
    assert "for 50 % of the time" in rows.tip(spot(rows, "chords", 90))


# --- the editor -------------------------------------------------------------------------------------------


@pytest.fixture
def known(strip):  # noqa: F811
    """What the lists have: three rounds of the walk's songs, and two songs, of the second of which nothing is known yet."""
    made = WalkChords(parent=strip)
    made.rounds = [Round("C C F F", 4, 3, (0, 1, 2)), Round("C F", 2, 2, (0, 1)), Round("Am E", 2, 1, (5,))]
    made.songs = [SongName(7, "Radiohead", "Creep"), SongName(8, "Morcheeba", "The Sea")]
    made._of = {7: SongChords([Round("C C E E F F Fm Fm", 8, 1, (0,))], [Stretch("A", 0.0, 61.0, "C C E E F F Fm Fm"), Stretch("B", 61.0, 82.0, "F F Fm Fm")]), 8: None}
    strip.card.chords.offer(made)
    return made


def value(strip):  # noqa: F811
    return strip.wishes.row("chords").marks[0].value


def items(box) -> list[str]:
    return [box.itemText(k) for k in range(box.count())]


def test_the_card_has_an_editor_of_chords(card, known):  # noqa: F811
    c = card(FEW)
    assert shown(c) == {"chords"} and c.chords.text.text() == "C G Am F" and "4 bars, again and again. They sound in the key that suits" in c.chords.words.text()
    assert not c.chords.parts.isVisible() and not c.glide.isVisible() and c.heading.text() == "<b>Chords</b>"


def test_the_editor_says_how_they_sound(lanes, card, known):  # noqa: F811
    lanes.set_plan(told(FEW, "", "", home=3))
    assert card(FEW).chords.words.text() == "4 bars, again and again. They sound in E♭ / Cm: E♭ B♭ Cm A♭"
    lanes.wishes.card.hide()
    assert card(Row("chords", (Mark(20, "C"),)), Row("key", (Mark(0, 0),))).chords.words.text() == "1 bar, again and again. They sound in C / Am"


def test_chords_are_typed(card, strip, known):  # noqa: F811
    """Each key says what is meant by now; done, they are written as they always are."""
    c, changed = card(FEW), said(strip.changed)
    c.chords.text.selectAll()
    QTest.keyClicks(c.chords.text, "am7 | f g")
    assert c.chords.words.text().startswith("2 bars") and value(strip) == "C G Am F" and not changed
    QTest.keyClick(c.chords.text, Qt.Key.Key_Return)
    assert value(strip) == "Am | F G" == c.chords.text.text() and len(changed) == 1 and c.isVisible()


def test_what_is_no_chord_changes_nothing(card, strip, known):  # noqa: F811
    """It is said why, and the text stays to be mended."""
    c, changed = card(FEW), said(strip.changed)
    typed(c.chords.text, "C hm")
    assert c.chords.words.text() == "“hm” is no chord" and c.chords.text.text() == "C hm" and value(strip) == "C G Am F" and not changed
    c.chords.text.selectAll()
    QTest.keyClick(c.chords.text, Qt.Key.Key_Delete)
    assert c.chords.words.text() == "No chord is written there"
    c.hide()
    assert value(strip) == "C G Am F" and not changed and card(FEW).chords.text.text() == "C G Am F"


def test_the_rounds_that_are_offered(card, known):  # noqa: F811
    """Those known to many, and those of the walk's songs by their length, with how many have them."""
    c = card(FEW)
    names = items(c.chords.rounds)
    assert names[0] == "Choose…" and names[1:1 + len(HEARD_OFTEN)] == [f"{text} – {name}" for text, name in HEARD_OFTEN.items()]
    assert names[1 + len(HEARD_OFTEN):] == ["C F – 2 songs", "Am E – 1 song", "C C F F – 3 songs"]


def test_every_round_known_to_many_can_be_read():
    assert all(tidy(text) == text and len(read(text)) in (2, 4, 8, 12) for text in HEARD_OFTEN)


def test_a_round_is_chosen_with_the_mouse(card, strip, known):  # noqa: F811
    """In a list over the card, which stays."""
    c = card(FEW)
    click(c.chords.rounds)
    settle()
    popup = c.chords.rounds._popup
    popup.search.setText("3 songs")
    settle()
    index = popup.proxy.index(0, 0, popup.proxy.index(0, 0))
    QTest.mouseClick(popup.view.viewport(), LEFT, pos=popup.view.visualRect(index).center())
    settle()
    assert value(strip) == "C C F F" == c.chords.text.text() and c.isVisible() and c.chords.rounds.currentData() == "C C F F"


def test_a_list_shows_its_choice_while_it_is_what_is_written(card, strip, known):  # noqa: F811
    c = card(FEW)
    assert c.chords.rounds.currentData() == "C G Am F"
    typed(c.chords.text, "Dm E")
    assert c.chords.rounds.currentText() == "Choose…" and value(strip) == "Dm E"
    typed(c.chords.text, "am  e")
    assert c.chords.rounds.currentData() == "Am E"
    pick(c.chords.rounds, None)
    assert value(strip) == "Am E"                                               # (“Choose…” asks for nothing)


def test_chords_from_a_song(card, strip, known):  # noqa: F811
    """First the song, which changes nothing; then a round of it, or one of its sections."""
    c, changed, asked = card(FEW), said(strip.changed), []
    known.song = lambda tid, was=known.song: (asked.append(tid), was(tid))[1]
    pick(c.chords.songs, 7)
    assert c.chords.parts.isVisible() and not changed and items(c.chords.parts) == [
        "Choose…", "Round: C C E E F F Fm Fm", "A 0:00–1:01: C C E E F F Fm Fm", "B 1:01–1:22: F F Fm Fm"]
    c.chords.parts.setCurrentIndex(3)
    assert value(strip) == "F F Fm Fm" == c.chords.text.text() and len(changed) == 1
    pick(c.chords.songs, -1)
    assert not c.chords.parts.isVisible() and value(strip) == "F F Fm Fm" and set(asked) == {7}


def test_a_song_of_which_nothing_is_known_yet(card, known):  # noqa: F811
    """It is read; then there is something to choose, or it is said that there is not."""
    c = card(FEW)
    pick(c.chords.songs, 8)
    assert items(c.chords.parts) == ["Reading its chords…"]
    known._of[8] = SongChords([], [Stretch("A", 0.0, 9.0, "Am")])
    known.changed.emit()
    assert items(c.chords.parts) == ["Choose…", "A 0:00–0:09: Am"] and c.chords.songs.currentData() == 8
    known._of[8] = SongChords([], [])
    known.changed.emit()
    assert items(c.chords.parts) == ["No chords are known of it"] and c.chords.parts.isVisible()


def test_while_the_songs_are_read(card, strip, known):  # noqa: F811
    """Those known to many can be chosen already."""
    known.rounds, known.songs = None, []
    c = card(FEW)
    assert items(c.chords.rounds)[0] == "Reading the songs' chords…" and c.chords.rounds.count() == 1 + len(HEARD_OFTEN) and not c.chords.songs.isEnabled()
    pick(c.chords.rounds, "Am G F E")
    known.rounds, known.songs = [Round("Am G F E", 4, 2, (0, 1))], [SongName(7, "", "Creep")]
    known.changed.emit()
    assert c.chords.rounds.currentData() == "Am G F E" == value(strip) and c.chords.songs.isEnabled() and items(c.chords.rounds)[-1] == "Am G F E – 2 songs"


def test_not_all_of_very_many_rounds(card, known):  # noqa: F811
    from hz441.gui.chords_editor import MOST

    known.rounds = [Round(f"C {name}", 2, 1, (0,)) for name in ("D", "E", "F", "G", "A", "B")] * 5
    assert card(FEW).chords.rounds.count() == 1 + len(HEARD_OFTEN) + MOST // 3


def test_free_and_back(card, strip, known):  # noqa: F811
    c = card(FEW)
    tick(c.free)
    assert value(strip) is None and not shown(c)
    tick(c.free)
    assert value(strip) == "C G Am F" and shown(c) == {"chords"}
    c.hide()
    c = card(Row("chords", (Mark(0),)))
    tick(c.free)
    assert value(strip) == "C F C G"


def test_the_song_stays_chosen_from_card_to_card(card, known):  # noqa: F811
    """One takes the chords of its verse for one mark, and those of its chorus for the next."""
    c = card(FEW)
    pick(c.chords.songs, 7)
    c.hide()
    c = card(FEW, k=1)
    assert c.chords.songs.currentData() == 7 and c.chords.parts.isVisible() and c.chords.parts.count() == 4


def test_a_mark_that_comes_back(strip, known):  # noqa: F811
    """Its card, opened in the second A, changes both; the key is that of the walk."""
    form = Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"), Mark(90, "C")))
    strip.show_wishes(Wishes((form, Row("chords", (Mark(10, "C G"),))), LENGTH))
    settle()
    from test_wish_rows import right_click

    right_click(strip.rows, spot(strip.rows, "chords", 75))
    settle()
    c = strip.card
    assert c.isVisible() and "which comes twice" in c.heading.text() and c.chords.text.text() == "C G"
    typed(c.chords.text, "Am E")
    assert [m.value for m in unfolded(strip.wishes).wishes.row("chords").marks if m.value] == ["Am E", "Am E"]
    c.hide()


def test_the_editor_alone_has_a_list(app):  # noqa: F811
    """Before anyone offers it songs."""
    from hz441.gui.chords_editor import ChordsEditor

    editor = ChordsEditor()
    editor.show_mark(Mark(0, "C F"), None)
    assert editor.read() == {"value": "C F"} and editor.rounds.count() == 1 + len(HEARD_OFTEN) and not editor.songs.isEnabled()
    editor.deleteLater()
    wait(QApplication.instance(), lambda: True)
