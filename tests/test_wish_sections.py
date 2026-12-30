"""Sections in the strip of wishes above the lanes of a mixed walk (M57): their row, marks that come back with them, moved with a real mouse
(`gui.wish_rows`), and their card (`gui.wish_card`). In the Walks panel: `test_gui_walks.py`."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import click, pick, said
from hz441.parts_wishes import Did, Told
from hz441.sections import unfolded
from hz441.wishes import LETTERS, Mark, Row, Wishes
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LEFT, LENGTH, TUNE, drag, lanes, marks, picture, right_click, rows, settle, spot, walk  # noqa: F401 - fixtures
from test_wish_strip import entries, strip, tick, typed  # noqa: F401 - fixture

FORM = Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"), Mark(90, "B")))      # five pixels a second
LOUD = Row("loudness", (Mark(10, 3.0),))


def show(strip, *wanted, back="variation"):  # noqa: F811
    strip.show_wishes(Wishes(wanted, LENGTH, back=back))
    settle()
    return strip.rows


def seen(rows, what, lane="") -> list:  # noqa: F811
    """(s, value) of the marks as they are drawn."""
    return [(m.at, m.value) for m in rows.out.wishes.row(what, lane).marks]


def dot(rows, what, k, lane="") -> QPoint:  # noqa: F811
    """The place of a mark that is seen."""
    return rows.point_of(rows.out.wishes.row(what, lane), k).toPoint()


# --- the row of sections ----------------------------------------------------------------------------------


def test_a_new_section_has_the_next_letter(strip):  # noqa: F811
    """And asks for its card, where another can be chosen."""
    rows = show(strip, Row("section", ()))  # noqa: F811
    for t in (0, 30.3, 60):
        QTest.mouseClick(rows, LEFT, pos=spot(rows, "section", t))
        assert strip.card.isVisible() and strip.card.new
        strip.card.hide()
    assert marks(rows, "section") == (Mark(0, "A"), Mark(30, "B"), Mark(60, "C"))


def test_after_the_last_letter_the_first_again(strip):  # noqa: F811
    rows = show(strip, Row("section", tuple(Mark(3.0 * k, letter) for k, letter in enumerate(LETTERS))))  # noqa: F811
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "section", 100))
    assert marks(rows, "section")[-1] == Mark(100, "A") and strip.card.isVisible()


def test_the_blocks_have_their_letters_colours(strip):  # noqa: F811
    """Those that the same letters have in the form of a song."""
    from hz441.gui.form_strip import FORM_HEX
    from PySide6.QtGui import QColor

    rows = show(strip, Row("section", (*FORM.marks[:3], Mark(90))))  # noqa: F811
    image = picture(rows)
    a, b, again, none = (image[at.y(), at.x()] for at in (spot(rows, "section", t, 0.7) for t in (15, 45, 75, 105)))
    for colour, code in ((a, FORM_HEX[0]), (b, FORM_HEX[1])):
        assert np.abs(colour - np.array(QColor(code).getRgb()[2::-1])).max() < 45
    assert (a == again).all() and np.ptp(none) < 12


def test_borders_go_through_the_rows(strip):  # noqa: F811
    rows = show(strip, FORM, Row("tempo", (Mark(0, 100.0),)))  # noqa: F811
    image, box = picture(rows).mean(-1), rows.rect_of(rows.wishes.row("tempo"))
    column = image[round(box.top()) + 2:round(box.bottom()) - 2]
    at, beside = (round(rows.view.x_of(60)) + d for d in (0, 5))
    assert np.ptp(column[:13, at - 1:at + 1].min(1)) > 15 and np.ptp(column[:13, beside]) < 5


def test_a_border_takes_along_what_stands_there(strip):  # noqa: F811
    rows = show(strip, FORM, Row("loudness", (Mark(30, 3.0),)), Row("busy", (Mark(28, 0.5),), "bass"))  # noqa: F811
    drag(rows, dot(rows, "section", 1), (50, 0))
    assert [m.at for m in marks(rows, "section")] == [0, 40, 60, 90] and marks(rows, "loudness")[0].at == 40 and marks(rows, "busy", "bass")[0].at == 28


def test_a_border_is_drawn_to_the_length_of_the_other_time(strip):  # noqa: F811
    """Dropped a second beside it, the second A is as long as the first."""
    rows = show(strip, Row("section", (*FORM.marks[:3], Mark(99, "C"))))  # noqa: F811
    drag(rows, dot(rows, "section", 3), (-40, 0))
    assert marks(rows, "section")[3].at == 90
    drag(rows, dot(rows, "section", 3), (15, 0))
    assert marks(rows, "section")[3].at == 93


# --- marks that come back -----------------------------------------------------------------------------------


def test_marks_come_back_with_their_section(strip):  # noqa: F811
    rows = show(strip, FORM, LOUD)  # noqa: F811
    assert seen(rows, "loudness") == [(10, 3), (60, None), (70, 3)] and rows.wishes.row("loudness") == LOUD


def test_what_comes_back_is_hollow_and_paler(strip):  # noqa: F811
    """What only says again how it was has no dot."""
    from hz441.gui.part_colours import COLOURS

    who = Row("who", (Mark(0, "voice"), Mark(30, "saxophone")), "voice")
    rows = show(strip, FORM, Row("loudness", (Mark(10, 3.0), Mark(40, -9.0))), who)  # noqa: F811
    image = picture(rows)
    centres = [image[at.y() - 1:at.y() + 2, at.x() - 1:at.x() + 2].mean((0, 1)) for at in (dot(rows, "loudness", k) for k in (0, 3))]
    ground = image[2, round(rows.view.x_of(100)) + 1]
    assert np.ptp(centres[0]) > 60 > 20 > np.ptp(centres[1]) and [rows.out.origin(rows.out.wishes.row("loudness"), k).kind for k in (0, 2, 3)] == ["own", "set", "copy"]
    at = dot(rows, "loudness", 2)                                       # (a line begins there, and no dot)
    assert np.ptp(image[at.y() - 4, at.x() + 1]) < 20 and ground is not None
    voice = np.array(COLOURS["voice"].getRgb()[2::-1])
    first, again = (np.abs(image[at.y(), at.x()] - voice).max() for at in (spot(rows, "who", t, 0.3, "voice") for t in (25, 85)))
    assert first < 50 < again


def test_a_click_in_a_return_is_for_all_of_them(strip):  # noqa: F811
    rows = show(strip, FORM, Row("loudness", ()))  # noqa: F811
    changed = said(strip.changed)
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "loudness", 70, 0.5))
    assert [m.at for m in marks(rows, "loudness")] == [10] and [at for at, _ in seen(rows, "loudness")] == [10, 60, 70] and len(changed) == 1


def test_one_that_comes_back_is_dragged(strip):  # noqa: F811
    """All of them move, by as much; the lanes show where the hand is."""
    rows = show(strip, FORM, LOUD)  # noqa: F811
    drag(rows, dot(rows, "loudness", 2), (25, 0), (30, 13), release=False)
    assert marks(rows, "loudness") == (Mark(16, -6.0),) and [at for at, _ in seen(rows, "loudness")] == [16, 60, 76] and rows.view.mark == 76
    QTest.mouseRelease(rows, LEFT, pos=dot(rows, "loudness", 2))
    assert strip.wishes.row("loudness").marks == (Mark(16, -6.0),)


def test_what_only_says_again_is_not_taken(strip):  # noqa: F811
    """A press there puts a mark: at the start of the first time."""
    rows = show(strip, FORM, Row("loudness", (Mark(10, 3.0), Mark(40, -9.0))))  # noqa: F811
    assert rows.mark_at(rows.point_of(rows.out.wishes.row("loudness"), 2)) is None
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "loudness", 60.3, 0.5))
    assert [m.at for m in marks(rows, "loudness")] == [0, 10, 40]


def test_near_a_border_a_mark_is_on_it(strip):  # noqa: F811
    """Within eight pixels; also as it is dragged."""
    rows = show(strip, FORM, Row("busy", (), "bass"))  # noqa: F811
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "busy", 31.3, 0.5, "bass"))
    assert marks(rows, "busy", "bass")[0].at == 30
    drag(rows, dot(rows, "busy", 0, "bass"), (10, 0), (20, 0))
    assert marks(rows, "busy", "bass")[0].at == 34
    drag(rows, dot(rows, "busy", 0, "bass"), (-13, 0))
    assert marks(rows, "busy", "bass")[0].at == 30


def test_the_hand_says_where_it_is(strip, monkeypatch):  # noqa: F811
    """Beside a mark that comes back: the moment there, not that of the first time; also of one that is not drawn, as it says nothing new."""
    from hz441.gui.wish_rows import _Paint

    texts, words = [], _Paint.words
    monkeypatch.setattr(_Paint, "words", lambda self, box, text, *how: (texts.append(text), words(self, box, text, *how)))
    rows = show(strip, FORM, Row("loudness", (Mark(0, 3.0), Mark(10, -3.0))))  # noqa: F811
    drag(rows, dot(rows, "loudness", 3), (10, 0), release=False)
    rows.grab()
    assert "1:12 (60 %): −3 dB" in texts
    y = round(rows.y_of(rows.wishes.row("loudness"), 3.0)) - dot(rows, "loudness", 3).y()
    QTest.mouseMove(rows, dot(rows, "loudness", 3) + QPoint(0, y))
    texts.clear()
    rows.grab()
    assert "1:12 (60 %): +3 dB" in texts and seen(rows, "loudness") == [(0, 3), (12, 3)]
    assert rows.spot(rows.hand.now) == QPointF(rows.view.x_of(72), rows.y_of(rows.wishes.row("loudness"), 3.0))
    QTest.mouseRelease(rows, LEFT, pos=QPoint(300, 40))


def test_a_new_name_in_a_return(strip):  # noqa: F811
    """It says first what holds there; the card is of the mark where it was put. If nothing is chosen it goes."""
    rows = show(strip, FORM, TUNE)  # noqa: F811
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 100, lane="voice"))
    assert strip.card.time.text() == "1:40" and marks(rows, "who", "voice")[1] == Mark(40, "voice")
    strip.card.hide()
    assert strip.wishes.row("who", "voice") == TUNE
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 100, lane="voice"))
    tick(strip.card.who.nobody)
    strip.card.hide()
    assert marks(rows, "who", "voice")[1] == Mark(40, "")


def test_a_key_by_steps_comes_back_as_it_was(strip):  # noqa: F811
    """A fifth up from C is G, also after another key."""
    rows = show(strip, FORM, Row("key", (Mark(0, 0), Mark(30, 7, step=True), Mark(75, 4))))  # noqa: F811
    row = rows.out.wishes.row("key")
    assert [(m.at, rows.key_of(row, k)) for k, m in enumerate(row.marks)] == [(0, 0), (30, 7), (60, 0), (75, 4), (90, 7)]
    assert "G / Em" in rows.tip(spot(rows, "key", 100))


# --- what came of them ----------------------------------------------------------------------------------------


def test_what_was_told_of_a_return(lanes, strip):  # noqa: F811
    """The marks of the plan are those of the sections written out."""
    wanted = (FORM, LOUD)
    rows = show(strip, *wanted)  # noqa: F811
    lanes.set_plan(walk(*wanted, told=[Told(1, 2, 71.0, "nothing there is so loud"), Told(0, 1, 32.0)]))
    out = rows.out.wishes.row("loudness")
    assert rows.moment(out, 2) == 71 and rows.fell(out, 0) is None and "Not met: nothing there" in rows.tip(spot(rows, "loudness", 80))
    assert rows.moment(rows.out.wishes.row("section"), 1) == 32


def test_the_bar_under_a_return(lanes, strip):  # noqa: F811
    """Light where the notes are those of the first time, dark where they are not; none under a first time."""
    rows = show(strip, FORM)  # noqa: F811
    plan = walk(FORM)
    back = np.full(60, np.nan)
    back[30:45], back[45:] = 1.0, 0.0
    plan.did = Did(plan.did.keys, plan.did.busy, back)
    lanes.set_plan(plan)
    image, y = picture(rows).mean(-1), round(rows.rect_of(rows.wishes.rows[0]).bottom()) - 2
    first, same, other = (image[y, round(rows.view.x_of(t + 1))] for t in (15, 75, 105))
    assert abs(same - other) > 80 and abs(first - other) < abs(first - same)
    rows.show_did(False)
    assert np.ptp(picture(rows).mean(-1)[y, [round(rows.view.x_of(t + 1)) for t in (75, 76)]]) < 5


@pytest.mark.parametrize("what, t, words", [
    ("section", 15, "A from 0:00 (0 %)\nDrag"), ("section", 75, "A from 1:00 (50 %)\nA again: a relative of what is at 0:00\nDrag"),
    ("loudness", 15, "Loudness: +3 dB from 0:10 (8 %)\nEach time that A comes\nDrag"),
    ("loudness", 75, "Loudness: +3 dB from 1:10 (58 %)\nAs at 0:10: what is changed here changes there too\nDrag"),
    ("loudness", 100, "Loudness: −3 dB from 1:35 (79 %)\nHere only, not each time that B comes\nDrag"), ("tempo", 110, "Tempo: 90 beats a minute from 0:00 (0 %)\nEach")])
def test_tips(strip, what, t, words):  # noqa: F811
    loud = Row("loudness", (*LOUD.marks, Mark(95, -3.0, here=True)))
    rows = show(strip, FORM, Row("tempo", (Mark(0, 90.0),)), loud, back="relative")  # noqa: F811
    assert rows.tip(spot(rows, what, t)).startswith(words)


# --- how it comes back ------------------------------------------------------------------------------------------


def test_how_sections_come_back(strip):  # noqa: F811
    """A list that is seen once a section does."""
    show(strip, Row("section", FORM.marks[:2]))
    assert not strip.back.isVisible() and not strip.back_label.isVisible()
    show(strip, FORM, back="new")
    changed = said(strip.changed)
    assert strip.back.isVisible() and strip.back.currentText() == "Something new" and not changed
    assert [strip.back.itemText(k) for k in range(4)] == ["The same", "A variation", "A relative", "Something new"]
    assert all(strip.back.itemData(k, Qt.ItemDataRole.ToolTipRole) for k in range(4))
    pick(strip.back, "same")
    assert strip.wishes.back == "same" and changed == [strip.wishes] and strip.wishes.rows == (FORM,)


def test_the_first_section_is_told(strip):  # noqa: F811
    """Once, when a walk without sections gets one by hand; not at the second, nor when wishes are shown."""
    rows = show(strip, FORM)  # noqa: F811
    told = said(strip.sectioned)
    show(strip, Row("section", ()))
    for t in (10, 50):
        QTest.mouseClick(rows, LEFT, pos=spot(rows, "section", t))
        strip.card.hide()
    assert len(told) == 1 and len(marks(rows, "section")) == 2


# --- the card -----------------------------------------------------------------------------------------------------


def opened(strip, what, t, lane=""):  # noqa: F811
    """The card, by a right click on a row."""
    strip.card.hide()
    right_click(strip.rows, spot(strip.rows, what, t, lane=lane))
    settle()
    assert strip.card.isVisible()
    return strip.card


def choices(card) -> list[str]:
    return [button.text() for button in card.sections.buttons.values() if button.isVisible()]


def test_a_letter_is_chosen(strip):  # noqa: F811
    """One that is there comes back; or a new one."""
    show(strip, Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "C"))))
    card = opened(strip, "section", 70)
    assert card.heading.text() == "<b>Section</b>" and choices(card) == ["A", "B", "C (new)"] and card.sections.words.text() == "It comes once"
    assert not card.here.isVisible() and not card.glide.isVisible()
    click(card.sections.buttons["A"])
    assert [m.value for m in strip.wishes.rows[0].marks] == ["A", "B", "A"] and strip.back.isVisible()
    assert card.sections.words.text() == "A again: a variation of what is at 0:00"
    click(card.sections.buttons["C"])
    assert [m.value for m in strip.wishes.rows[0].marks] == ["A", "B", "C"] and not strip.back.isVisible()
    card.hide()
    card = opened(strip, "section", 40)
    assert choices(card) == ["A", "B (new)", "C"]


def test_a_letter_says_where_it_comes_back(strip):  # noqa: F811
    show(strip, Row("section", (*FORM.marks, Mark(105, "A"))))
    assert opened(strip, "section", 10).sections.words.text() == "It comes back at 1:00 and 1:45"
    assert opened(strip, "section", 40).sections.words.text() == "It comes back at 1:30" and choices(strip.card) == ["A", "B", "C (new)"]


def test_no_section_from_here(strip):  # noqa: F811
    """And back: it is a new one then."""
    show(strip, FORM)
    card = opened(strip, "section", 40)
    assert card.free.text() == "No section from here"
    tick(card.free)
    assert strip.wishes.rows[0].marks[1] == Mark(30) and not card.sections.isVisible()
    tick(card.free)
    assert strip.wishes.rows[0].marks[1] == Mark(30, "B") and card.sections.isVisible()
    card.hide()
    show(strip, LOUD)
    assert opened(strip, "loudness", 40).free.text() == "Free from here"


def test_every_letter_taken(strip):  # noqa: F811
    show(strip, Row("section", (*(Mark(3.0 * k, letter) for k, letter in enumerate(LETTERS)), Mark(90))))
    card = opened(strip, "section", 100)
    tick(card.free)
    assert strip.wishes.rows[0].marks[-1] == Mark(90, "A") and choices(card) == [*LETTERS]


def test_many_letters_have_several_lines(strip):  # noqa: F811
    """A song may have a dozen sections: the card stays as narrow as it is, and no letter hides another."""
    show(strip, Row("section", tuple(Mark(10.0 * k, letter) for k, letter in enumerate("ABCDEFGHIJ"))))
    card = opened(strip, "section", 15)
    settle()
    boxes = {letter: button.geometry() for letter, button in card.sections.buttons.items() if button.isVisible()}
    lines = {}
    for letter, box in boxes.items():
        lines.setdefault(box.y(), []).append(letter)
    assert ["".join(line) for _, line in sorted(lines.items())] == ["ABCDEFGH", "IJ"]
    assert not any(a.intersects(b) for one, a in boxes.items() for other, b in boxes.items() if one < other)
    click(card.sections.buttons["J"])
    assert strip.wishes.rows[0].marks[1].value == "J"


def test_the_card_of_one_that_comes_back(strip):  # noqa: F811
    """It has the moment there; what is typed holds for all of them."""
    show(strip, FORM, LOUD)
    card = opened(strip, "loudness", 80)
    assert card.heading.text() == "<b>Loudness</b> in A, which comes twice" and (card.time.text(), card.share.value()) == ("1:10", 58)
    typed(card.time, "1:20")
    assert strip.wishes.row("loudness").marks == (Mark(20, 3.0),) and card.time.text() == "1:20"
    card.editor.box.setValue(-5)
    assert strip.wishes.row("loudness").marks == (Mark(20, -5.0),)
    card.hide()
    show(strip, Row("section", (*FORM.marks, Mark(105, "A"))), LOUD)
    assert opened(strip, "loudness", 80).heading.text().endswith("which comes 3 times")


def test_here_only(strip):  # noqa: F811
    """A mark of its own, where the card is of; and again each time."""
    rows = show(strip, FORM, LOUD)  # noqa: F811
    card = opened(strip, "loudness", 80)
    assert card.here.isVisible() and not card.here.isChecked() and card.here.toolTip() == "Not each time that A comes"
    tick(card.here)
    card.editor.box.setValue(-5)
    assert strip.wishes.row("loudness").marks == (Mark(10, 3.0), Mark(70, -5.0, here=True)) and card.here.isChecked()
    assert seen(rows, "loudness") == [(10, 3), (60, None), (70, -5), (90, 3)]
    tick(card.here)
    assert strip.wishes.row("loudness").marks == (Mark(10, -5.0),) and card.time.text() == "1:10"


def test_here_only_in_the_first_time(strip):  # noqa: F811
    """Free from there on, it still is."""
    rows = show(strip, FORM, LOUD)  # noqa: F811
    card = opened(strip, "loudness", 20)
    tick(card.here)
    assert seen(rows, "loudness") == [(10, 3), (30, None)]
    tick(card.free)
    assert strip.wishes.row("loudness").marks == (Mark(10, here=True),)


def test_a_new_one_here_only(strip):  # noqa: F811
    """Nothing of it stays where it would have been for all of them."""
    rows = show(strip, FORM, TUNE)  # noqa: F811
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 100, lane="voice"))
    tick(strip.card.here)
    tick(strip.card.who.nobody)
    strip.card.hide()
    assert [(m.at, m.value, m.here) for m in marks(rows, "who", "voice")] == [(0, "voice", False), (60, "saxophone", False), (100, "", True)]


def test_here_only_is_seen_where_it_means_something(strip):  # noqa: F811
    """Not in a section that comes once, nor outside of them."""
    show(strip, Row("section", (Mark(20, "A"), Mark(60, "B"), Mark(90, "A"))), Row("loudness", (Mark(5, 0.0), Mark(30, 3.0), Mark(70, -3.0))))
    assert [opened(strip, "loudness", t).here.isVisible() for t in (10, 40, 75)] == [False, True, False]


def test_a_walk_comes_while_the_card_is_open(strip):  # noqa: F811
    """With wishes of its own: what is done in the card then changes nothing of them."""
    show(strip, FORM, LOUD)
    card, other = opened(strip, "loudness", 80), Wishes((Row("loudness", (Mark(50, 1.0),)),), LENGTH)
    strip.show_wishes(other)
    card.editor.box.setValue(-5)
    assert strip.wishes == other
    click(card.remove)
    assert strip.wishes == other


def test_the_card_of_what_was_so_already(strip):  # noqa: F811
    """Asked for before the first section began, and so again where it returns: the card is of that mark, where it is."""
    show(strip, Row("section", (Mark(20, "A"), Mark(50, "B"), Mark(80, "A"))), Row("loudness", (Mark(5, 3.0), Mark(60, -3.0))))
    card = opened(strip, "loudness", 100)
    assert (card.time.text(), card.editor.box.value()) == ("0:05", 3) and not card.here.isVisible()


def test_no_card_of_what_nobody_put(strip):  # noqa: F811
    """Where the return begins the walk is free, as it was at first: no mark says so."""
    rows = show(strip, FORM, LOUD)  # noqa: F811
    right_click(rows, spot(rows, "loudness", 65))
    assert not strip.card.isVisible() and rows.tip(spot(rows, "loudness", 65)).startswith("Loudness: free from 1:00 (50 %)\nDrag")


def test_removed_from_a_return(strip):  # noqa: F811
    rows = show(strip, FORM, LOUD)  # noqa: F811
    click(opened(strip, "loudness", 80).remove)
    assert marks(rows, "loudness") == () == unfolded(strip.wishes).wishes.row("loudness").marks


def test_the_menu_offers_them_first(strip):  # noqa: F811
    assert next(iter(entries(strip.menu))) == "Sections"
