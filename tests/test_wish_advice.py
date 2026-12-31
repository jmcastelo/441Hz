"""How many songs can do what the strip of wishes asks for, as it is seen and said (M57): behind the rows (`gui.wish_paint`), in the tip of a
mark, and in its card. How the songs are counted: `test_who_can.py`; how they are asked for: `test_walk_advice.py`."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from helpers import pick
from hz441.gui import wish_paint
from hz441.gui.walk_advice import Advice
from hz441.who_can import GRID, Span
from hz441.wishes import Mark, Row
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import TEMPO, TUNE, at, drag, lanes, mark, picture, rows, settle, show, spot, walk  # noqa: F401 - fixtures
from test_wish_strip import card, strip, tick  # noqa: F401 - fixtures

KEY = Row("key", (Mark(0, 0), Mark(60, 7)))


class Counted(Advice):
    """What it was asked, and the answer that the test gives."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def wonder(self, wishes, home, end):
        if self.awake:
            self.asked.append((wishes, home, end))

    def tell(self, what, *spans, lane=""):
        self.spans = {**self.spans, (what, lane): list(spans)}
        self.counted.emit()
        settle()


@pytest.fixture
def advice(lanes):  # noqa: F811
    made = Counted()
    lanes.wishes.offer(made)
    return made


def even(songs, what="tempo") -> np.ndarray:
    """As many at each height."""
    return np.full(len(GRID[what]), songs)


def blue(image, spot: QPoint) -> int:
    """How much bluer a point is than the grey of its row."""
    b, _, r = at(image, spot)
    return int(b - r)


# --- behind the rows ------------------------------------------------------------------------------------


def test_behind_a_number_it_is_blue_where_songs_can(rows, advice):  # noqa: F811
    """The darker the more, for each height of the row; and in each stretch of it as many as there are then."""
    show(rows, Row("tempo", (Mark(0, 100.0),)))
    low, high = rows.limits(rows.wishes.rows[0])
    advice.tell("tempo", Span(0, 60, 9, 9, np.where(GRID["tempo"] > (low + high) / 2, 60, 0)), Span(60, 90, 1, 9, even(3)))
    image = picture(rows)
    top, bottom, then, last = (blue(image, spot(rows, "tempo", t, height)) for t, height in ((40, 0.9), (40, 0.1), (80, 0.1), (110, 0.9)))
    assert top > then + 20 and then == last > bottom + 10 and abs(bottom) < 12         # (the last stretch goes on for ever)


def test_each_number_at_its_height(rows):  # noqa: F811
    """What is drawn behind a height is that of the number whose line would be there."""
    show(rows, TEMPO, Row("loudness", (Mark(0, -3.0),)))
    for row in rows.wishes.rows:
        limits = rows.limits(row)
        numbers = np.linspace(*limits, 7)
        heights = np.array([rows.y_of(row, value) for value in numbers])
        assert np.allclose(rows.values_at(row, heights, limits), numbers)


def test_above_a_name_it_is_a_line(rows, advice):  # noqa: F811
    show(rows, KEY)
    advice.tell("key", Span(0, 60, 70, 90, even(1, "busy")), Span(60, 100, 2, 90, even(1, "busy")))
    before, y = picture(rows), round(rows.rect_of(KEY).top()) + 1
    advice.tell("key", Span(0, 60, 0, 90), Span(60, 100, 0, 90))
    none = picture(rows)
    many, few = (int(np.abs(before[y, x] - none[y, x]).max()) for x in (round(rows.view.x_of(t)) for t in (40, 90)))
    assert many > few + 15 > 30
    below = spot(rows, "key", 40, 0.5)
    assert (at(before, below) == at(none, below)).all()


def test_nothing_for_nobody(rows, advice):  # noqa: F811
    """Where one asks for silence, or for nothing, there is nothing to choose from."""
    row = Row("who", (Mark(0, ""), Mark(60)), "voice")
    show(rows, row)
    plain = picture(rows)
    advice.tell("who", Span(0, 60, None, None), Span(60, 100, 40, None), lane="voice")
    assert (picture(rows) == plain).all()


def test_seen_as_a_switch(strip, rows, advice):  # noqa: F811
    show(rows, TEMPO, KEY)
    plain = picture(rows)
    advice.tell("tempo", Span(0, 100, 9, 9, even(50)))
    advice.tell("key", Span(0, 100, 9, 9))
    seen = picture(rows)
    tick(strip.can)
    settle()
    assert (seen != plain).any() and (picture(rows) == plain).all()
    tick(strip.can)
    settle()
    assert (picture(rows) == seen).all()


def test_the_switch_is_remembered(strip):  # noqa: F811
    from hz441.gui.wish_strip import WishStrip

    show(strip.rows, TEMPO)
    assert WishStrip(strip.view).rows.can
    tick(strip.can)
    again = WishStrip(strip.view)
    assert not again.can.isChecked() and not again.rows.can


def test_a_row_without_marks_has_none(rows, advice):  # noqa: F811
    """Though it had one a moment ago."""
    show(rows, Row("tempo", ()))
    plain = picture(rows)
    advice.tell("tempo", Span(0, 100, 9, 9, even(50)))
    assert (picture(rows) == plain).all()


def written(rows, monkeypatch) -> list[str]:  # noqa: F811
    texts = []
    monkeypatch.setattr(wish_paint.Paint, "words", lambda self, box, text, colour, side: texts.append(text))
    rows._changed()
    rows._drawn()
    monkeypatch.undo()
    return [text for text in texts if "song" in text]


def test_the_number_in_a_block(rows, advice, monkeypatch):  # noqa: F811
    """The fewest there are while it lasts; not where there is no room, nor where the walk is free."""
    show(rows, Row("key", (Mark(0, 0), Mark(60, 7), Mark(64, 2), Mark(90))))
    advice.tell("key", Span(0, 30, 70, 90), Span(30, 60, 1, 90), Span(60, 64, 5, 90), Span(64, 90, 0, 90), Span(90, 100, 9, None))
    assert written(rows, monkeypatch) == ["1 song", "no song"]
    rows.show_can(False)
    assert written(rows, monkeypatch) == []


def test_dark_and_pale():
    """None is white; from one song on it is seen, and ten times as many are as much darker again; from a hundred on it stays."""
    dark = wish_paint.dark([0, 1, 10, 100, 900])
    assert dark[0] == 0 < dark[1] and dark[2] - dark[1] == pytest.approx(dark[3] - dark[2]) and dark[4] == dark[3] < 1


# --- in words -------------------------------------------------------------------------------------------


def test_the_tip_says_how_many(rows, advice):  # noqa: F811
    """At the moment under the pointer; nothing before they are counted."""
    show(rows, TEMPO)
    assert "song" not in rows.tip(spot(rows, "tempo", 100))
    advice.tell("tempo", Span(20, 60, 43, 43), Span(60, 80, 5, 32, None, (("key", ""), 31)), Span(80, 130, 32, 32))
    tips = [rows.tip(spot(rows, "tempo", t)).split("\n")[1] for t in (30, 70, 100)]
    assert tips == ["43 songs can do this", "32 songs can do this, 5 of them together with all else that is asked for here; 31 without the row Key", "32 songs can do this"]


def test_the_card_says_it_too(card, advice, strip):  # noqa: F811
    """As soon as they are counted, and again when the wish has changed."""
    there = card(TEMPO, k=1)
    assert not there.can.isVisible()
    advice.tell("tempo", Span(20, 60, 43, 43), Span(60, 120, 1, 1))
    assert there.can.isVisible() and there.can.text() == "1 song can do this"
    advice.tell("tempo", Span(20, 60, 43, 43), Span(60, 120, 12, 12))
    assert there.can.text() == "12 songs can do this"
    assert card(TUNE).can.text() == ""


def test_the_card_of_a_mark_that_fell_later(card, advice, strip, lanes):  # noqa: F811
    """It is counted from where the walk could do it."""
    from hz441.parts_wishes import Told

    lanes.set_plan(walk(TEMPO, told=[Told(0, 0, 20.0), Told(0, 1, 63.0)]))
    advice.tell("tempo", Span(20, 63, 43, 43), Span(63, 120, 7, 7))
    assert card(TEMPO, k=1).can.text() == "7 songs can do this"
    assert advice.asked[-1][0].rows[0].marks[1] == Mark(63, 120.0) and advice.asked[-1][2] == 64


# --- the list of keys -----------------------------------------------------------------------------------


def listed(there) -> list[str]:
    return [there.key.keys.itemText(k) for k in range(there.key.keys.count())]


def test_keys_from_near_to_far(card, advice):  # noqa: F811
    """After the one before, how far each is, and how many songs can play in it; the choice stays."""
    there = card(KEY, k=1)
    assert listed(there)[:3] == ["C / Am – as before", "G / Em – a fifth up", "F / Dm – a fifth down"] and there.key.keys.currentData() == 7
    advice.tell("key", Span(0, 60, 9, 9, np.arange(12)), Span(60, 100, 7, 7, np.arange(12)))
    assert listed(there)[:3] == ["C / Am – as before – no song", "G / Em – a fifth up – 7 songs", "F / Dm – a fifth down – 5 songs"]
    assert there.key.keys.currentData() == 7 and len(set(map(there.key.keys.itemData, range(12)))) == 12


def test_keys_after_one_that_is_not_known(card, lanes, advice):  # noqa: F811
    """There is no near and far then; and how many songs is said all the same."""
    from_g = Row("key", (Mark(100, 2),))
    lanes.set_plan(walk(from_g))
    card(from_g)
    lanes.set_plan(None)
    there = card(from_g)
    assert listed(there)[:2] == ["C / Am", "D♭ / B♭m"]
    advice.tell("key", Span(0, 100, 9, None), Span(100, 101, 7, 7, np.arange(12)))
    assert listed(there)[:3] == ["C / Am – no song", "D♭ / B♭m – 1 song", "D / Bm – 2 songs"]


def test_a_key_chosen_from_the_list(card, strip, advice):  # noqa: F811
    there = card(KEY, k=1)
    advice.tell("key", Span(0, 60, 9, 9, np.arange(12)), Span(60, 100, 7, 7, np.arange(12)))
    pick(there.key.keys, 9)
    assert strip.wishes.row("key").marks[1].value == 9 and there.key.keys.currentData() == 9 and listed(there)[0].startswith("C / Am")


def test_the_first_key_follows_the_walks(card, lanes, advice):  # noqa: F811
    """The one in which it is there; without a walk nothing is before it."""
    from_g = Row("key", (Mark(100, 2),))
    assert listed(card(from_g))[:2] == ["C / Am", "D♭ / B♭m"]
    lanes.set_plan(walk(from_g))
    assert listed(card(from_g))[:2] == ["G / Em – as before", "D / Bm – a fifth up"]


# --- when they are counted --------------------------------------------------------------------------------


def test_nothing_is_counted_until_one_touches_it(rows, advice, lanes):  # noqa: F811
    show(rows, TEMPO)
    assert not advice.asked
    QTest.mouseClick(rows, Qt.MouseButton.LeftButton, pos=spot(rows, "tempo", 100, 0.2))
    assert [mark.at for mark in advice.asked[-1][0].rows[0].marks] == [20, 60, 100]


def test_a_walk_has_them_counted(rows, advice, lanes):  # noqa: F811
    """In the key it has found."""
    show(rows, TEMPO)
    lanes.set_plan(walk(TEMPO))
    settle()
    assert advice.asked and advice.asked[-1][1:] == (lanes.view.plan.did.home, 61)


def test_counted_while_it_is_dragged(rows, advice):  # noqa: F811
    show(rows, TEMPO)
    drag(rows, mark(rows, "tempo", 1), (25, 0), (50, 0), release=False)
    assert [asked[0].rows[0].marks[1].at for asked in advice.asked[-2:]] == [65, 70]
    QTest.mouseRelease(rows, Qt.MouseButton.LeftButton, pos=mark(rows, "tempo", 1))


def test_sections_are_no_question(rows, advice):  # noqa: F811
    """They ask nothing of a song; what comes back with them does, wherever it stands."""
    advice.wake()
    show(rows, Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"))))
    assert not advice.asked
    show(rows, Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"))), Row("key", (Mark(0, 0), Mark(30, 7))))
    (row,), = (asked[0].rows for asked in advice.asked[-1:])
    assert row.what == "key" and [(mark.at, mark.value) for mark in row.marks] == [(0, 0), (30, 7), (60, 0)]


def test_steps_are_counted_as_keys(rows, advice):  # noqa: F811
    advice.wake()
    show(rows, Row("key", (Mark(0, 2), Mark(60, 7, step=True))))
    assert [mark.value for mark in advice.asked[-1][0].rows[0].marks] == [2, 9] and not advice.asked[-1][0].rows[0].marks[1].step
