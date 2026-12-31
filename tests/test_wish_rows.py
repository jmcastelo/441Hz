"""The strip of wishes above the lanes of a mixed walk (M57): its rows, moved with a real mouse (`gui.wish_rows`), and what they show. The
card of a mark and the strip around the rows: `test_wish_strip.py`; the walk that goes by them: `test_planned_again.py`."""


import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import said
from hz441.parts import PARTS
from hz441.parts_walk import PartPiece, PartsPlan
from hz441.parts_wishes import Did, Told
from hz441.shadow import ShadowPlan
from hz441.walk import WalkOptions
from hz441.wishes import Mark, Row, Wishes
from test_mixer import app  # noqa: F401 - fixture

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
LENGTH = 120.0
TEMPO = Row("tempo", (Mark(20, 100.0), Mark(60, 120.0)))
TUNE = Row("who", (Mark(0, "voice"), Mark(60, "saxophone", along=True)), "voice")


def walk(*rows, told=(), beats=240, fade=0.0) -> PartsPlan:
    """Of two minutes at 120 beats a minute: a piece in each lane, whose bass is calm and then busy, and a harmony in C, from half-way on in G."""
    plans = {part: ShadowPlan(7, WalkOptions(mix="patchwork"), [PartPiece(
        0.0, beats / 2, 7, 0.0, 0.0, 0.0, source_length=beats / 2, lane=part, source=part, beats=beats, fade=(0.0, fade))]) for part in PARTS}
    keys = np.zeros((beats // 4, 12), np.float32)
    keys[:30, 0], keys[30:, 7] = 1.0, 1.0
    did = Did(keys, {"bass": ((0.0, 60.0, 0.1), (60.0, 120.0, 0.9))})
    return PartsPlan(plans, grid=[k / 2 for k in range(beats + 1)], wishes=Wishes(rows, LENGTH), told=tuple(told), did=did)


@pytest.fixture
def lanes(app):  # noqa: F811
    """The lanes with their strip, five pixels a second, for a walk of two minutes that is still to be made."""
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QColor

    from hz441.gui.part_lanes import PartLanes

    QSettings().clear()
    made = PartLanes(lambda tid: "Somebody – A song", lambda tid: QColor("#80a0c0"))
    made.resize(860, 640)
    made.view.scale = 5.0
    made.wishes.show()
    made.wishes.set_length(LENGTH)
    made.show()
    yield made
    made.close()


@pytest.fixture
def rows(lanes):
    return lanes.wishes.rows


def show(rows, *wanted) -> None:
    rows.parent().parent().parent().show_wishes(Wishes(wanted, LENGTH))
    settle()


def settle() -> None:
    from PySide6.QtWidgets import QApplication

    for _ in range(5):
        QApplication.processEvents()


def spot(rows, what, t, height=0.5, lane="") -> QPoint:
    """The place of a moment in a row; `height`: 0 at its bottom, 1 at its top."""
    box = rows.rect_of(rows.wishes.row(what, lane))
    return QPointF(rows.view.x_of(t), box.bottom() - height * box.height()).toPoint()


def mark(rows, what, k, lane="") -> QPoint:
    return rows.point_of(rows.wishes.row(what, lane), k).toPoint()


def marks(rows, what, lane="") -> tuple:
    return rows.wishes.row(what, lane).marks


def drag(rows, start: QPoint, *by, release=True) -> None:
    QTest.mousePress(rows, LEFT, pos=start)
    for x, y in by:
        QTest.mouseMove(rows, start + QPoint(x, y))
    if release:
        QTest.mouseRelease(rows, LEFT, pos=start + QPoint(*by[-1]) if by else start)


def right_click(rows, at: QPoint) -> None:
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(rows, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, at, rows.mapToGlobal(at)))


# --- a new mark -----------------------------------------------------------------------------------


def test_a_click_puts_a_number(rows):
    """Where one clicks, in whole seconds, as high as one clicks. A number needs no card."""
    show(rows, Row("loudness", ()))
    changed, cards = said(rows.changed), said(rows.cardRequested)
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "loudness", 40.2, 0.99))
    assert marks(rows, "loudness") == (Mark(40, 6.0),) and changed == [rows.wishes] and not cards
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "loudness", 80, 0.01))
    assert marks(rows, "loudness") == (Mark(40, 6.0), Mark(80, -12.0)) and len(changed) == 2


def test_a_new_mark_can_be_dragged_at_once(rows):
    show(rows, Row("busy", (), "bass"))
    changed = said(rows.changed)
    drag(rows, spot(rows, "busy", 40, 0.5, "bass"), (30, 0), (50, -60), release=False)
    assert marks(rows, "busy", "bass") == (Mark(50, 1.0),) and not changed and rows.view.mark == 50
    QTest.mouseRelease(rows, LEFT, pos=spot(rows, "busy", 50, 0.5, "bass"))
    assert len(changed) == 1 and rows.view.mark is None and rows.hand is None


def test_a_mark_within_a_glide_glides_on(rows):
    show(rows, Row("tempo", (Mark(0, 100.0, glide=True), Mark(100, 120.0))))
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "tempo", 50))
    assert [m.glide for m in marks(rows, "tempo")] == [True, True, False]
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "tempo", 110))
    assert [m.glide for m in marks(rows, "tempo")] == [True, True, False, False]


def test_a_mark_keeps_a_second_from_its_neighbours(rows):
    """However near one clicks; the hand only takes a mark that is under it."""
    show(rows, Row("tempo", (Mark(20, 60.0), Mark(60, 200.0))))
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "tempo", 20, 0.95))
    assert [m.at for m in marks(rows, "tempo")] == [20, 21, 60]
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "tempo", 59.8, 0.1))
    assert [m.at for m in marks(rows, "tempo")] == [20, 21, 59, 60]


def test_a_new_name_asks_for_its_card(rows):
    """It says at first what holds there already: the mark before it, or the lane's own part."""
    show(rows, Row("who", (Mark(30, "trumpet"),), "voice"), Row("who", (), "drums"))
    cards = said(rows.cardRequested)
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 60, lane="voice"))
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 10, lane="voice"))
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", 10, lane="drums"))
    assert marks(rows, "who", "voice") == (Mark(10, "voice"), Mark(30, "trumpet"), Mark(60, "trumpet"))
    assert marks(rows, "who", "drums") == (Mark(10, "drums"),)
    assert [(card[0].lane, card[0].k, card[2]) for card in cards] == [("voice", 1, True), ("voice", 0, True), ("drums", 0, True)]


def test_after_nobody_or_a_free_mark(rows):
    show(rows, Row("who", (Mark(10, ""), Mark(60)), "bass"))
    for t in (30, 90):
        QTest.mouseClick(rows, LEFT, pos=spot(rows, "who", t, lane="bass"))
    assert [m.value for m in marks(rows, "who", "bass")] == ["", "", None, "bass"]


def test_a_new_key_is_the_one_there(lanes, rows):
    """That of the mark before, by its name; or the one that the walk plays there; C, if nothing is planned."""
    show(rows, Row("key", (Mark(40, 7, step=True),)))
    QTest.mouseClick(rows, LEFT, pos=spot(rows, "key", 20))
    assert marks(rows, "key")[0] == Mark(20, 0)
    lanes.set_plan(walk())
    show(rows, Row("key", (Mark(20, 2), Mark(40, 7, step=True), Mark(70))))
    for t in (50, 110, 5):
        QTest.mouseClick(rows, LEFT, pos=spot(rows, "key", t))
    assert [(m.at, m.value, m.step) for m in marks(rows, "key")] == [(5, 0, False), (20, 2, False), (40, 7, True), (50, 9, False), (70, None, False),
                                                                    (110, 7, False)]


# --- a mark is moved --------------------------------------------------------------------------------


def test_a_mark_moved_in_time(rows):
    """Its value stays, as long as the hand does not go up or down; the lanes show where it is."""
    show(rows, TEMPO)
    changed = said(rows.changed)
    drag(rows, mark(rows, "tempo", 0), (20, 1), (52, 3), release=False)
    assert marks(rows, "tempo")[0] == Mark(30, 100.0) and rows.view.mark == 30 and not changed
    QTest.mouseRelease(rows, LEFT, pos=mark(rows, "tempo", 0))
    assert changed == [rows.wishes] and rows.view.mark is None


def test_a_mark_moved_up(rows):
    """Its moment stays, as long as the hand does not go sideways."""
    show(rows, Row("tempo", (Mark(20, 100.0), Mark(60, 120.0))))
    drag(rows, mark(rows, "tempo", 0), (3, -9))
    low, high = 88, 132                                 # what the row shows: twelve beyond the marks
    assert marks(rows, "tempo")[0].at == 20 and marks(rows, "tempo")[0].value == pytest.approx(100 + 9 / 26 * (high - low), abs=1)


def test_both_at_once(rows):
    show(rows, Row("loudness", (Mark(20, 0.0),)))
    drag(rows, mark(rows, "loudness", 0), (100, 13))
    assert marks(rows, "loudness") == (Mark(40, -9.0),)


def test_a_mark_does_not_pass_its_neighbours(rows):
    show(rows, TEMPO)
    drag(rows, mark(rows, "tempo", 0), (500, 0))
    assert [m.at for m in marks(rows, "tempo")] == [59, 60]
    drag(rows, mark(rows, "tempo", 1), (600, 0))
    assert [m.at for m in marks(rows, "tempo")] == [59, 119]            # nor the walk's end
    drag(rows, mark(rows, "tempo", 0), (-600, 0))
    assert [m.at for m in marks(rows, "tempo")] == [0, 119]


def test_without_an_end_a_mark_goes_anywhere(lanes, rows):
    show(rows, TEMPO)
    lanes.wishes.set_length(None)
    drag(rows, mark(rows, "tempo", 1), (450, 0))
    assert marks(rows, "tempo")[1].at == 150


def test_a_number_stays_within_its_row(rows):
    """What the row shows while the hand holds it does not change under it."""
    show(rows, TEMPO)
    limits = rows.limits(rows.wishes.row("tempo"))
    drag(rows, mark(rows, "tempo", 1), (0, -200), release=False)
    assert marks(rows, "tempo")[1].value == limits[1] == 132 and rows.limits(rows.wishes.row("tempo")) == limits
    QTest.mouseRelease(rows, LEFT, pos=QPoint(0, 0))
    assert rows.limits(rows.wishes.row("tempo"))[1] == 144


def test_names_and_free_marks_move_in_time_only(rows):
    show(rows, TUNE, Row("busy", (Mark(20), Mark(60, 0.5)), "bass"))
    drag(rows, mark(rows, "who", 1, "voice"), (50, 30))
    drag(rows, mark(rows, "busy", 0, "bass"), (50, -15))
    assert marks(rows, "who", "voice")[1] == Mark(70, "saxophone", along=True) and marks(rows, "busy", "bass")[0] == Mark(30)


def test_a_hand_that_trembles_moves_nothing(rows):
    """It asks for the card of the mark."""
    show(rows, TEMPO)
    changed, cards = said(rows.changed), said(rows.cardRequested)
    drag(rows, mark(rows, "tempo", 1), (3, 2), (-2, -3))
    assert rows.wishes.row("tempo") == TEMPO and not changed and [(card[0].what, card[0].k, card[2]) for card in cards] == [("tempo", 1, False)]


def test_only_the_left_button_moves(rows):
    show(rows, TEMPO)
    QTest.mousePress(rows, RIGHT, pos=mark(rows, "tempo", 0))
    assert rows.hand is None
    QTest.mouseRelease(rows, RIGHT, pos=mark(rows, "tempo", 0))
    drag(rows, mark(rows, "tempo", 0), (50, 0), release=False)
    QTest.mouseRelease(rows, RIGHT, pos=mark(rows, "tempo", 0))
    assert rows.hand is not None                        # (the left one holds on)
    QTest.mouseRelease(rows, LEFT, pos=mark(rows, "tempo", 0))
    assert rows.hand is None and marks(rows, "tempo")[0].at == 30


# --- the rest of the hand ----------------------------------------------------------------------------


def test_a_row_is_taken_away(rows):
    show(rows, TEMPO, TUNE)
    changed = said(rows.changed)
    QTest.mouseClick(rows, LEFT, pos=rows.close_rect(rows.wishes.row("tempo")).center().toPoint())
    assert [row.what for row in rows.wishes.rows] == ["who"] and len(changed) == 1


def test_beside_the_rows_nothing_happens(rows):
    """On a row's name, and under the last row."""
    show(rows, TEMPO)
    changed = said(rows.changed)
    QTest.mouseClick(rows, LEFT, pos=QPoint(40, 10))
    QTest.mouseClick(rows, LEFT, pos=QPoint(300, rows.height() + 5))
    assert not changed and rows.hand is None


def test_a_right_click_asks_for_the_card(rows):
    """Of the mark under it, or of the one that holds there; before the first there is none."""
    show(rows, TEMPO)
    cards = said(rows.cardRequested)
    for t in (5, 21, 40, 100):
        right_click(rows, spot(rows, "tempo", t, 0.9))
    right_click(rows, QPoint(20, 10))
    assert [(card[0].k, card[2]) for card in cards] == [(0, False), (0, False), (1, False)]


def test_the_wheel_goes_along_the_walk(lanes, rows):
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    show(rows, TEMPO)
    lanes.view.scale = 20.0
    lanes.view.grown()
    at, none = QPointF(300, 10), QPoint()
    QApplication.sendEvent(rows, QWheelEvent(at, rows.mapToGlobal(at), none, QPoint(0, -120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                             Qt.ScrollPhase.NoScrollPhase, False))
    assert lanes.view.horizontalScrollBar().value() > 0


def test_the_pointer_says_what_it_can_do(rows):
    show(rows, TEMPO, TUNE)
    shapes = []
    for at in (mark(rows, "tempo", 0), mark(rows, "who", 1, "voice"), spot(rows, "tempo", 100), rows.close_rect(rows.wishes.rows[0]).center().toPoint()):
        QTest.mouseMove(rows, at)
        shapes.append(rows.cursor().shape())
    shape = Qt.CursorShape
    assert shapes == [shape.SizeAllCursor, shape.SizeHorCursor, shape.ArrowCursor, shape.PointingHandCursor]


# --- what came of them -------------------------------------------------------------------------------


@pytest.fixture
def planned(lanes, rows):
    """A walk planned with two marks: the first fell a little later, the second could not be met."""
    show(rows, TEMPO)
    lanes.set_plan(walk(TEMPO, told=[Told(0, 0, 22.0), Told(0, 1, 60.0, "the nearest is 110 beats a minute")]))
    settle()
    return rows


def test_a_mark_stands_where_it_fell(planned):
    """And the hand takes it there; one that was moved stands where it was put."""
    row = planned.wishes.row("tempo")
    assert planned.moment(row, 0) == 22 and planned.point_of(row, 0).x() == planned.view.x_of(22)
    drag(planned, mark(planned, "tempo", 0), (25, 0), release=False)
    assert marks(planned, "tempo")[0].at == 27 and planned.moment(planned.wishes.row("tempo"), 0) == 27
    QTest.mouseRelease(planned, LEFT, pos=mark(planned, "tempo", 0))
    assert planned.moment(planned.wishes.row("tempo"), 0) == 27


def test_tips(planned):
    """What a mark asks for, that it was not met and why; and what is there before the first."""
    tip = planned.tip(spot(planned, "tempo", 100))
    assert tip.startswith("Tempo: 120 beats a minute from 1:00 (50 %)\nNot met: the nearest is 110 beats a minute\n")
    assert "Not met" not in planned.tip(mark(planned, "tempo", 0)) and "as it likes" in planned.tip(spot(planned, "tempo", 3))
    show(planned, Row("key", (Mark(20, 2), Mark(60, 7, step=True))))
    assert planned.tip(spot(planned, "key", 90)).startswith("Key: A / F♯m (a fifth up) from 1:00")
    assert planned.tip(QPoint(5, 10)) == "Take this row away" and planned.tip(QPoint(40, 10)) == planned.tip(QPoint(300, 900)) == ""


def test_a_walk_told_of_other_rows(lanes, rows):
    """What was told belongs to the marks it was told of."""
    show(rows, Row("tempo", (Mark(20, 90.0),)), Row("busy", (Mark(20, 0.5),), "bass"))
    lanes.set_plan(walk(Row("busy", (Mark(20, 0.5),), "bass"), told=[Told(0, 0, 21.0, "no")]))
    assert rows.fell(rows.wishes.row("tempo"), 0) is None and rows.fell(rows.wishes.row("busy", "bass"), 0).at == 21
    lanes.set_plan(walk(TEMPO, told=[Told(1, 0, 21.0), Told(0, 2, 21.0)]))         # (as while the walk is being planned by others)
    assert not rows.told
    lanes.set_plan(None)
    assert rows.fell(rows.wishes.row("busy", "bass"), 0) is None


def test_the_numbers_that_a_row_shows(lanes, rows):
    """Those of its marks and of the walk, with some room; a loudness under −12 dB needs a taller scale."""
    show(rows, Row("tempo", ()), Row("loudness", (Mark(0, -6.0),)), Row("busy", (), "bass"))
    tempo, loudness, busy = rows.wishes.rows
    assert rows.limits(tempo) == (68, 142) and rows.limits(loudness) == (-12, 6) and rows.limits(busy) == (0, 1)
    lanes.set_plan(walk())
    assert rows.limits(tempo) == (108, 132)
    rows.show_did(False)
    assert rows.limits(tempo) == (68, 142)
    show(rows, Row("loudness", (Mark(0, -14.0),)), Row("tempo", (Mark(0, 45.0), Mark(9, 235.0))))
    assert [rows.limits(row) for row in rows.wishes.rows] == [(-20, 6), (40, 240)]


# --- the picture ------------------------------------------------------------------------------------


def picture(widget) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., :3].astype(int)


def at(image, spot: QPoint) -> np.ndarray:
    return image[spot.y(), spot.x()]


def test_blocks_have_the_colours_of_their_names(rows):
    """Who plays, and a key; a free one has none."""
    from hz441.gui.part_colours import COLOURS

    show(rows, Row("key", (Mark(0, 0), Mark(40, 7), Mark(80))), TUNE)
    image = picture(rows)
    voice, sax = (np.array(COLOURS[name].getRgb()[2::-1]) for name in ("voice", "saxophone"))
    assert np.abs(at(image, spot(rows, "who", 50, lane="voice")) - voice).max() < 50 > np.abs(at(image, spot(rows, "who", 110, lane="voice")) - sax).max()
    c, g, free = (at(image, spot(rows, "key", t, 0.7)) for t in (30, 70, 110))
    assert np.abs(c - g).max() > 30 and np.ptp(free) < 12


def test_what_was_not_met_is_pale(lanes, rows):
    show(rows, TUNE)
    lanes.set_plan(walk(TUNE, told=[Told(0, 0, 0.0), Told(0, 1, 60.0)]))
    met = picture(rows)
    lanes.set_plan(walk(TUNE, told=[Told(0, 0, 0.0), Told(0, 1, 60.0, "no trumpet")]))
    there = spot(rows, "who", 110, lane="voice")
    image = picture(rows)
    assert np.ptp(at(image, there)) < 0.6 * np.ptp(at(met, there)) and (at(image, spot(rows, "who", 50, lane="voice")) == at(met, spot(
        rows, "who", 50, lane="voice"))).all()


def yellow(image, x: int, box) -> list[float]:
    """The heights in a row (0–1 from its bottom) where a column of the picture has the colour of a number's line."""
    column = image[round(box.top()):round(box.bottom()), x]
    lit = np.flatnonzero((column[:, 2] > 150) & (column[:, 2] - column[:, 0] > 60))
    return [1 - (k + 0.5) / box.height() for k in lit]


def test_words_can_be_read_on_any_colour():
    from PySide6.QtGui import QColor

    from hz441.gui.wish_paint import _on

    assert [_on(QColor(colour)).lightnessF() < 0.5 for colour in ("white", "#ffd166", "#90ee90", "black", "#203080", "#a01010")] == [True] * 3 + [False] * 3


def test_a_number_is_a_line(rows):
    """Level from its mark on, and slanting where it glides; nothing before the first mark, nor where the walk is free."""
    row = Row("loudness", (Mark(20, -12.0, glide=True), Mark(60, 6.0), Mark(100)))
    show(rows, row)
    image, box = picture(rows), rows.rect_of(row)
    level = [np.mean(yellow(image, round(rows.view.x_of(t)), box) or [np.nan]) for t in (10, 30, 40, 50, 95, 110)]
    assert np.allclose(level[1:5], [0.13 + 0.74 * share for share in (0.25, 0.5, 0.75, 1.0)], atol=0.04) and np.isnan([level[0], level[5]]).all()


def test_the_line_of_a_number(lanes, rows):
    """A dot where it begins, larger than the line; whole if it was met, else dashed."""
    show(rows, TEMPO)
    across = {}
    for why in ("", "no"):
        lanes.set_plan(walk(TEMPO, told=[Told(0, 0, 20.0), Told(0, 1, 60.0, why)]))
        y = round(rows.y_of(TEMPO, TEMPO.marks[1].value))
        across[why] = picture(rows).mean(-1)[y, round(rows.view.x_of(80)):round(rows.view.x_of(110))]
    assert np.ptp(across[""]) < 12 and np.ptp(across["no"]) > 60
    dot, image = mark(rows, "tempo", 1), picture(rows).mean(-1)
    assert abs(image[dot.y() + 3, dot.x()] - image[dot.y() + 3, dot.x() - 12]) > 45


def test_a_number_that_jumps(rows):
    """A thin line leads from the one to the other; not where it glides."""
    show(rows, Row("loudness", (Mark(20, -12.0), Mark(40, 6.0, glide=True), Mark(60, -12.0), Mark(80))))
    image, box = picture(rows), rows.rect_of(rows.wishes.rows[0])
    between = slice(round(box.top()) + 14, round(box.bottom()) - 14)
    there = [np.ptp(image[between, round(rows.view.x_of(t)) - 2:round(rows.view.x_of(t)) + 3], 1).max() for t in (40, 60, 70)]
    assert there[0] > 40 and max(there[1:]) < 12


@pytest.mark.parametrize("row, t", [
    (Row("tempo", (Mark(0, 100.0),)), 90), (Row("busy", (Mark(0, 0.5),), "bass"), 90), (Row("key", (Mark(0, 7),)), 90), (Row("loudness", (Mark(0, 0.0),)), 118)])
def test_what_the_walk_did_is_a_switch(lanes, rows, row, t):
    """In grey: its tempo, how busy it is, how much of it lies in the key, how it fades out at its end."""
    show(rows, row)
    lanes.set_plan(walk(row, fade=1.0))
    box, x = rows.rect_of(row), round(rows.view.x_of(t))
    seen = picture(rows)[round(box.top()):round(box.bottom()), x - 1:x + 2]
    rows.show_did(False)
    assert np.abs(seen - picture(rows)[round(box.top()):round(box.bottom()), x - 1:x + 2]).max() > 40


def test_the_walks_own_tempo(lanes, rows):
    """A grey line at its height, from the walk's beginning to its end."""
    row = Row("tempo", (Mark(20, 100.0),))
    show(rows, row)
    lanes.set_plan(walk(row))
    image, x = picture(rows).mean(-1), [round(rows.view.x_of(t)) for t in (5, 60, 110)]
    y = round(rows.y_of(row, 120.0))
    assert np.abs(image[y - 1:y + 1, x] - image[y + 5, x]).max(0).min() > 30


def test_nothing_is_drawn_over_the_names(lanes, rows):
    """However far one has gone along the walk."""
    show(rows, TEMPO, TUNE, Row("key", (Mark(0, 0),)))
    names = picture(rows)[:, :rows.view.gutter - 6]
    lanes.view.scale = 20.0
    lanes.view.grown()
    lanes.view.horizontalScrollBar().setValue(300)
    settle()
    assert (picture(rows)[:, :rows.view.gutter - 6] == names).all()


def test_the_bar_under_a_key(lanes, rows):
    """Light where the harmony lies in the key, dark where not."""
    row = Row("key", (Mark(0, 0),))
    show(rows, row)
    lanes.set_plan(walk(row))
    image, y = picture(rows), round(rows.rect_of(row).bottom()) - 2
    inside, outside = (image[y, round(rows.view.x_of(t + 1))].mean() for t in (30, 90))
    assert abs(inside - outside) > 80


def test_the_overlay_says_what_the_hand_holds(rows):
    show(rows, TEMPO, TUNE)
    before = picture(rows)
    drag(rows, mark(rows, "who", 1, "voice"), (50, 0), release=False)
    moved = picture(rows)
    QTest.mouseRelease(rows, LEFT, pos=mark(rows, "who", 1, "voice"))
    after = picture(rows)
    beside = spot(rows, "who", 100, 0.1, "voice")
    assert (at(moved, beside) != at(after, beside)).any() and (at(after, beside) == at(before, beside)).all()


def test_a_number_in_the_hand_is_said_once(rows, monkeypatch):
    """Beside it, with the moment; not also at its line."""
    from hz441.gui.wish_paint import Paint

    texts, words = [], Paint.words
    monkeypatch.setattr(Paint, "words", lambda self, box, text, *how: (texts.append(text), words(self, box, text, *how)))
    show(rows, TEMPO)
    rows.grab()
    assert {"100", "120"} < set(texts)
    drag(rows, mark(rows, "tempo", 0), (0, 5), (0, 0), release=False)
    texts.clear()
    rows.show_did(True)                                     # (drawn anew)
    rows.grab()
    assert {"120", "0:20 (17 %): 100 beats a minute"} < set(texts) and "100" not in texts
    QTest.mouseRelease(rows, LEFT, pos=mark(rows, "tempo", 0))


def test_the_playhead_draws_nothing_anew(lanes, rows, monkeypatch):
    """It moves thirty times a second: only it is drawn then. All else has the rows drawn anew."""
    from PySide6.QtGui import QPalette

    from hz441.gui.wish_paint import Paint

    show(rows, TEMPO, TUNE)
    lanes.set_plan(walk(TEMPO))
    drawn, row = [], Paint.row
    monkeypatch.setattr(Paint, "row", lambda self, one: (drawn.append(one.what), row(self, one)))
    rows.grab()
    drawn.clear()
    for t in (10.0, 20.0):
        lanes.set_time(t)
        x = round(rows.view.x_of(t))
        assert picture(rows)[5, x].tolist() != picture(rows)[5, x + 6].tolist()
    assert not drawn
    light = QPalette(rows.palette())
    light.setColor(QPalette.ColorRole.Base, Qt.GlobalColor.yellow)
    for change in (lambda: rows.view._set_scale(20.0), lambda: rows.view.horizontalScrollBar().setValue(40), lambda: lanes.set_plan(walk(TEMPO, TUNE)),
                   lambda: rows.show_did(False), lambda: rows.setPalette(light), lambda: lanes.wishes.set_length(130.0), lanes.grown):
        change()
        settle()
        rows.grab()
        assert drawn[-2:] == ["tempo", "who"], change
        drawn.clear()


def test_an_empty_row_says_what_to_do(rows):
    show(rows, Row("tempo", ()))
    empty = picture(rows)
    show(rows, Row("tempo", (Mark(119, 100.0),)))
    x = round(rows.view.x_of(0))
    assert np.abs(empty[:, x:x + 100] - picture(rows)[:, x:x + 100]).max() > 60


def test_every_row_at_once(lanes, rows):
    """All of them, with every kind of mark, on a walk that goes by them; the playhead stands over them all."""
    wanted = (Row("key", (Mark(0, 3), Mark(30, 7, step=True), Mark(60))), TEMPO, Row("loudness", (Mark(0, -14.0, glide=True), Mark(50, 3.0))),
              Row("who", (Mark(0, ""), Mark(20, "percussion,drums")), "drums"), Row("busy", (Mark(0, 0.1), Mark(50)), "bass"), TUNE)
    show(rows, *wanted)
    lanes.set_plan(walk(*wanted, fade=1.0))
    lanes.set_time(45.0)
    x = round(rows.view.x_of(45))
    assert rows.height() == sum(rows.rect_of(row).height() + 3 for row in wanted)
    assert (picture(rows)[3:-6, x].min(1) > 180).mean() > 0.95 or (picture(rows)[3:-6, x].max(1) < 60).mean() > 0.95     # (a light or a dark theme)


