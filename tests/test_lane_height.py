"""The height of the lanes of a mixed walk and of the rows of wishes above them (`gui.lane_height`): an edge dragged with a real mouse, what gives
way to it, and what a name does with the room."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import said
from hz441.parts import PARTS
from hz441.wishes import Mark, Row, Wishes
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LENGTH, lanes, picture, settle, walk  # noqa: F401 - fixture

LEFT = Qt.MouseButton.LeftButton
ROWS = tuple(Row("busy", (Mark(0, 0.5),), lane) for lane in PARTS) + tuple(Row("loudness", (Mark(0, -3.0),), lane) for lane in PARTS)     # 328 pixels


@pytest.fixture
def view(lanes):  # noqa: F811
    lanes.set_plan(walk())
    settle()
    return lanes.view


def edge(view, part: str, x: int = 300) -> QPoint:
    return QPointF(x, view.lane_rect(part).bottom() + 1).toPoint()


def pull(view, part: str, *by: int) -> None:
    """Drags the lower edge of a lane; `by`: how far from where it was taken, of the screen."""
    ground = view.viewport()
    start = ground.mapToGlobal(edge(view, part))
    QTest.mousePress(ground, LEFT, pos=ground.mapFromGlobal(start))
    for y in by:
        QTest.mouseMove(ground, ground.mapFromGlobal(start + QPoint(0, y)))
        settle()
    QTest.mouseRelease(ground, LEFT, pos=ground.mapFromGlobal(start + QPoint(0, by[-1] if by else 0)))


@pytest.mark.parametrize("part", PARTS)
def test_an_edge_is_dragged(view, part):
    """All lanes get the same height, and the edge stays under the hand."""
    heard, n = said(view.clicked), PARTS.index(part) + 1
    was = edge(view, part).y()
    assert view.lane == 46
    pull(view, part, 13, 20 * n)
    assert view.lane == pytest.approx(66) and edge(view, part).y() == was + 20 * n
    assert {round(view.lane_rect(p).height()) for p in PARTS} == {66} and not heard
    pull(view, part, -30 * n)
    assert view.lane == pytest.approx(36)


def test_no_lower_than_a_line(view):
    pull(view, "drums", -200)
    assert view.lane == 20


def test_no_higher_than_there_is_room(lanes, view):  # noqa: F811
    """The words below stay in sight, and the panel can still be made small."""
    least = lanes.minimumSizeHint().height()
    pull(view, "drums", 5000)
    assert view.lane > 90 and lanes.words.geometry().bottom() == pytest.approx(lanes.height(), abs=4) and not view.verticalScrollBar().isVisible()
    assert view.high.own == pytest.approx(view.lane, abs=0.5)
    assert lanes.minimumSizeHint().height() == least
    lanes.resize(860, least)
    settle()
    assert view.lane == 20 and view.lane_rect("voice").bottom() <= view.viewport().height()


def test_it_is_remembered(view):
    from hz441.gui.part_lanes import LanesView

    pull(view, "bass", 40)
    for high in (66, 20):
        again = LanesView(str, str)
        assert again.high.own == pytest.approx(high) == view.lane
        again.deleteLater()
        pull(view, "bass", -500)


def test_a_double_click_makes_it_as_it_was(view):
    from PySide6.QtCore import QSettings

    pull(view, "bass", 40)
    heard = said(view.clicked)
    QTest.mouseDClick(view.viewport(), LEFT, pos=edge(view, "rest"))
    settle()
    assert view.lane == 46 and view.high.own is None and not QSettings().contains("walks/lanes_height") and not heard


def test_a_click_on_an_edge_changes_nothing(view):
    """Nor does it play."""
    from PySide6.QtCore import QSettings

    heard = said(view.clicked)
    for own in (None, 80.0):
        view.high.own = own
        was = view.lane
        pull(view, "bass")
        ground, at = view.viewport(), edge(view, "bass")
        QTest.mousePress(ground, LEFT, pos=at)
        QTest.mouseMove(ground, at + QPoint(25, 0))
        QTest.mouseRelease(ground, LEFT, pos=at + QPoint(25, 0))
        assert view.high.own == own and view.lane == was and not heard and not QSettings().contains("walks/lanes_height")


def test_the_right_button_takes_no_edge(view):
    """It asks for the menu of a piece."""
    heard, ground = said(view.clicked), view.viewport()
    for at in (edge(view, "bass"), view.lane_rect("bass").center().toPoint()):
        QTest.mousePress(ground, Qt.MouseButton.RightButton, pos=at)
        QTest.mouseMove(ground, at + QPoint(0, 30))
        QTest.mouseRelease(ground, Qt.MouseButton.RightButton, pos=at + QPoint(0, 30))
    assert view.lane == 46 and view.high.own is None and not heard


def test_beside_an_edge_it_plays(view):
    """A click where no edge is, or a double click."""
    heard = said(view.clicked)
    at = QPointF(view.x_of(50), view.lane_rect("bass").bottom() - 5).toPoint()
    QTest.mouseClick(view.viewport(), LEFT, pos=at)
    assert heard == [pytest.approx(50, abs=0.3)] and view.high.hand.hold is None
    view.high.own = 60.0
    QTest.mouseDClick(view.viewport(), LEFT, pos=view.lane_rect("bass").center().toPoint())
    QTest.mouseRelease(view.viewport(), LEFT, pos=view.lane_rect("bass").center().toPoint())
    assert len(heard) == 2 and view.high.own == 60
    view.high.own = None
    QTest.mouseMove(view.viewport(), at + QPoint(0, 30))
    assert view.lane == 46


def test_the_pointer_tells(view):
    for part in PARTS:
        QTest.mouseMove(view.viewport(), edge(view, part))
        assert view.viewport().cursor().shape() == Qt.CursorShape.SplitVCursor
        QTest.mouseMove(view.viewport(), view.lane_rect(part).center().toPoint())
        assert view.viewport().cursor().shape() == Qt.CursorShape.ArrowCursor


# --- the rows above -------------------------------------------------------------------------------


def test_the_rows_give_way(lanes, view):  # noqa: F811
    """By themselves the lanes get what the rows leave; as high as a hand made them, they come first, and the rows are scrolled."""
    lanes.wishes.show_wishes(Wishes(ROWS, LENGTH))
    lanes.resize(860, 480)
    settle()
    assert view.lane < 30
    pull(view, "voice", 60)
    high, seen = view.lane, lanes.wishes.window_.height()
    assert high > 34 and seen < lanes.wishes.rows.sizeHint().height()
    lanes.wishes.show_wishes(Wishes(ROWS + (Row("tempo", (Mark(0, 100.0),)),), LENGTH))
    settle()
    assert view.lane == pytest.approx(high, abs=0.5) and lanes.wishes.window_.height() == pytest.approx(seen, abs=2)
    pull(view, "voice", 2000)
    assert lanes.wishes.window_.height() == pytest.approx(lanes.wishes.window_.least, abs=2) and view.lane > high
    assert view.high.own == pytest.approx(view.lane, abs=0.5)


def test_in_a_steady_hand_it_rests(lanes, view):  # noqa: F811
    """Where the rows give way the picture moves up under the hand: the height goes by the hand and not by that."""
    lanes.wishes.show_wishes(Wishes(ROWS, LENGTH))
    lanes.resize(860, 480)
    settle()
    ground = view.viewport()
    start, top = ground.mapToGlobal(edge(view, "drums")), ground.mapToGlobal(QPoint(0, 0)).y()
    was = view.lane
    QTest.mousePress(ground, LEFT, pos=edge(view, "drums"))
    for x in range(4):
        QTest.mouseMove(ground, ground.mapFromGlobal(start + QPoint(x, 10)))
        settle()
        assert view.lane == pytest.approx(was + 10)
    assert ground.mapToGlobal(QPoint(0, 0)).y() < top
    QTest.mouseRelease(ground, LEFT)


def test_a_small_panel_lowers_them_for_now(lanes, view):  # noqa: F811
    pull(view, "bass", 60)
    assert view.lane == pytest.approx(76)
    lanes.resize(860, 320)
    settle()
    assert view.lane < 46
    lanes.resize(860, 640)
    settle()
    assert view.lane == pytest.approx(76)


# --- the height of a row ----------------------------------------------------------------------------

KEY, TEMPO, LOUD = Row("key", (Mark(0, 0),)), Row("tempo", (Mark(0, 100.0), Mark(40, 120.0))), Row("loudness", (Mark(20, -3.0),), "bass")


@pytest.fixture
def rows(lanes, view):  # noqa: F811
    lanes.wishes.show_wishes(Wishes((KEY, TEMPO, LOUD), LENGTH))
    settle()
    return lanes.wishes.rows


def heights(rows) -> list[int]:
    return [round(rows.rect_of(row).height()) for row in rows.wishes.rows]


def foot(rows, what: str, lane: str = "", x: int = 300) -> QPoint:
    return QPointF(x, rows.rect_of(rows.wishes.row(what, lane)).bottom() + 1).toPoint()


def stretch(rows, what: str, *by: int, lane: str = "", x: int = 300) -> None:
    start = rows.mapToGlobal(foot(rows, what, lane, x))
    QTest.mousePress(rows, LEFT, pos=rows.mapFromGlobal(start))
    for y in by:
        QTest.mouseMove(rows, rows.mapFromGlobal(start + QPoint(0, y)))
        settle()
    QTest.mouseRelease(rows, LEFT, pos=rows.mapFromGlobal(start + QPoint(0, by[-1] if by else 0)))


@pytest.mark.parametrize("what, lane, x, after", [("key", "", 300, [66, 38, 38]), ("tempo", "", 20, [26, 78, 38]), ("loudness", "bass", 300, [26, 38, 78])],
                         ids=["names", "numbers, beside the name", "of a lane"])
def test_a_row_is_dragged(lanes, rows, what, lane, x, after):  # noqa: F811
    """This one only; the others move down, the strip grows with it, and nothing is asked for that was not."""
    changed, cards, was = said(rows.changed), said(rows.cardRequested), foot(rows, what, lane).y()
    assert heights(rows) == [26, 38, 38]
    stretch(rows, what, 15, 40, lane=lane, x=x)
    assert heights(rows) == after and foot(rows, what, lane).y() == was + 40
    assert lanes.wishes.window_.height() == rows.height() == sum(after) + 9 and not changed and not cards and rows.hand is None


def test_how_low_and_how_high_a_row_goes(rows):
    stretch(rows, "tempo", -300)
    assert heights(rows) == [26, 20, 38]
    stretch(rows, "tempo", 900)
    assert heights(rows) == [26, 240, 38]


def test_the_height_of_a_row_is_remembered(rows):
    """Also while the row is away; what is saved and makes no sense counts as nothing."""
    from PySide6.QtCore import QSettings

    from hz441.gui.lane_height import RowHeights

    stretch(rows, "tempo", 40)
    stretch(rows, "loudness", 10, lane="bass")
    again = RowHeights()
    assert [again.of(row) for row in (KEY, TEMPO, LOUD)] == [26, 78, 48] and again.of(Row("loudness", ())) == 38 and again.of(Row("chords", ())) == 30
    for bad in ("[1]", "{", '{"tempo": "high"}', '{"tempo": null}'):
        QSettings().setValue("walks/rows_heights", bad)
        assert RowHeights().own == {}
    QSettings().setValue("walks/rows_heights", '{"tempo": 5, "key": 9000}')
    assert RowHeights().own == {"tempo": 20, "key": 240}


def test_a_double_click_makes_the_row_as_it_was(rows):
    from hz441.gui.lane_height import RowHeights

    changed = said(rows.changed)
    for what in ("key", "tempo"):
        stretch(rows, what, 40)
    QTest.mouseDClick(rows, LEFT, pos=foot(rows, "tempo"))
    settle()
    assert heights(rows) == [66, 38, 38] and RowHeights().own == {"key": 66} and not changed


def test_a_click_on_the_edge_of_a_row_puts_no_mark(rows):
    """Beside it one does, and so does a double click."""
    changed = said(rows.changed)
    stretch(rows, "tempo")
    assert not changed and heights(rows) == [26, 38, 38] and not rows.heights.own
    QTest.mouseClick(rows, LEFT, pos=foot(rows, "tempo") - QPoint(0, 6))
    assert len(changed) == 1 and len(rows.wishes.row("tempo").marks) == 3 and rows.heights.hand.hold is None
    QTest.mouseDClick(rows, LEFT, pos=foot(rows, "tempo", x=500) - QPoint(0, 6))
    assert len(rows.wishes.row("tempo").marks) == 4 and heights(rows) == [26, 38, 38]


def test_the_right_button_takes_no_edge_of_a_row(rows):
    QTest.mousePress(rows, Qt.MouseButton.RightButton, pos=foot(rows, "tempo"))
    assert rows.heights.hand.hold is None
    QTest.mouseRelease(rows, Qt.MouseButton.RightButton, pos=foot(rows, "tempo"))


def test_the_pointer_tells_over_the_rows(rows):
    for row in rows.wishes.rows:
        at = foot(rows, row.what, row.lane, 500)
        QTest.mouseMove(rows, at)
        assert rows.cursor().shape() == Qt.CursorShape.SplitVCursor and rows.tip(at).startswith("Drag: a higher or lower row")
        middle = QPointF(500, rows.rect_of(row).center().y()).toPoint()
        QTest.mouseMove(rows, middle)
        assert rows.cursor().shape() == Qt.CursorShape.ArrowCursor and "higher" not in rows.tip(middle)


def test_numbers_have_more_room_in_a_high_row(rows):
    """Between the lowest and the highest; a mark is where its number is."""
    tempo = rows.wishes.row("tempo")

    def apart() -> float:
        return rows.point_of(tempo, 0).y() - rows.point_of(tempo, 1).y()

    few = apart()
    stretch(rows, "tempo", 78)
    assert apart() == pytest.approx(few * (116 - 12) / (38 - 12))
    assert rows.value_at(tempo, rows.point_of(tempo, 1).y()) == 120


# --- what a name does with it ---------------------------------------------------------------------


def test_a_name_goes_on_in_the_next_line(view):
    from PySide6.QtGui import QFontMetricsF

    from hz441.gui.part_lanes import folded

    metrics = QFontMetricsF(view.font())
    wide = metrics.horizontalAdvance("Somebody and the") + 1
    text = "Somebody and the others – A long song"
    assert folded(text, 9000.0, 3, metrics) == [text]
    assert " ".join(folded(text, wide, 9, metrics)) == text and len(folded(text, wide, 9, metrics)) == 3
    one, two = folded(text, wide, 1, metrics), folded(text, wide, 2, metrics)
    assert len(one) == 1 and one[0].endswith("…") and two[0] == "Somebody and the" and two[1].endswith("…")
    assert folded("Incomprehensibilities of it", metrics.horizontalAdvance("Incompre"), 2, metrics)[0].endswith("…")


@pytest.mark.parametrize("up, source, room, words", [
    (0, "bass", 1, ["Somebody – A song"]), (2, "bass", 1, ["+2 Somebody – A song"]), (0, "piano", 1, ["Piano: Somebody – A song"]),
    (0, "bass", 2, ["Somebody – A song", "from 0:07"]), (-1, "piano", 2, ["−1 Somebody – A song", "Piano, from 0:07"]),
    (0, "bass", 4, ["Somebody – A song", "from 0:07"])], ids=["a line", "moved", "who", "two lines", "all of it", "no more than there is to say"])
def test_what_is_written_in_a_piece(view, up, source, room, words):
    import dataclasses

    from PySide6.QtGui import QFontMetricsF

    piece = dataclasses.replace(view.plan.lanes["bass"].pieces[0], up=up, source=source, start=7.0)
    assert view._words(piece, 9000.0, room, QFontMetricsF(view.font())) == words


def test_higher_lanes_say_more(view):
    """A narrow piece has its name over more lines."""
    view.scale = 2.0
    view.grown()
    view._label = lambda _tid: "Somebody and the others with a long name, who play a song with a long name, and then another one"

    def lines() -> int:
        box = view.lane_rect("drums")
        part = picture(view.viewport())[round(box.top()) + 2:round(box.bottom()) - 2, round(view.x_of(4)):round(view.x_of(110))]
        ink = (np.abs(part - np.median(part, (0, 1))).max(2) > 60).any(1)
        return int((np.diff(ink.astype(int)) == 1).sum() + ink[0])

    few = lines()
    pull(view, "drums", 40)
    assert lines() >= few + 2
