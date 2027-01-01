"""How much of a mixed walk is seen in its lanes and in the rows of wishes above them, and how a hand moves along it (`gui.lane_zoom`): the wheel,
a drag and the buttons beside the ruler, with a real mouse; and how the picture keeps up with the playhead."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QFontMetricsF
from PySide6.QtTest import QTest

from helpers import said
from hz441.wishes import Wishes
from test_lanes_axis import NONE, SHIFT, turn
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LENGTH, TEMPO, TUNE, lanes, picture, settle, walk  # noqa: F401 - fixture

LEFT = Qt.MouseButton.LeftButton
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def view(lanes):  # noqa: F811
    """Of two minutes, ten pixels a second, seen from half a minute on."""
    lanes.set_plan(walk())
    lanes.wishes.show_wishes(Wishes((TEMPO, TUNE), LENGTH))
    lanes.view._set_scale(10.0)
    lanes.view.horizontalScrollBar().setValue(300)
    settle()
    return lanes.view


def over(lanes, where: str):  # noqa: F811
    return {"lanes": lanes.view.viewport(), "ruler": lanes.ruler, "rows": lanes.wishes.rows}[where]


def at(view) -> int:
    return view.horizontalScrollBar().value()


def middle(view) -> float:
    return view.time_at((view.gutter + view.viewport().width()) / 2)


def pull(widget, start: QPoint, *by: int, release=True, button=LEFT) -> None:
    """A drag to the side, in steps; `by`: how far from where it began."""
    QTest.mousePress(widget, button, pos=start)
    for x in by:
        QTest.mouseMove(widget, start + QPoint(x, 0))
    if release:
        QTest.mouseRelease(widget, button, pos=start + QPoint(by[-1], 0))


def run(view, a: float, b: float) -> None:
    """The walk plays from a moment to another."""
    for t in np.arange(a, b, 0.1):
        view.set_time(float(t))
    view.set_time(b)


# --- the wheel ------------------------------------------------------------------------------


@pytest.mark.parametrize("keys", [NONE, CTRL], ids=["alone", "with Ctrl"])
@pytest.mark.parametrize("where", ["lanes", "ruler", "rows"])
def test_the_wheel_zooms(lanes, view, where, keys):  # noqa: F811
    """Closer and back again; what is under the pointer stays there."""
    under = view.time_at(400)
    turn(over(lanes, where), 2, keys)
    assert view.scale == pytest.approx(15.625) and view.time_at(400) == pytest.approx(under, abs=0.1)
    turn(over(lanes, where), -2, keys)
    assert view.scale == pytest.approx(10) and view.time_at(400) == pytest.approx(under, abs=0.2)


def test_a_wheel_without_notches(view):
    """Of a touchpad: as far as it is turned."""
    turn(view.viewport(), 0.25)
    assert view.scale == pytest.approx(10 * 1.25 ** 0.25)


def test_over_the_names_the_beginning_stays(lanes, view):  # noqa: F811
    first = view.time_at(view.gutter)
    turn(lanes.wishes.rows, 3, x=30)
    assert view.scale > 15 and view.time_at(view.gutter) == pytest.approx(first, abs=0.1)


@pytest.mark.parametrize("where", ["lanes", "ruler", "rows"])
def test_the_wheel_goes_along_the_walk(lanes, view, where):  # noqa: F811
    """With Shift, or turned sideways."""
    for how in ({"steps": 1, "keys": SHIFT}, {"steps": 0, "sideways": 1}, {"steps": 0.3, "sideways": 1}):
        turn(over(lanes, where), **how)
        back = at(view)
        assert back < 300
        turn(over(lanes, where), **{k: -v if isinstance(v, (int, float)) and k != "keys" else v for k, v in how.items()})
        assert at(view) == 300 and view.scale == 10


# --- how far --------------------------------------------------------------------------------


def whole(view) -> bool:
    """All of the walk is in sight, and as large as it can be."""
    return view.x_of(0) == view.gutter and 0 < view.viewport().width() - view.x_of(view.extent) < 20 and not view.horizontalScrollBar().maximum()


def test_zooming_out_stops_when_all_is_in_sight(view):
    turn(view.viewport(), -40)
    assert whole(view)


def test_a_long_walk_in_a_narrow_panel(lanes, view):  # noqa: F811
    lanes.resize(360, 640)
    lanes.wishes.set_length(3600.0)
    view.show_whole()
    settle()
    assert whole(view) and view.scale < 0.1
    times = np.flatnonzero(np.ptp(picture(lanes.ruler)[3:14, view.gutter:].mean(2), axis=0) > 40)
    assert len(times) and np.diff(times).max() > 25         # (the ruler's numbers do not run into each other)


def test_zooming_in_stops_too(view):
    turn(view.viewport(), 40)
    assert view.scale == 240


def test_a_short_walk_can_be_seen_as_small_as_usual(lanes, view):  # noqa: F811
    """It may grow yet; by itself it would fill the panel."""
    lanes.wishes.set_length(20.0)
    lanes.set_plan(walk(beats=40))
    assert view.fits > 30
    turn(view.viewport(), -40)
    assert view.scale == 10                                 # (as it was: smaller than usual already)
    view._set_scale(40.0)
    turn(view.viewport(), -40)
    assert view.scale == 12
    view.show_whole()
    assert whole(view)


def test_it_never_goes_closer_when_one_zooms_out(view):
    """From a long walk that was seen whole to a short one."""
    view.scale = 1.0
    turn(view.viewport(), -1)
    assert view.scale == 1.0 and not view.zoom.whole


# --- all of it stays in sight -------------------------------------------------------------------


@pytest.mark.parametrize("out", [lambda view: turn(view.viewport(), -40), lambda view: view.show_whole()], ids=["by the wheel", "asked for"])
def test_all_of_it_stays_in_sight(lanes, view, out):  # noqa: F811
    """In another width, and in the next walk, until one zooms in."""
    out(view)
    for change in (lambda: lanes.resize(600, 640), lambda: lanes.resize(1100, 640), lambda: lanes.wishes.set_length(300.0),
                   lambda: lanes.set_plan(walk(beats=200))):
        change()
        settle()
        assert whole(view)
    turn(view.viewport(), 1)
    scale = view.scale
    lanes.resize(600, 640)
    settle()
    assert view.scale == scale and not whole(view)


def test_a_walk_without_an_end_does_not_shrink(lanes, view):  # noqa: F811
    """All of it in sight is for once then: it gets longer all the time."""
    lanes.wishes.set_length(None)
    view.show_whole()
    scale = view.scale
    assert whole(view)
    lanes.go_on(walk(beats=600))
    assert view.scale == scale and not whole(view)


def test_it_is_remembered(view):
    from hz441.gui.lane_zoom import LaneZoom

    turn(view.viewport(), 2)
    assert LaneZoom().scale == view.scale and not LaneZoom().whole
    view.show_whole()
    assert LaneZoom().scale == view.scale and LaneZoom().whole


@pytest.mark.parametrize("saved, scale", [("much", 12), (0.0, 12), (-3.0, 12), (1000.0, 240), (0.5, 0.5)])
def test_what_was_saved_is_sound(app, saved, scale):  # noqa: F811
    from hz441.gui.lane_zoom import SCALE, LaneZoom

    QSettings().setValue(SCALE, saved)
    assert LaneZoom().scale == scale
    QSettings().clear()


# --- a drag -----------------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["lanes", "ruler"])
def test_a_drag_pulls_it_along(lanes, view, where):  # noqa: F811
    """What was taken stays under the hand, and nothing is played."""
    heard, widget = said(view.clicked), over(lanes, where)
    taken = view.time_at(400)
    pull(widget, QPoint(400, 10), -30, -80, release=False)
    assert view.time_at(320) == pytest.approx(taken) and widget.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseMove(widget, QPoint(460, 10))
    assert view.time_at(460) == pytest.approx(taken)
    QTest.mouseRelease(widget, LEFT, pos=QPoint(460, 10))
    assert not heard and widget.cursor().shape() != Qt.CursorShape.ClosedHandCursor
    QTest.mouseMove(widget, QPoint(300, 10))
    assert view.time_at(460) == pytest.approx(taken)


def test_back_where_it_was_taken_it_is_no_click(view):
    heard = said(view.clicked)
    pull(view.viewport(), QPoint(400, 10), -50, 0)
    assert not heard and at(view) == 300


def test_a_hand_that_shakes_plays(view):
    heard = said(view.clicked)
    pull(view.viewport(), QPoint(400, 10), 3, -2)
    assert heard == [pytest.approx(view.time_at(398))] and at(view) == 300


def test_only_the_left_button_pulls(lanes, view):  # noqa: F811
    for widget in (view.viewport(), lanes.ruler):
        pull(widget, QPoint(400, 10), 50, button=Qt.MouseButton.MiddleButton)
        assert not view.pull.held and at(view) == 300
        QTest.mousePress(widget, LEFT, pos=QPoint(400, 10))
        QTest.mouseRelease(widget, Qt.MouseButton.MiddleButton, pos=QPoint(400, 10))
        assert view.pull.held
        QTest.mouseRelease(widget, LEFT, pos=QPoint(400, 10))
        assert not view.pull.held


def test_the_names_are_not_pulled(view):
    heard = said(view.clicked)
    pull(view.viewport(), QPoint(20, 10), 60)
    assert at(view) == 300 and not heard


# --- the buttons ------------------------------------------------------------------------------


def press(button) -> None:
    QTest.mouseClick(button, LEFT)


def test_the_buttons(lanes, view):  # noqa: F811
    """With the playhead in sight that stays where it is; otherwise the middle does."""
    buttons, middle_ = lanes.ruler.buttons, middle(view)
    press(buttons.closer)
    assert view.scale == pytest.approx(15.625) and middle(view) == pytest.approx(middle_, abs=0.1)
    press(buttons.out)
    assert view.scale == pytest.approx(10) and middle(view) == pytest.approx(middle_, abs=0.2)
    view.set_time(40.0)
    x = view.x_of(40)
    press(buttons.closer)
    assert view.scale == pytest.approx(15.625) and view.x_of(40) == pytest.approx(x, abs=1)
    press(buttons.all)
    assert whole(view)


def test_a_button_held_down_goes_on(lanes, view):  # noqa: F811
    """Closer and closer, or less and less; and none of them takes the keyboard from the lanes."""
    buttons = lanes.ruler.buttons
    assert [button.autoRepeat() for button in (buttons.out, buttons.closer, buttons.all)] == [True, True, False]
    view.setFocus()
    for button in (buttons.out, buttons.closer, buttons.all):
        press(button)
        assert view.hasFocus()


def test_a_button_that_would_do_nothing_is_grey(lanes, view):  # noqa: F811
    buttons = lanes.ruler.buttons

    def on() -> list[bool]:
        return [button.isEnabled() for button in (buttons.out, buttons.closer, buttons.all)]

    assert on() == [True, True, True]
    press(buttons.all)
    assert on() == [False, True, False]
    turn(lanes.ruler, 40)
    assert on() == [True, False, True]


def test_the_buttons_have_their_corner(lanes, view):  # noqa: F811
    """Side by side, as high as the ruler, however short the names are."""
    lanes.wishes.show_wishes(Wishes())
    lanes.call(dict.fromkeys(view.names, "x"))
    settle()
    corner = lanes.ruler.buttons
    assert corner.geometry().right() < view.gutter < 80 and corner.height() == lanes.ruler.height()
    assert [(button.text(), button.x(), button.width()) for button in (corner.out, corner.closer, corner.all)] == [("−", 0, 17), ("+", 17, 17), ("↔", 34, 17)]
    assert corner.cursor().shape() == Qt.CursorShape.ArrowCursor and lanes.ruler.cursor().shape() == Qt.CursorShape.OpenHandCursor


def test_the_names_have_room(lanes, view):  # noqa: F811
    """Its width is remembered, until there are other names or letters."""
    was, name = view.gutter, "A lane with a name much longer than the others"
    lanes.call({**view.names, "rest": name})
    longer = view.gutter
    assert longer > was + 50 and longer > QFontMetricsF(view.font()).horizontalAdvance(name) + 10
    font = view.font()
    font.setPointSizeF(2 * font.pointSizeF())
    view.setFont(font)
    assert view.gutter > 1.6 * longer


# --- it keeps up with the playhead ------------------------------------------------------------------


@pytest.fixture
def close(view):
    """Thirty pixels a second, from half a minute on: to some 54 s, in a walk that goes on for long after that."""
    view._set_scale(30.0)
    view.horizontalScrollBar().setValue(900)
    view.set_time(40.0)
    return view


def test_it_moves_on_before_the_playhead_is_at_the_edge(close):
    room = close.viewport().width() - close.gutter
    line = close.time_at(close.gutter + 0.8 * room)
    run(close, 40.0, line - 0.1)
    assert at(close) == 900
    run(close, line - 0.1, line + 0.1)
    assert close.x_of(line) == pytest.approx(close.gutter + 0.15 * room, abs=4)


def test_where_the_hand_has_put_it_it_stays(close):
    """A click far to the right plays from there without the picture moving away from under the pointer; it does at the edge."""
    last = close.time_at(close.viewport().width())
    close.set_time(last - 3)
    run(close, last - 3, last - 0.1)
    assert at(close) == 900
    run(close, last - 0.1, last + 0.1)
    assert at(close) > 1300


def test_it_does_not_pull_against_the_hand(close):
    pull(close.viewport(), QPoint(400, 10), -20, release=False)
    run(close, 40.0, 70.0)
    assert at(close) == 920
    QTest.mouseRelease(close.viewport(), LEFT, pos=QPoint(380, 10))


def test_another_place_than_the_playheads_stays_in_sight(close):
    close.horizontalScrollBar().setValue(1500)
    run(close, 40.0, 49.0)
    assert at(close) == 1500


def test_back_to_a_place_out_of_sight(close):
    """The playhead was in sight, so the picture goes with it."""
    close.set_time(10.0)
    assert close.gutter <= close.x_of(10) <= close.viewport().width()
