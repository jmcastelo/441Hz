"""The lanes of a mixed walk as the ground on which the strip of wishes stands (M57, `gui.part_lanes`): one axis of time under one ruler, how
far it goes, what was planned by other wishes, and a solo that the harmony plays. What the lanes say of their pieces: `test_who_plays.py`."""

import dataclasses

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from helpers import said
from hz441.parts import PARTS
from hz441.wishes import Row, Wishes
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import LENGTH, TEMPO, lanes, picture, settle, walk  # noqa: F401 - fixture

CTRL, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier


def turn(widget, steps, keys=NONE) -> None:
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    at = QPointF(400, 5)
    QApplication.sendEvent(widget, QWheelEvent(at, widget.mapToGlobal(at), QPoint(), QPoint(0, 120 * steps), Qt.MouseButton.NoButton, keys,
                                               Qt.ScrollPhase.NoScrollPhase, False))


def test_one_axis(lanes):  # noqa: F811
    """What stands above the lanes hears of every change of it: more or less of the walk, another place, the playhead, more pieces."""
    lanes.set_plan(walk())
    lanes.wishes.show_wishes(Wishes((TEMPO,), LENGTH))
    settle()
    moves = said(lanes.view.moved)
    for change in (lambda: turn(lanes.ruler, 3, CTRL), lambda: turn(lanes.view.viewport(), -3), lambda: lanes.set_time(4.0), lanes.grown,
                   lambda: lanes.resize(700, 600) or settle()):
        n = len(moves)
        change()
        assert len(moves) > n
    left = {widget.mapTo(lanes, QPoint(0, 0)).x() for widget in (lanes.ruler, lanes.view.viewport(), lanes.wishes.rows)}
    assert left == {0}


@pytest.mark.parametrize("like, words", [
    (1.0, "as at 0:20, when the section was there first"), (0.724, "like at 0:20, when the section was there first: 72 % of its notes are the same"),
    (float("nan"), "like at 0:20, when the section was there first")], ids=["the same", "a variation", "drums"])
def test_what_a_piece_comes_back_from(lanes, like, words):  # noqa: F811
    """Where it was the first time, in the walk's time."""
    lanes.set_plan(walk())
    piece = lanes.view.plan.lanes["bass"].pieces[0]
    assert " at 0:" not in lanes.view.describe(piece).split("\n", 2)[-1]
    assert words in lanes.view.describe(dataclasses.replace(piece, of=40, like=like)).split("\n")


def test_the_wheel_over_the_ruler(lanes):  # noqa: F811
    """As over the lanes: along the walk, and with Ctrl more or less of it, with what is under the pointer staying there."""
    lanes.set_plan(walk())
    scale = lanes.view.scale
    under = lanes.view.time_at(400)
    turn(lanes.ruler, 4, CTRL)
    assert lanes.view.scale > scale and lanes.view.time_at(400) == pytest.approx(under, abs=0.2)
    at = lanes.view.horizontalScrollBar().value()
    turn(lanes.ruler, 1)
    assert lanes.view.horizontalScrollBar().value() < at


def test_all_of_it_in_sight(lanes):  # noqa: F811
    """A double click on the ruler."""
    lanes.set_plan(walk())
    lanes.view._set_scale(40.0)
    lanes.view.horizontalScrollBar().setValue(900)
    QTest.mouseDClick(lanes.ruler, Qt.MouseButton.LeftButton, pos=QPoint(300, 8))
    view = lanes.view
    assert view.x_of(0) == view.gutter and 0 < view.viewport().width() - view.x_of(LENGTH) < 20 and not view.horizontalScrollBar().maximum()


def test_how_far_it_goes(lanes):  # noqa: F811
    """As far as the walk is to last, or, if it has no end, a good way past what is planned, if there are rows to put marks in."""
    view = lanes.view
    assert view.extent == LENGTH
    lanes.set_plan(walk(beats=300))
    assert view.extent == 150
    lanes.wishes.set_length(None)
    assert view.extent == 150
    lanes.wishes.show_wishes(Wishes((Row("tempo", ()),)))
    assert view.extent == 210
    lanes.set_plan(None)
    assert view.extent == 180


def test_its_end_can_be_reached(lanes):  # noqa: F811
    """As far to the right as one can go, it is at the edge."""
    view = lanes.view
    view._set_scale(30.0)
    view.horizontalScrollBar().setValue(10 ** 6)
    assert view.x_of(LENGTH) == pytest.approx(view.viewport().width() - 8, abs=1)


def test_only_what_is_planned_can_be_played(lanes):  # noqa: F811
    lanes.set_plan(walk(beats=160))
    heard, view = said(lanes.clicked), lanes.view
    y = int(view.lane_rect("bass").center().y())
    for t in (100, 70):
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=QPointF(view.x_of(t), y).toPoint())
    assert heard == [pytest.approx(70, abs=0.2)]


def test_the_ruler_has_the_playhead_and_the_times(lanes):  # noqa: F811
    lanes.set_plan(walk())
    lanes.set_time(30.0)
    x = round(lanes.view.x_of(30))
    with_it = picture(lanes.ruler)
    lanes.set_time(45.0)
    changed = np.flatnonzero(np.abs(with_it - picture(lanes.ruler)).max((0, 2)) > 60)
    assert set(changed) <= {*range(x - 2, x + 3), *range(round(lanes.view.x_of(45)) - 2, round(lanes.view.x_of(45)) + 3)} and len(changed) >= 2
    tick, words = round(lanes.view.x_of(10)), np.s_[:, round(lanes.view.x_of(10)) + 3:round(lanes.view.x_of(20)) - 3]
    assert np.ptp(with_it[words]) > 60 and np.ptp(with_it[8, tick - 2:tick + 3]) > 60
    before = lanes.view.plan
    lanes.set_plan(None)
    assert before is not None and np.ptp(picture(lanes.ruler)[2, round(lanes.view.x_of(0)):round(lanes.view.x_of(0)) + 3]) < 10       # (no playhead)


def test_what_is_older_is_hatched(lanes):  # noqa: F811
    """In its lane only, from its moment on; not any more once it is planned again."""
    lanes.set_plan(walk())
    view = lanes.view
    before = picture(view.viewport())
    view.show_older({"bass": 60.0})
    differs = np.abs(picture(view.viewport()) - before).max(2) > 8
    x = round(view.x_of(60))
    bass, drums = (slice(round(view.lane_rect(lane).top()) + 2, round(view.lane_rect(lane).bottom()) - 2) for lane in ("bass", "drums"))
    assert differs[bass, x + 2:x + 200].mean() > 0.9 and not differs[bass, :x - 2].any() and not differs[drums].any()
    lanes.go_on(walk())
    assert view.older == {} and view.time == 0 and lanes.words.text().count("Somebody") == 4 and (picture(view.viewport()) == before).all()


def test_a_mark_that_is_moved(lanes):  # noqa: F811
    """A thin line through all lanes."""
    lanes.set_plan(walk())
    before = picture(lanes.view.viewport())
    lanes.view.show_mark(60.0)
    differs = np.flatnonzero((np.abs(picture(lanes.view.viewport()) - before).max(2) > 40).any(0))
    assert len(differs) and np.abs(differs - lanes.view.x_of(60)).max() <= 1.5


def test_a_solo_in_the_harmony(lanes):  # noqa: F811
    """While the harmony holds the tune, its lane says who plays it, and so do the words below."""
    plan = walk(Row("who", (), "voice"))
    plan.lanes["voice"] = dataclasses.replace(plan.lanes["voice"], pieces=[])
    plan.rests["voice"] = 120.0
    lanes.set_plan(plan)
    empty = picture(lanes.view.viewport())
    plan.solos = ((30.0, 60.0, "saxophone"),)
    lanes.view.show_whole()
    lanes.set_time(40.0)
    assert "Saxophone, in the rest" in lanes.words.text()
    lane = lanes.view.lane_rect("voice")
    part = picture(lanes.view.viewport())[round(lane.top()):round(lane.bottom()), round(lanes.view.x_of(41)):round(lanes.view.x_of(58))]
    assert empty.shape and np.ptp(part) > 60
    lanes.set_time(70.0)
    assert "Saxophone" not in lanes.words.text()


def test_the_lanes_get_other_names(lanes):  # noqa: F811
    lanes.set_plan(walk())
    lanes.call(lanes.names | {"rest": "Harmony"})
    assert ">Harmony<" in lanes.words.text() and lanes.view.describe(lanes.view.plan.lanes["rest"].pieces[0]).startswith("Harmony (the rest)")
    assert set(lanes.names) == set(PARTS)
