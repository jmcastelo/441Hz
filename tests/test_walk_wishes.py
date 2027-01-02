"""The strip of wishes in the Walks panel (M57): when it is seen, walks made by it, planned again and planned on, while they play, kept in a
recipe. The strip alone: `test_wish_strip.py`; the planning alone: `test_planned_again.py`."""

import time

import numpy as np
import pytest
from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, ids_by_label, pick, said, wait
from hz441.parts import PARTS
from hz441.lanes import lane_names
from hz441.parts_walk import PartsWalk, Recorded
from hz441.wishes import Mark, Row, Wishes
from test_gui_walks import in_parts  # noqa: F401 - fixture
from test_mixer import app  # noqa: F401 - fixture
from test_wish_rows import mark, settle, spot

DRUMS = Row("who", (Mark(0, "drums"), Mark(20, "")), "drums")          # nobody at the drums from 20 s on
KEY = Row("key", (Mark(20, 4),))
FORM = Row("section", (Mark(0, "A"), Mark(20, "B"), Mark(40, "A")))


class Player(QObject):
    """In place of the player of whole songs, which nobody uses here."""
    volumeChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.others, self.volume = [], 1.0


@pytest.fixture
def panel(app, in_parts):  # noqa: F811
    """The Walks panel alone, for a patchwork of 40 s."""
    import hz441.gui.app  # noqa: F401 - (first, for the views' imports)
    from hz441.gui.state import AppState
    from hz441.gui.walks_panel import WalksPanel

    QSettings().clear()
    state = AppState(in_parts)
    state.load_embedding("all")
    player = Player()
    made = WalksPanel(state, player)
    made.resize(1300, 700)
    made.show()
    pick(made.controls.parts.mix, "patchwork")
    made.controls.pieces.piece.setValue(2.0)
    made.controls.pieces.no_repeat.setValue(1)
    pick(made.controls.route.length, 60)
    made.song = ids_by_label(in_parts, state.embedding)["low"]
    settle()
    yield made
    made.shutdown()
    state.shutdown()
    made.close()


def ask(panel, *rows, follow=0.5) -> None:
    """These rows in the strip, as if they had been put there by hand."""
    panel.wishes._by_hand(Wishes(rows, panel.wishes.wishes.length, follow))
    settle()


def planned(panel, was=None) -> None:
    """Until nothing is being planned; and there is another walk than `was`."""
    wait(QApplication.instance(), lambda: not panel._planning and panel.walk is not was)


def new_walk(panel, whole=True) -> PartsWalk:
    """A new walk from the first song, planned to its end, and paused."""
    panel.new_walk(start=(panel.song, 1.0))
    planned(panel)
    panel.pause()
    while whole and not panel.walk.ended:
        panel.seek(panel._planned())
        panel._tick()
        planned(panel)
    panel.seek(0.0)
    return panel.walk


def pieces(walk, lane) -> list:
    return [(p.row, p.on, p.beats, p.up, p.source) for p in walk.plan.lanes[lane].pieces]


# --- when it is seen ------------------------------------------------------------------------------------


def test_it_goes_with_a_patchwork(panel):
    """The one that the options would make, before there is a walk; then the one there is, whatever the options say."""
    assert panel.wishes.isVisible() and panel.strips.currentWidget() is panel.lanes
    pick(panel.controls.parts.mix, "handover")
    assert not panel.wishes.isVisible()
    pick(panel.controls.parts.mix, "off")
    assert panel.strips.currentWidget() is panel.strip
    pick(panel.controls.parts.mix, "patchwork")
    new_walk(panel, whole=False)
    pick(panel.controls.parts.mix, "off")
    assert panel.wishes.isVisible() and panel.strips.currentWidget() is panel.lanes
    panel.stop()
    assert not panel.wishes.isVisible() and panel.strips.currentWidget() is panel.strip


def test_the_others_see_a_walk_without_harmony(panel):
    """Nobody is to play it: Timelines hears of the walk, and of each stretch that is added, all the same."""
    ask(panel, Row("who", (Mark(0, ""),), "rest"))
    walk = new_walk(panel, whole=False)
    seen = panel.state.walk_parts
    assert not walk.plan.lanes["rest"].pieces and seen.pieces == walk.plan.pieces and seen.length > 0
    panel.seek(panel._planned())
    panel._tick()
    planned(panel)
    assert panel.state.walk_parts.pieces == walk.plan.pieces and panel.state.walk_parts.length > seen.length


def test_not_with_a_handover(panel):
    """Though there are wishes: they are kept for the next patchwork."""
    ask(panel, DRUMS)
    pick(panel.controls.parts.mix, "handover")
    walk = new_walk(panel, whole=False)
    assert not panel.wishes.isVisible() and not walk.plan.wishes and panel.wishes.wishes.rows == (DRUMS,) and not panel.lanes.view.older


@pytest.mark.parametrize("length", [120, 0])
def test_the_axis_of_a_handover(panel, length):
    """As long as the handover is to be, and not as the patchwork before it."""
    assert panel.lanes.view.length == 60
    pick(panel.controls.parts.mix, "handover")
    pick(panel.controls.route.length, length)
    new_walk(panel, whole=False)
    assert panel.lanes.view.length == (length or None)
    bar = panel.lanes.view.horizontalScrollBar()
    assert bar.maximum() == pytest.approx(max(0, 12 * panel.lanes.view.extent - bar.pageStep()), abs=40)


def test_its_length_is_the_walks(panel):
    """That of the options until there is a walk; its marks keep their shares."""
    ask(panel, KEY)
    assert panel.lanes.view.length == 60
    pick(panel.controls.route.length, 120)
    assert panel.lanes.view.length == 120 and panel.wishes.wishes.rows[0].marks[0].at == 40
    pick(panel.controls.route.length, 60)
    new_walk(panel, whole=False)
    pick(panel.controls.route.length, 300)
    assert panel.lanes.view.length == 60 and panel.wishes.wishes.rows == (KEY,) and panel._limit() == 60
    panel.new_walk(start=(panel.song, 1.0))
    assert panel.lanes.view.length == 300                   # (at once, not when it has been planned)
    planned(panel)
    panel.stop()
    assert panel.lanes.view.length == 300
    pick(panel.controls.route.length, 0)
    assert panel.lanes.view.length is None and panel.wishes.wishes.length is None
    new_walk(panel, whole=False)
    assert panel.lanes.view.length is None and panel._limit() == 0


def test_the_lanes_are_called_after_what_is_asked(panel):
    """An instrument asked for the tune makes its lane the tune's, at once and in the walk."""
    assert panel.lanes.names == lane_names()
    ask(panel, Row("who", (Mark(0, "voice"), Mark(30, "trumpet")), "voice"))
    assert panel.lanes.names == lane_names() | {"voice": "Tune"}
    ask(panel)
    assert panel.lanes.names == lane_names()


def test_the_card_knows_the_songs(panel):
    """How many of them have each instrument, as the options do."""
    panel.controls.parts.know_instruments({"piano": 3})
    assert panel.wishes.songs() == {"piano": 3}


# --- a walk that goes by it -----------------------------------------------------------------------------


def test_a_walk_goes_by_the_strip(panel):
    """From its start, and as it is planned on; what came of the marks is shown."""
    ask(panel, DRUMS)
    walk = new_walk(panel)
    assert walk.plan.wishes == panel.wishes.wishes and walk.plan.length == pytest.approx(60, abs=2)
    assert walk.plan.end("drums") > 50 and max(p.at + p.length for p in walk.plan.lanes["drums"].pieces) == pytest.approx(20, abs=1)
    row = panel.wishes.wishes.rows[0]
    assert [panel.wishes.rows.fell(row, k).at for k in (0, 1)] == [0, pytest.approx(20, abs=1)]
    assert not panel.wishes.again.isVisible() and not panel.lanes.view.older


def test_the_songs_are_read_once(panel, monkeypatch):
    """However many walks, and however often they are planned again."""
    project, reads = panel.state.project, []
    read = project.parts_material
    monkeypatch.setattr(project, "parts_material", lambda *a: (reads.append(1), read(*a))[1])
    new_walk(panel, whole=False)
    new_walk(panel, whole=False)
    assert len(reads) == 1


def test_marks_ahead_need_no_button(panel):
    """What is not planned yet is planned by the strip as it is then."""
    walk = new_walk(panel, whole=False)
    assert walk.time < 20
    ask(panel, DRUMS.replaced(1, Mark(40, "")))
    assert not panel.wishes.again.isVisible()
    while not walk.ended:
        panel.seek(panel._planned())
        panel._tick()
        planned(panel)
    assert panel.walk is walk and max(p.at + p.length for p in walk.plan.lanes["drums"].pieces) == pytest.approx(40, abs=1)
    assert panel.wishes.rows.fell(panel.wishes.wishes.rows[0], 1) is not None


def test_what_is_not_met_is_said(panel):
    ask(panel, Row("who", (Mark(0, "voice"), Mark(20, "trumpet")), "voice"))
    new_walk(panel)
    assert "1 wish not met" in panel.status.text()


# --- planned again -----------------------------------------------------------------------------------------


def test_a_mark_moved_by_hand(panel):
    """The strip says from when on the walk is older, and only that lane is made anew: the others stay, piece by piece."""
    ask(panel, DRUMS)
    was = new_walk(panel)
    before = {lane: pieces(was, lane) for lane in PARTS}
    rows = panel.wishes.rows
    panel.lanes.view.show_whole()
    settle()
    start = mark(rows, "who", 1, "drums")
    QTest.mousePress(rows, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(rows, spot(rows, "who", 40, lane="drums"))
    QTest.mouseRelease(rows, Qt.MouseButton.LeftButton, pos=spot(rows, "who", 40, lane="drums"))
    text = panel.wishes.again.text()                            # (on the bar where the mark at 20 s falls)
    assert panel.wishes.again.isVisible() and text in ("Plan again from 0:19", "Plan again from 0:20") and set(panel.lanes.view.older) == {"drums"}
    click(panel.wishes.again)
    planned(panel)
    assert panel.walk is not was and {lane: pieces(panel.walk, lane) for lane in PARTS[1:]} == {lane: before[lane] for lane in PARTS[1:]}
    n = len(before["drums"])
    assert pieces(panel.walk, "drums")[:n - 1] == before["drums"][:n - 1] and len(pieces(panel.walk, "drums")) > n
    assert not panel.wishes.again.isVisible() and not panel.lanes.view.older and panel.lanes.view.plan is panel.walk.plan
    assert {lane: pieces(was, lane) for lane in PARTS} == before


def test_moved_back(panel):
    """Then nothing is to be planned again."""
    ask(panel, DRUMS)
    new_walk(panel)
    ask(panel, DRUMS.replaced(1, None))
    assert panel.wishes.again.isVisible()
    ask(panel, DRUMS)
    assert not panel.wishes.again.isVisible()
    walk = panel.walk
    panel.plan_again()
    assert panel.walk is walk and not panel._planning


def test_it_plays_on(panel):
    """While one lane is made anew the walk plays on where it is, with the sliders as they are, and what comes is there at once."""
    ask(panel, DRUMS)
    new_walk(panel)
    panel.mixer._by_hand(panel.mixer.sliders.moved("bass", 0.5))
    panel.seek(30.0)
    stream = panel.parts_stream
    stream.prefetch(wait=True)
    ask(panel, DRUMS.replaced(1, None))
    panel.plan_again()
    planned(panel)
    assert stream.position == pytest.approx(30, abs=0.1) and stream.plan is panel.walk.plan and panel.mixer.gains["bass"] == 0.5 and panel.mixer.plan is panel.walk.plan
    assert stream.lanes["drums"].mix(2000)[500:].any()                                  # (decoded before the change)
    assert panel.state.walk_pieces is not None and panel.lanes.view.time == pytest.approx(30, abs=0.2)


@pytest.mark.parametrize("at, then", [(10.0, 10.0), (35.0, 18.0)])
def test_another_harmony(panel, at, then):
    """All lanes are made anew. Who has heard further than the change hears it from just before it."""
    new_walk(panel)
    panel.seek(at)
    ask(panel, KEY)
    assert set(panel.lanes.view.older) == set(PARTS)
    panel.plan_again()
    planned(panel)
    assert panel.parts_stream.position == pytest.approx(then, abs=1) and panel.walk.plan.length == pytest.approx(60, abs=2)
    assert panel.state.walk_pieces == panel.walk.plan.lanes["rest"].pieces
    assert len(panel.state.walk) == len(panel.walk.plan.lanes["rest"].pieces)


def test_after_its_end(panel):
    """A walk that is over goes back to the change, and can be played."""
    ask(panel, DRUMS)
    new_walk(panel)
    panel.seek(panel._planned())
    panel.parts_stream.seek(panel._planned() + 1)
    panel._tick()
    assert panel._over
    ask(panel, DRUMS.replaced(1, None))
    panel.plan_again()
    planned(panel)
    assert not panel._over and panel.parts_stream.position == pytest.approx(18, abs=1)


def test_asked_for_while_it_is_planned(panel):
    """It waits for that, and is then done."""
    new_walk(panel, whole=False)
    panel._planning = True                              # as while it is planned on
    ask(panel, KEY.replaced(0, Mark(4, 4)))
    walk = panel.walk
    panel.plan_again()
    assert panel.walk is walk
    panel.planner.more(walk, 5.0)
    planned(panel, walk)
    assert panel.walk.plan.wishes == panel.wishes.wishes and not panel.wishes.again.isVisible()


def test_asked_for_once_more(panel):
    """While it is planned again: that is done after it, once."""
    new_walk(panel)
    done = said(panel.planner.replanned)
    ask(panel, KEY)
    panel.plan_again()
    panel.wishes._by_hand(Wishes((KEY, DRUMS), 60.0))
    panel.plan_again()
    assert panel._wanted_again and not done
    wait(QApplication.instance(), lambda: len(done) == 2)
    planned(panel)
    assert panel.walk.plan.wishes == panel.wishes.wishes and not panel.wishes.again.isVisible() and not panel._wanted_again


def test_it_can_fail(panel, monkeypatch):
    """Then the walk stays as it was, and it is said why."""
    walk = new_walk(panel)

    def again(self, wishes, few=None):
        raise ValueError("no way")
    monkeypatch.setattr(PartsWalk, "again", again)
    ask(panel, KEY)
    panel.plan_again()
    panel.plan_again()
    planned(panel)
    assert not panel._wanted_again
    assert panel.walk is walk and "Could not plan it again: ValueError: no way" in panel.status.text() and panel.wishes.again.isVisible()


def test_stopped_meanwhile(panel):
    """What was asked for is dropped."""
    new_walk(panel)
    ask(panel, KEY)
    panel.plan_again()
    panel.stop()
    time.sleep(0.3)
    settle()
    assert panel.walk is None and not panel.wishes.again.isVisible() and panel.wishes.wishes.rows == (KEY,)


# --- sections --------------------------------------------------------------------------------------------


def test_the_first_section_asks_for_few_songs(panel):
    """And says so. Once: who then turns it off is not asked again; nor is a share of one's own changed."""
    few = panel.controls.parts.few
    assert few.value() == 0
    ask(panel, Row("section", FORM.marks[:1]))
    assert few.value() == 50 and "Few songs is at 50 % now" in panel.status.text()
    few.setValue(0)
    panel.status.setText("")
    ask(panel, FORM)
    assert few.value() == 0 and "Few songs" not in panel.status.text()
    few.setValue(20)
    ask(panel)
    ask(panel, FORM)
    assert few.value() == 20


def test_a_section_comes_back(panel):
    """In a walk that was made without: planned again it has them, and keeps to few songs; what comes back says so."""
    was = new_walk(panel)
    ask(panel, FORM, DRUMS)
    assert panel.wishes.again.isVisible() and panel.wishes.back.isVisible()
    click(panel.wishes.again)
    planned(panel)
    walk = panel.walk
    assert walk is not was and walk.options.mix_few == walk.plan.options.mix_few == 0.5 and was.options.mix_few == 0
    back = [p for p in walk.plan.pieces if p.of >= 0]
    assert back and all(p.at > 38 and "when the section was there first" in panel.lanes.view.describe(p) for p in back)
    pick(panel.wishes.back, "same")
    assert panel.wishes.again.isVisible() and min(panel.lanes.view.older.values()) == pytest.approx(40, abs=1)


def test_few_songs_of_other_options_do_not_count(panel):
    """The controls may be for another kind of walk by now: then the walk keeps its own."""
    panel.controls.parts.few.setValue(30)
    new_walk(panel)
    panel.controls.parts.few.setValue(70)
    pick(panel.controls.parts.mix, "handover")
    ask(panel, KEY)
    panel.plan_again()
    planned(panel)
    assert panel.walk.options.mix_few == 0.3 and panel.walk.plan.wishes == panel.wishes.wishes


def test_a_wish_that_comes_back_unmet_is_one(panel):
    ask(panel, FORM, Row("who", (Mark(0, "trumpet"), Mark(20, "voice")), "voice"))
    walk = new_walk(panel)
    assert sum(bool(one.why) for one in walk.plan.told) == 2 and "1 wish not met" in panel.status.text()


# --- kept ------------------------------------------------------------------------------------------------


def test_a_recipe_keeps_what_comes_back(panel, tmp_path):
    ask(panel, FORM)
    walk = new_walk(panel)
    was = [(p.of, p.like) for p in walk.plan.pieces]
    said_of = [panel.lanes.view.describe(p) for p in walk.plan.pieces]
    panel.save_recipe(str(tmp_path / "walk.walk.json"))
    panel.stop()
    ask(panel)
    panel.load_recipe(str(tmp_path / "walk.walk.json"))
    settle()
    panel.pause()
    assert np.allclose([(p.of, p.like) for p in panel.walk.plan.pieces], was, atol=1e-3, equal_nan=True) and panel.wishes.wishes.rows == (FORM,)
    assert [panel.lanes.view.describe(p) for p in panel.walk.plan.pieces] == said_of and panel.wishes.back.isVisible()


def test_a_recipe_brings_its_wishes(panel, tmp_path):
    """And can be planned again from them, as if it had never been away."""
    ask(panel, DRUMS, follow=0.8)
    was = pieces(new_walk(panel), "bass")
    panel.save_recipe(str(tmp_path / "walk.walk.json"))
    panel.stop()
    ask(panel, KEY)
    panel.load_recipe(str(tmp_path / "walk.walk.json"))
    settle()
    panel.pause()
    assert isinstance(panel.walk, Recorded) and panel.wishes.wishes.rows == (DRUMS,) and panel.wishes.wishes.follow == 0.8
    assert panel.lanes.view.length == 60 and not panel.wishes.again.isVisible() and "from a recipe" in panel.status.text()
    ask(panel, DRUMS.replaced(1, None), follow=0.8)
    assert panel.wishes.again.isVisible()
    panel.plan_again()
    planned(panel)
    walk = panel.walk
    assert isinstance(walk, PartsWalk) and pieces(walk, "bass") == was and "from a recipe" not in panel.status.text()
    assert np.isclose(max(p.at + p.length for p in walk.plan.lanes["drums"].pieces), walk.plan.length, atol=1)


def test_a_recipe_whose_first_song_is_gone(panel, tmp_path):
    """It plays, but it cannot be planned again."""
    ask(panel, DRUMS)
    new_walk(panel)
    panel.save_recipe(str(tmp_path / "walk.walk.json"))
    panel.stop()
    panel.load_recipe(str(tmp_path / "walk.walk.json"))
    settle()
    panel.pause()
    for lane in panel.walk.plan.lanes.values():
        lane.pieces = [p for p in lane.pieces if p.on]
    ask(panel, DRUMS.replaced(1, None))
    panel.plan_again()
    planned(panel)
    assert "the song it starts with is not there" in panel.status.text() and isinstance(panel.walk, Recorded)
