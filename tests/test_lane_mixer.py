"""The mixer of a walk that mixes parts (M53): its sliders, the rows of its lanes, the panel with its two pages, a silent lane in the
walk's picture. The sound: `test_parts_walk.py`; all of it in the window: `test_gui_walks.py`."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import click, drag, said
from hz441.mix import Sliders
from hz441.parts import PARTS
from hz441.lanes import BANDS, Added
from hz441.parts.voices import BACKING
from hz441.shadow import ShadowPlan
from test_mixer import app  # noqa: F401 - fixture
from test_who_plays import lanes, plan  # noqa: F401 - fixture

TOP_DOWN = ("voice", "rest", "bass", "drums")


def with_added(more):
    """A walk with these lanes too, in which nobody plays yet."""
    walk = plan(mix_more=more)
    walk.lanes |= {one.key: ShadowPlan(7, walk.options) for one in more}
    return walk


class Stream:
    """In place of the walk's sound: every lane as loud as the song it began with, but for the gains."""

    def __init__(self):
        self.gains, self.heard = {}, True

    def loudness(self, _seconds):
        return {lane: 0.04 * self.gains.get(lane, 1.0) ** 2 for lane in PARTS} if self.heard else {}


@pytest.fixture
def state(app):  # noqa: F811
    from hz441.gui.state import AppState

    def levels(track_id):
        if track_id == 8:
            raise OSError
        return np.full((5, 30), 0.04 if track_id == 7 else 0.0)

    return AppState(SimpleNamespace(tracks=dict, parts=SimpleNamespace(levels=levels)))


@pytest.fixture
def mixer(state):
    from hz441.gui.lane_mixer import LaneMixer

    return LaneMixer(state, Stream())


class TestTheSliders:
    def test_they_begin_at_full_with_every_walk(self, mixer):
        assert mixer.rows == () and mixer.gains == {}
        for _ in range(2):
            mixer.begin(plan())
            assert mixer.sliders == Sliders() and mixer.stream.gains == dict.fromkeys(TOP_DOWN, 1.0)
            mixer.move("voice", 0.5, mixer.rows)
            mixer.turn_off("drums", True, mixer.rows)
            assert mixer.stream.gains == dict(voice=0.5, rest=1, bass=1, drums=0) == mixer.gains
        mixer.begin(None)
        assert mixer.rows == () and mixer.sliders == Sliders() and mixer.stream.gains == {} and not mixer.who(1.0)

    def test_each_as_in_the_mixer_of_a_song(self, mixer):
        mixer.begin(plan())
        mixer.leave_alone("bass", True, mixer.rows)
        assert mixer.gains == dict(voice=0, rest=0, bass=1, drums=0)
        mixer.move("rest", 2.0, mixer.rows)                             # a slider is always heard
        assert mixer.gains == dict(voice=0, rest=2, bass=1, drums=0)
        mixer.full()
        assert set(mixer.gains.values()) == {1.0}

    def test_it_is_told(self, mixer):
        begun, changed = said(mixer.begun), said(mixer.changed)
        mixer.begin(plan())
        assert len(begun) == 1
        changed.clear()
        mixer.turn_off("bass", True, mixer.rows)
        assert len(changed) == 1 and len(begun) == 1

    def test_the_sound_begins_with_new_gains_not_with_the_old_ones_changed(self, mixer):
        """The audio thread may be reading them."""
        mixer.begin(plan())
        before = mixer.stream.gains
        mixer.turn_off("bass", True, mixer.rows)
        assert mixer.stream.gains is not before and before["bass"] == 1.0

    @pytest.mark.parametrize("options", [{}, BANDS["any"], BANDS["parts"] | {"mix_tune": "", "mix_drums": ""}, dict(mix="handover")])
    def test_every_lane_can_be_set(self, mixer, options):
        """Also one where nobody is to play: the song that the walk begins with is heard there, whole. And before it has any pieces."""
        walk = plan(**options)
        for lane in walk.lanes.values():
            lane.pieces.clear()
        mixer.begin(walk)
        assert mixer.rows == TOP_DOWN and set(mixer.stream.gains) == set(TOP_DOWN)

    def test_a_loaded_walk_without_options(self, mixer):
        walk = plan()
        walk.lanes["rest"].options = None
        mixer.begin(walk)
        assert mixer.rows == TOP_DOWN

    def test_how_loud_beside_the_song_the_walk_began_with(self, mixer):
        mixer.begin(plan())
        mixer.move("voice", 0.5, mixer.rows)
        assert mixer.levels(1.0) == pytest.approx(dict(voice=-6.02, rest=0, bass=0, drums=0), abs=0.01)
        mixer.stream.heard = False
        assert mixer.levels(1.0) == {}

    @pytest.mark.parametrize("track_id", [8, 9])
    def test_when_that_song_is_gone_or_silent(self, mixer, track_id):
        from hz441.gui.lane_mixer import TYPICAL

        mixer.begin(plan())
        walk = plan()
        walk.lanes["rest"].track_id = track_id
        mixer.begin(walk)
        assert mixer.levels(1.0)["bass"] == pytest.approx(10 * np.log10(0.04 / TYPICAL), abs=0.01)


class TestItsPage:
    @pytest.fixture
    def panel(self, app, mixer):  # noqa: F811
        from hz441.gui.lanes_panel import LanesPanel

        panel = LanesPanel(mixer)
        panel.resize(460, 300)
        panel.show()
        app.processEvents()
        yield panel
        panel.close()

    def words(self, panel):
        return {name: (row.text.text(), row.now.text() if hasattr(row, "now") else None)
                for name, row in panel.rows.rows.items() if name in panel.rows.names}

    def test_the_lanes_by_their_names(self, app, panel, mixer, state):  # noqa: F811
        """As in the walk's picture; and who plays there now, where that changes."""
        import shiboken6
        from PySide6.QtCore import QEvent

        from hz441.gui.part_colours import COLOURS

        assert panel.rows.names == ()
        mixer.begin(plan())
        assert panel.rows.names == TOP_DOWN
        assert self.words(panel) == dict(voice=("Voice", None), rest=("Rest", None), bass=("Bass", None), drums=("Drums", None))
        old = panel.rows.rows["bass"], panel.rows.rows["rest"]
        mixer.begin(plan("piano", "trumpet", **BANDS["any"]))
        state.set_walk_time(1.0)
        app.processEvents()
        assert self.words(panel) == dict(voice=("Tune", "trumpet now"), rest=("Harmony", "piano now"), bass=("Bass", None), drums=("Drums", None))
        assert panel.rows.rows["voice"].fader.colour == COLOURS["trumpet"] and panel.rows.rows["rest"].fader.colour == COLOURS["piano"]
        assert panel.rows.rows["bass"] is old[0] and panel.rows.rows["rest"] is not old[1]
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert [shiboken6.isValid(row.fader) for row in old] == [True, False]          # not kept, hidden, for ever
        state.set_walk_time(50.0)                                       # the pieces are over
        assert self.words(panel)["voice"] == ("Tune", "nobody now")
        shown = {name for name, row in panel.rows.rows.items() if row.fader.isVisible()}
        ys = [panel.rows.rows[name].fader.y() for name in TOP_DOWN]
        assert shown == set(TOP_DOWN) and ys == sorted(ys) and not panel.rows.line.isVisible()

    @pytest.mark.parametrize("added, title, who", [
        ((Added("fifth", ("trumpet",)),), "Trumpet", "trumpet"), ((Added("fifth", ("voice",), "second"),), "Voice 2", "voice"),
        ((Added("fifth", (BACKING,), "with", "voice"),), "Backing voices", BACKING), ((Added("fifth", ("lead voice",), "second"),), "Lead voice", "lead voice"),
        ((Added("fifth", ("percussion",)),), "Percussion", "percussion")])
    def test_a_lane_with_one_player(self, panel, mixer, added, title, who):
        """Called after them, in their colour, and not set in as an instrument under the rest of a song."""
        from hz441.gui.mixer_rows import ABOUT
        from hz441.gui.part_colours import COLOURS

        mixer.begin(with_added(added))
        rows, at = panel.rows.rows, panel.rows.rows["fifth"]
        assert panel.rows.names == ("fifth", *TOP_DOWN) and self.words(panel)["fifth"] == (title, None) and at.fader.colour == COLOURS[who]
        assert at.name.layout().contentsMargins().left() == rows["voice"].name.layout().contentsMargins().left() == 0
        assert at.text.toolTip() == ABOUT.get(who, "") and ("everybody who sings together" in at.fader.toolTip()) == (who == "voice")
        drag(at.fader, 50)
        assert mixer.stream.gains["fifth"] == pytest.approx(0.125, abs=0.01) and mixer.stream.gains["voice"] == 1
        click(at.alone)
        assert mixer.gains == pytest.approx(dict.fromkeys(TOP_DOWN, 0) | dict(fifth=0.125), abs=0.01)

    def test_a_lane_with_several(self, app, panel, mixer, state):  # noqa: F811
        """It says who plays now; and another walk's lane in its place has its own title and colour."""
        from hz441.gui.part_colours import COLOURS

        mixer.begin(with_added((Added("fifth", ("trumpet",)),)))
        walk = with_added((Added("fifth", ("trumpet", "saxophone")), Added("sixth", ("piano",))))
        walk.lanes["fifth"].extend([dataclasses.replace(walk.lanes["voice"].pieces[0], lane="fifth", source="saxophone")])
        mixer.begin(walk)
        state.set_walk_time(1.0)
        assert panel.rows.names == ("sixth", "fifth", *TOP_DOWN)
        assert self.words(panel)["fifth"] == ("Company", "saxophone now") and self.words(panel)["sixth"] == ("Piano", None)
        assert panel.rows.rows["fifth"].fader.colour == COLOURS["saxophone"] and panel.rows.rows["sixth"].fader.colour == COLOURS["piano"]

    def test_by_hand(self, panel, mixer):
        mixer.begin(plan())
        rows = panel.rows.rows
        drag(rows["voice"].fader, 50)
        assert mixer.stream.gains["voice"] == pytest.approx(0.125, abs=0.01) and rows["voice"].value.text() == "−18 dB"
        click(rows["drums"].off)
        assert mixer.stream.gains["drums"] == 0 and rows["drums"].fader.pale and not rows["bass"].fader.pale
        click(rows["bass"].alone)
        assert mixer.gains == pytest.approx(dict(voice=0, rest=0, bass=1, drums=0)) and rows["voice"].fader.pale
        click(panel.full)
        assert set(mixer.gains.values()) == {1.0} and rows["voice"].fader.value() == 100 and not rows["drums"].off.isChecked()

    def test_how_loud_each_is(self, panel, mixer, state):
        def bars():
            return [name for name in panel.rows.names if panel.rows.rows[name].fader.level]

        mixer.begin(plan())
        state.set_walk_time(1.0)
        assert bars() == list(TOP_DOWN)
        click(panel.rows.rows["rest"].off)
        assert bars() == ["voice", "bass", "drums"]                     # at once, though the walk is paused
        mixer.stream.heard = False
        state.set_walk_time(2.0)
        assert bars() == []

    def test_what_the_sliders_say_of_themselves(self, panel, mixer):
        mixer.begin(plan())
        assert "all its instruments together" in panel.rows.rows["rest"].fader.toolTip()
        mixer.begin(plan("piano", "trumpet", **BANDS["any"]))
        tips = {name: panel.rows.rows[name].fader.toolTip() for name in TOP_DOWN}
        assert all("as the walk has it" in tip and "as recorded" not in tip for tip in tips.values())
        assert "whoever plays there" in tips["voice"] and "whoever" not in tips["bass"] and "instruments" not in tips["rest"]

    def test_as_wide_as_it_asks_for_it_shows_everything(self, app, panel, mixer):  # noqa: F811
        from PySide6.QtWidgets import QScrollArea

        mixer.begin(plan("piano", "trumpet", **BANDS["any"]))
        panel.resize(panel.sizeHint())
        app.processEvents()
        assert panel.findChild(QScrollArea).horizontalScrollBar().maximum() == 0

    def test_nothing_is_worked_out_while_it_is_hidden(self, app, panel, mixer, state, monkeypatch):  # noqa: F811
        mixer.begin(plan("piano", **BANDS["any"]))
        asked, levels = [], mixer.levels
        monkeypatch.setattr(mixer, "levels", lambda t: (asked.append(t), levels(t))[1])
        panel.hide()
        state.set_walk_time(3.0)
        assert not asked
        panel.show()
        assert asked == [3.0] and self.words(panel)["rest"] == ("Harmony", "piano now")


class TestWhichPage:
    """That of the song, or, once a walk that mixes parts plays, that of its lanes."""

    @pytest.fixture
    def dock(self, app, mixer, state):  # noqa: F811
        from PySide6.QtWidgets import QLabel

        from hz441.gui.lanes_panel import LanesPanel
        from hz441.gui.mixer_dock import MixerDock

        song = QLabel("the song's")
        song.state = state
        self.walking = False
        return MixerDock(song, LanesPanel(mixer), lambda: self.walking)

    def plays(self, state, source):
        self.walking = source == "walk"
        state.soundStarted.emit(source)

    def test_whatever_plays(self, dock, mixer, state):
        assert dock.currentWidget() is dock.song
        mixer.begin(plan())
        assert dock.currentWidget() is dock.song                        # planned, and not heard yet
        self.plays(state, "walk")
        assert dock.currentWidget() is dock.lanes
        for source in ("player", "audition", "shadow"):
            self.plays(state, source)
            assert dock.currentWidget() is dock.song
            self.plays(state, "walk")
            assert dock.currentWidget() is dock.lanes

    def test_a_walk_of_whole_songs(self, dock, mixer, state):
        self.plays(state, "walk")
        assert dock.currentWidget() is dock.song
        dock.show_lanes()
        assert dock.currentWidget() is dock.song

    def test_a_song_that_is_clicked(self, dock, mixer, state):
        """While the walk plays, it is only shown elsewhere; with the walk paused, Play acts on it."""
        mixer.begin(plan())
        self.plays(state, "walk")
        state.set_focus(1)
        assert dock.currentWidget() is dock.lanes
        self.walking = False                                            # paused: its lanes can still be set
        assert dock.currentWidget() is dock.lanes
        state.set_focus(2)
        assert dock.currentWidget() is dock.song
        dock.show_lanes()                                               # asked for in the Walks panel
        assert dock.currentWidget() is dock.lanes
        dock.show_song()                                                # My mix, in the bar
        assert dock.currentWidget() is dock.song

    def test_the_walk_ends(self, dock, mixer, state):
        mixer.begin(plan())
        self.plays(state, "walk")
        mixer.begin(plan())                                             # another one
        assert dock.currentWidget() is dock.lanes
        mixer.begin(None)
        assert dock.currentWidget() is dock.song

    def test_it_asks_for_the_room_of_the_page_it_shows(self, dock, mixer):
        assert dock.sizeHint() == dock.song.sizeHint()
        mixer.begin(plan())
        dock.show_lanes()
        assert dock.sizeHint() == dock.lanes.sizeHint() and dock.sizeHint().width() >= 360


def test_a_silent_lane_in_the_picture_of_the_walk(app, lanes):  # noqa: F811
    """Its pieces are faint, and say why."""
    from PySide6.QtCore import QEvent, QObject, QPoint

    class Paints(QObject):
        seen = 0

        def eventFilter(self, _what, event):  # noqa: N802 - Qt API
            self.seen += event.type() == QEvent.Type.Paint
            return False

    walk = plan()
    lanes.set_plan(walk)
    lanes.set_time(1.0)
    lanes.show()
    app.processEvents()

    def colour(part):
        box = lanes.view.lane_rect(part)
        return lanes.view.viewport().grab().toImage().pixelColor(QPoint(int(box.x() + 60), int(box.y() + 3)))

    before = {part: colour(part).name() for part in PARTS}
    paints = Paints()
    lanes.view.viewport().installEventFilter(paints)
    app.processEvents()
    paints.seen = 0
    lanes.view.show_silent(["voice"])
    app.processEvents()
    assert paints.seen                                                  # by itself, though the walk is paused
    after = {part: colour(part).name() for part in PARTS}
    assert before["voice"] != after["voice"] and all(before[part] == after[part] for part in PARTS if part != "voice")
    told = {part: "not heard" in lanes.view.describe(walk.lanes[part].pieces[0]) for part in PARTS}
    assert told == {part: part == "voice" for part in PARTS}
    lanes.view.show_silent([])
    assert colour("voice").name() == before["voice"]
    lanes.close()
