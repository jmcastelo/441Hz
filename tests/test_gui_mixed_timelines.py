"""Timelines over a walk that mixes parts and instruments (M52, step 7): its rows, the names of its tracks, and what is said of the
place under the mouse. The panel alone, given a plan made by hand. What the tracks draw: `test_mixed_walk`; a walk of the Walks
panel, heard and changed: `test_gui_walks`."""

import dataclasses

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from hz441.analysis.timeline import ONE_SONG, track_keys
from hz441.analysis.walk_timeline import WALK_TRACKS
from hz441.parts import PARTS
from hz441.lanes import BANDS
from hz441.parts_walk import PartPiece, PartsPlan
from hz441.shadow import ShadowPlan
from hz441.walk import WalkOptions
from helpers import click, click_track, pick
from helpers import said as sent
from test_gui_river import app, ids, separate, state  # noqa: F401 - fixtures

BEATS = 24


@pytest.fixture
def timelines(app, state):  # noqa: F811
    import shiboken6

    from hz441.gui.timelines_panel import TimelinesPanel

    panel = TimelinesPanel(state)
    panel.resize(1000, 700)
    panel.show()
    yield panel
    panel.close()
    shiboken6.delete(panel)


@pytest.fixture
def songs(ids, separate):  # noqa: F811
    """Two songs with a piano and a saxophone, or a trumpet."""
    return separate("low", "piano", "saxophone"), separate("mixed", "piano", "trumpet")


@pytest.fixture
def play(app, state, timelines):  # noqa: F811
    """Show a walk of these pieces, (lane, song, source, its first beat, beats, semitones), each from the walk's start."""
    def play(tracks, *asked, who="any"):
        emb, options = state.embedding, WalkOptions(mix="patchwork", **BANDS[who])
        lanes = {part: ShadowPlan(asked[0][1], options) for part in PARTS}
        for lane, tid, source, first, beats, up in asked:
            marks = tuple(emb.track_times(tid)[first:first + beats + 1].tolist())
            long = marks[-1] - marks[0]
            lanes[lane].extend([PartPiece(0.0, long, tid, marks[0], 0.0, 0.01, 0.01, source_length=long, lane=lane, beats=beats, up=up,
                                          marks=marks, laid=tuple(m - marks[0] for m in marks), source=source)])
        first = next(lane.pieces[0] for lane in lanes.values() if lane.pieces)
        plan = PartsPlan(lanes, 0.5, dict.fromkeys(PARTS, first.length), [*first.laid])
        pick(timelines.mode, "walk")
        timelines._set_tracks(tracks)
        state.set_walk_pieces(lanes["rest"].pieces, plan)
        timelines._draw()
        app.processEvents()
        return plan
    return play


def names_beside(panel) -> list[str]:
    return [panel.glw.getItem(i, 0).text for i in range(len(panel.plots))]


def row_names(panel, i) -> list[str]:
    """Those that are drawn, from the foot up: a name wider than its axis is not."""
    from PySide6.QtGui import QPainter, QPicture

    picture = QPicture()
    painter = QPainter(picture)
    drawn = panel.plots[i].getAxis("left").generateDrawSpecs(painter)[2]
    painter.end()
    return [text for _rect, _flags, text in drawn]


def said(panel, t, y, key) -> str:
    """Who and what, without the time."""
    return panel._describe_x(t, y, key).split(" · ", 1)[1]


def test_who_plays_has_rows_for_the_instruments(timelines, songs, play):
    """As tall as a song's rows are, and named beside them."""
    low, mixed = songs
    tracks = ["parts", "tune"]
    play(tracks, ("rest", low, "rest", 0, BEATS, 0), who="parts")
    four = timelines.glw.ci.layout.rowStretchFactor(0)
    assert row_names(timelines, 0) == ["Drums", "Bass", "The rest", "Voice"]
    play(tracks, ("rest", low, "piano", 0, BEATS, 0), ("voice", mixed, "trumpet", 0, BEATS, 0), ("drums", low, "drums", 0, BEATS, 0))
    assert row_names(timelines, 0) == ["Drums", "Bass", "The rest", "Piano", "Trumpet", "Voice"]
    assert timelines.glw.ci.layout.rowStretchFactor(0) > four > 0 and timelines.glw.ci.layout.rowStretchFactor(1) < four


@pytest.mark.parametrize("who, rest, voice", [("parts", "The rest", "Voice part"), ("any", "Harmony level", "Tune level")])
def test_the_tracks_of_the_lanes_are_named(timelines, songs, play, who, rest, voice):
    play(["part:rest", "part:voice", "part:drums"], ("rest", songs[0], "rest", 0, BEATS, 0), who=who)
    assert names_beside(timelines) == [rest, voice, "Drums part"] == [timelines.list.item(i).text() for i in range(3)]


def test_the_names_in_the_list_go_with_the_walk(timelines, state, songs, play):  # noqa: F811
    """Those of the walk's tracks: without a walk, and of a song, they are the parts' again."""
    play(["part:rest", "part:voice"], ("rest", songs[0], "piano", 0, BEATS, 0))
    assert timelines.list.item(1).text() == "Tune level"
    state.set_walk_pieces([])
    timelines._draw()
    assert timelines.list.item(1).text() == "Voice part"
    play(["part:rest", "part:voice"], ("rest", songs[0], "piano", 0, BEATS, 0))
    pick(timelines.mode, "song")
    timelines._set_tracks(["part:rest", "part:voice"])
    assert [timelines.list.item(i).text() for i in range(2)] == ["The rest", "Voice part"]


@pytest.mark.parametrize("tracks", [["walk:songs"], ["walk:gain"], ["parts"], ["parts", "walk:songs", "tune"]])
def test_every_row_is_named(timelines, songs, play, tracks):
    """The margin is as wide as the longest name, and the same for all the tracks, so that their times agree."""
    low, mixed = songs
    play(tracks, ("rest", low, "acoustic guitar", 0, BEATS, 0), ("voice", mixed, "low brass", 0, BEATS, 0))
    lanes = {"Drums", "Bass", "Harmony", "Tune"}
    names = {"walk:songs": lanes, "walk:gain": lanes, "parts": {"Drums", "Bass", "The rest", "Voice", "Acoustic guitar", "Low brass"}}
    for i, key in enumerate(tracks):
        assert key not in names or set(row_names(timelines, i)) == names[key]
    assert len({p.getAxis("left").width() for p in timelines.plots}) == 1


def test_the_mouse_on_who_plays(state, timelines, songs, play):  # noqa: F811
    """The instrument of the row, in whichever lanes it plays: its songs, each at its own time and key; a dash where it is silent."""
    low, mixed = songs
    plan = play(["parts"], ("rest", low, "piano", 4, BEATS, 2), ("voice", mixed, "piano", 8, 8, 0), ("bass", mixed, "bass", 0, BEATS, 0))
    names = row_names(timelines, 0)
    piano, here = names.index("Piano") + 0.5, plan.lanes["voice"].pieces[0]
    t = here.length / 2
    text = said(timelines, t, piano, "parts")
    assert text.startswith(f"Piano: {state.label(low)} at ") and f", +2 and {state.label(mixed)} at " in text
    later = said(timelines, here.length + 0.5, piano, "parts")
    assert state.label(low) in later and " and " not in later.removeprefix("Piano: ").replace(state.label(low), "")
    assert said(timelines, t, names.index("Voice") + 0.5, "parts") == "Voice: –" and said(timelines, t, names.index("The rest") + 0.5, "parts") == "The rest: –"
    assert timelines._describe_x(plan.length + 1, piano, "parts") == ""


EVERY = [*WALK_TRACKS, *(key for _, entries in track_keys([]) for _, key in entries if key not in ONE_SONG)]


class Surface(QObject):
    """In place of the 3D surface: what it is given."""
    whatChanged = Signal(str)

    def __init__(self):
        super().__init__()
        self.said, self.title = "", ""

    def isVisible(self):  # noqa: N802 - Qt API
        return True

    def what_key(self):
        return "parts"

    def clear(self, text):
        self.said, self.title = text, ""

    def set_data(self, values, duration, title, **_how):
        self.said, self.title = "", title

    def set_playhead(self, seconds):
        self.at = seconds


@pytest.mark.slow("every track of a walk")
def test_a_walk_in_which_nobody_plays_the_harmony(timelines, songs, play):
    """It is a walk all the same, and each of its tracks is drawn, empty if it goes by the harmony."""
    plan = play(["walk:songs"], ("voice", songs[0], "voice", 0, BEATS, 0))
    assert not plan.lanes["rest"].pieces and "Walk that mixes parts · 1 pieces from 1 songs" in timelines.title.text()
    assert timelines.duration == plan.length and len(timelines.plots) == 1
    play(EVERY, ("voice", songs[0], "voice", 0, BEATS, 0))
    assert len(timelines.plots) == len(EVERY) and timelines.keys() == EVERY


def test_a_click_in_a_walk_without_harmony(timelines, state, songs, play):  # noqa: F811
    play(["walk:songs"], ("voice", songs[0], "voice", 0, BEATS, 0))
    asked = sent(state.walkSeekRequested)
    click_track(timelines, 0, 2.0)
    assert len(asked) == 1 and asked[0] == pytest.approx(2.0, abs=0.1)


def test_the_surface_of_a_walk_without_harmony(timelines, state, songs, play):  # noqa: F811
    """There as well it is a walk; without one, it says so."""
    surface = Surface()
    timelines.attach_surface(surface, lambda: None)
    play(["parts"], ("voice", songs[0], "voice", 0, BEATS, 0))
    assert surface.title.startswith("The walk") and not surface.said
    state.set_walk_pieces([])
    timelines.feed_surface()
    assert surface.said.startswith("No walk") and not surface.title


def test_a_walk_with_no_beat_yet(timelines, state, songs, play):  # noqa: F811
    """One of its lanes is not planned: nothing is drawn, and nothing goes wrong; then it grows."""
    plan = play(["walk:songs"], ("rest", songs[0], "rest", 0, BEATS, 0))
    state.set_walk_pieces([])
    state.set_walk_pieces(plan.lanes["rest"].pieces, dataclasses.replace(plan, rests={}))
    assert not timelines.plots and timelines.title.text().startswith("No walk")
    state.set_walk_pieces(plan.lanes["rest"].pieces, plan)
    timelines._walk_redraw.timeout.emit()
    assert len(timelines.plots) == 1 and "1 pieces" in timelines.title.text()


@pytest.mark.parametrize("key", ["river", "shares"])
def test_the_mouse_on_a_river(timelines, songs, play, key):
    """The instrument whose stream is there."""
    low, _mixed = songs
    plan = play([key], ("rest", low, "piano", 0, BEATS, 0), ("voice", low, "saxophone", 0, BEATS, 0))
    drawn, t = timelines._shapes[key].drawn, plan.length / 2
    assert drawn.streams == ["drums", "bass", "rest", "piano", "saxophone", "voice"]
    heard = {drawn.streams[i] for y in np.linspace(0.02, 0.98, 60) if (i := drawn.at(t, y, 0.001)) >= 0}
    assert heard == {"piano", "saxophone"}
    told = {said(timelines, t, y, key).split(":")[0] for y in np.linspace(0.02, 0.98, 60) if drawn.at(t, y, timelines._shapes[key].pixel()) >= 0}
    assert told == {"Piano", "Saxophone"}


@pytest.mark.parametrize("key, y, start", [
    ("walk:songs", 3.5, "Drums: "), ("walk:songs", 1.5, "Harmony (piano): "), ("walk:songs", 0.5, "Tune (voice): "),
    ("walk:gain", 0.5, "Drums: "), ("walk:gain", 2.5, "Harmony (piano): "), ("tune", 60.0, "Tune (voice): "),
    ("bass_note", 40.0, "Bass: "), ("part:rest", -10.0, "Harmony (piano): "), ("part:voice", -10.0, "Tune (voice): "), ("chords", 0.5, "Harmony (piano): ")])
def test_the_mouse_on_a_lane(state, timelines, songs, play, key, y, start):  # noqa: F811
    """Its name, and who plays in it; that of the harmony in the tracks of no lane."""
    low, mixed = songs
    play([key], ("rest", low, "piano", 0, BEATS, 0), *((part, mixed, part, 4, BEATS, 0) for part in ("drums", "bass", "voice")))
    assert said(timelines, 3.0, y, key).startswith(start + state.label(low if "Harmony" in start else mixed) + " at ")


def test_the_moment_in_the_song(timelines, songs, play):
    """Between the beats as they were laid, not evenly over the piece."""
    low, _mixed = songs
    plan = play(["walk:songs"], ("rest", low, "rest", 0, 4, 0), who="parts")
    p = plan.lanes["rest"].pieces[0]
    uneven = dataclasses.replace(p, laid=(0.0, 0.2, 0.4, 0.6, p.length), marks=(10.0, 11.0, 12.0, 13.0, 14.0))
    plan.lanes["rest"].pieces[0] = uneven
    assert said(timelines, 0.5, 1.5, "walk:songs").endswith(" at 0:12.5")
    plan.lanes["rest"].pieces[0] = dataclasses.replace(uneven, laid=())
    assert not said(timelines, 0.5, 1.5, "walk:songs").endswith(" at 0:12.5")


def test_a_walk_in_a_file(app, timelines, songs, play, tmp_path, monkeypatch):  # noqa: F811
    """*Save image…* writes the tracks of the walk too, as a drawing here: its words can be read in the file."""
    from hz441.gui import image_file

    low, mixed = songs
    play(["walk:songs", "river"], ("rest", low, "piano", 0, BEATS, 0), ("voice", mixed, "trumpet", 0, BEATS, 0))
    asked, path = [], tmp_path / "a.svg"
    monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda _parent, _what, start, _kinds: (asked.append(start), (str(path), ""))[1])
    click(timelines.save)
    text = path.read_text()
    assert asked[0].endswith("/walk timelines.png") and timelines.title.text() in text
    assert "Trumpet" in text and "Piano" in text and "River" in text
