"""Question and answer (M51, step 3): the two sides of a band that take turns (`analysis.turns`), how they are drawn (`talk`), the form
that says who is on each side (`sides_form`), the picture (`talk_view`), the track of Timelines and the statistic *Turns*. Each
alone, then in its panel."""

import os
import time

import numpy as np
import pytest

from helpers import click_track, ids_by_label, pick
from hz441.analysis import turns as Q
from hz441.analysis.turns import Sides
from kept import save_parts
from test_parts import SAMPLE_RATE, SHARES, PartsStore, load_audio

N = 240                 # beats
QUIET = -60.0


def _gate(n=N, beats=8):
    """On and off by turns."""
    return np.arange(n) // beats % 2 == 0


def _level(on, loud=-3.0):
    return np.where(on, loud, QUIET).astype(np.float32)


def _band(**others):
    """A voice and a trumpet by turns, over a bass and drums that go on."""
    return {"drums": _level(np.ones(N, bool)), "bass": _level(np.ones(N, bool), -6.0), "rest": _level(~_gate()),
            "voice": _level(_gate()), "trumpet": _level(~_gate(), -8.0), "left": np.full(N, QUIET, np.float32), **others}


@pytest.fixture
def app():
    """The application, with fresh settings."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


@pytest.fixture
def state(app, project, tmp_path, monkeypatch):
    """The songs of the test library, none of them separated; they are short, and so is the window."""
    from hz441.gui.state import AppState

    monkeypatch.setattr(Q, "WINDOW", 16)
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path / "parts"))
    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.shutdown()


@pytest.fixture
def ids(state):
    return ids_by_label(state.project, state.embedding)


@pytest.fixture
def separate(state, ids):
    """Separate a song into its parts, a trumpet and a piano; the voice and the trumpet sing by turns of two seconds, or not."""
    def separate(label, by_turns=True, names=("trumpet", "piano")):
        tid = ids[label]
        x = load_audio(state.project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
        on = np.arange(x.shape[-1]) // (2 * SAMPLE_RATE) % 2 == 0
        parts = np.concatenate([SHARES * x, np.stack([0.2 * x] * (len(names) + 1))])
        if by_turns:
            parts[3] *= on
            parts[4] *= ~on
        save_parts(state.project.parts, tid, parts, x, instruments=[*names, "left"])
        return tid

    return separate


# --- the measure ---------------------------------------------------------------------------------


def test_a_side_is_as_loud_as_its_parts_together():
    """Two of −10 dB make −7; none is quieter than a part that does not play."""
    level = {"voice": np.full(50, -10.0), "trumpet": np.full(50, -10.0), "bass": np.full(50, np.nan)}
    assert Q.side_level(level, ["voice", "trumpet"]) == pytest.approx(-6.99, abs=0.01)
    assert Q.side_level(level, ["bass"]) == pytest.approx(-30) and Q.side_level(level, []) == pytest.approx(-30)


def test_who_takes_turns():
    """1 where one goes up as the other goes down, −1 where they go together, 0 where one of them hardly moves."""
    a, b = (Q.side_level({"x": _level(on)}, ["x"]) for on in (_gate(), ~_gate()))
    assert Q.taking_turns(a, b).min() > 0.95 and Q.taking_turns(a, a).max() < -0.95
    assert not Q.taking_turns(a, np.full(N, -5.0)).any() and not Q.taking_turns(a, -10 + 0.2 * (b + 10)).any()
    half = np.where(np.arange(N) < N // 2, b, a)                # by turns in the first half, together in the second
    turns = Q.taking_turns(a, half)
    assert turns[:80].min() > 0.9 and turns[-80:].max() < -0.9
    assert np.allclose(Q.taking_turns(np.stack([a, a]), np.stack([b, a])), [Q.taking_turns(a, b), Q.taking_turns(a, a)])


def test_the_score():
    """All of the song, half of it, or not even by half."""
    assert Q.score(np.ones(10)) == 1 and Q.score(np.repeat([1.0, -1.0], 5)) == 0.5 and Q.score(np.full(10, 0.5)) == 0


# --- who is on each side -------------------------------------------------------------------------


def test_the_sides_that_are_proposed():
    """Those that take turns, the voice above; not who goes on all the time."""
    assert Q.propose(_band()) == Sides(("voice",), ("trumpet",))


def test_the_drums_are_not_proposed():
    """However much they answer."""
    level = _band(trumpet=np.full(N, QUIET), rest=np.full(N, QUIET), drums=_level(~_gate()), piano=_level(np.ones(N, bool)))
    assert "drums" not in Q.propose(level).streams


def test_the_rest_or_its_instruments():
    """The rest is on a side only in a song whose instruments are not known."""
    four = {name: level for name, level in _band().items() if name in ("drums", "bass", "rest", "voice")}
    assert Q.propose(four) == Sides(("voice",), ("rest",)) and "rest" not in Q.speakers(_band())


def test_who_joins_a_side():
    """A trombone that plays while the trumpet does not and the voice does not either; not a guitar that plays all the time."""
    turn = np.arange(N) // 8 % 4
    level = _band(voice=_level(turn % 2 == 0), trumpet=_level(turn == 1), **{
        "low brass": _level(turn == 3), "electric guitar": _level(np.ones(N, bool))})
    assert Q.propose(level) == Sides(("voice",), ("low brass", "trumpet"))


def test_where_nobody_takes_turns():
    """The two loudest, and no clear turns."""
    level = {"bass": np.full(N, -12.0), "piano": np.full(N, -4.0), "violins": np.full(N, -5.0), "left": np.full(N, -15.0)}
    assert Q.propose(level) == Sides(("violins",), ("piano",))
    found = Q.talk(level)
    assert found.share == 0 and not found.clear


def test_when_turns_are_clear():
    """From a tenth of the song on."""
    turns = np.full(100, 0.55)                      # (nearly, all the time)
    turns[:9] = 0.9
    assert not Q.Talk(Sides(("voice",), ("bass",)), turns).clear
    turns[9] = 0.61
    found = Q.Talk(Sides(("voice",), ("bass",)), turns)
    assert found.clear and found.share == pytest.approx(0.1) and Q.Talk(Sides(), turns[:0]).share == 0


def test_nobody_to_propose():
    """A soloist, or a song shorter than two windows; each is told."""
    alone = _band(voice=np.full(N, QUIET), trumpet=np.full(N, QUIET), rest=np.full(N, QUIET))
    short = {name: level[:90] for name, level in _band().items()}
    assert Q.talk(alone) is None and "nobody answers" in Q.why_nobody(alone)
    assert Q.talk(short) is None and "too short" in Q.why_nobody(short)


def test_sides_by_hand():
    """As they are given, also the drums; without those that the song does not have, and none if nobody is left."""
    level = _band()
    found = Q.talk(level, Sides.of(["trumpet", "drums", "organ"], ["voice"]))
    assert found.sides == Sides(("drums", "trumpet"), ("voice",)) and found.share < 1
    assert Q.talk(level, Sides(("voice",), ("trumpet",))).share == 1
    assert Q.talk(level, Sides(("voice",), ())).share == 0
    for nobody in (Sides(), Sides(("organ",), ())):
        assert Q.talk(level, nobody) is None and "either side" in Q.why_nobody(level, nobody)


def test_the_order_of_the_sides():
    """That of the river, from the line outwards; and all of them from the foot up."""
    sides = Sides.of(["voice", "piano"], ["trumpet", "bass"])
    assert sides == Sides(("piano", "voice"), ("bass", "trumpet")) and sides.streams == ["trumpet", "bass", "piano", "voice"]


# --- the picture in numbers ----------------------------------------------------------------------


def test_how_bright():
    """Dim where they take no turns, full where they do, and no sudden change."""
    light = Q.brightness(np.repeat([-1.0, 1.0], 50))
    assert light[:35] == pytest.approx(Q.DIM) and light[-35:] == pytest.approx(1) and np.abs(np.diff(light)).max() < 0.5


def test_on_two_sides_of_a_line():
    """From the line outwards, on the same scale: the wider side fills its half."""
    width = np.tile([0.2, 0.1, 0.5, 0.3], (50, 1))              # two below, two above
    full = Q.full_side(width, 2)
    assert full == pytest.approx(0.8)
    edges = Q.facing(width, 2, full)
    assert edges.shape == (5, 50) and edges[:, 0] == pytest.approx([0.5 - 0.3 / 1.6, 0.5 - 0.1 / 1.6, 0.5, 0.5 + 0.5 / 1.6, 1.0])
    assert Q.facing(10 * width, 2, full).min() == 0 and Q.facing(10 * width, 2, full).max() == 1      # it does not leave the picture
    assert Q.facing(width[:, 2:], 0, full)[0] == pytest.approx(0.5)     # nobody below


# --- its shape -----------------------------------------------------------------------------------


def _shape(level=None, sides=None):
    """In 120 s; by turns in the first half only, where the trumpet answers."""
    from hz441.gui.talk import TalkShape

    level = level or _band(trumpet=_level(np.where(np.arange(N) < N // 2, ~_gate(), True), -8.0))
    talk = Q.talk(level, sides or Sides(("voice",), ("trumpet",)))
    return TalkShape(np.arange(N) / 2, Q.side_widths(level, talk.sides), 120.0, talk)


def test_one_above_and_one_below(app):
    laid = _shape().lay_out(2.5, 10.0, -200.0, 230.0, 0.0, 120.0)
    box = {name: shape.boundingRect() for name, shape in laid.streams}
    assert list(box) == ["trumpet", "voice"] and (laid.top, laid.line) == (30, 130)
    assert box["voice"].bottom() == pytest.approx(130) and box["voice"].top() == pytest.approx(30, abs=1)
    assert box["trumpet"].top() == pytest.approx(130) and 180 < box["trumpet"].bottom() < 220           # it is softer


def test_what_is_said_of_a_stream(app):
    """How loud, and whether they take turns there."""
    shape = _shape()
    assert shape.describe(18.2, 0.7, 0.1) == "Voice, −3 dB, taking turns"
    assert shape.describe(14.2, 0.4, 0.1) == "Trumpet, −8 dB, taking turns"
    assert shape.describe(110.2, 0.4, 0.1) == "Trumpet, −8 dB, not taking turns"
    assert shape.describe(18.2, 0.2, 0.1) == ""


def _painted(shape, w=600, h=200):
    from PySide6.QtGui import QImage, QPainter

    from hz441.gui.part_colours import GROUND

    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(GROUND)
    p = QPainter(image)
    shape.paint(p, shape.lay_out(w / 120, 0.0, -h, h, 0.0, 120.0))
    p.end()
    return image


def _near(colour, other, by=6):
    return all(abs(a - b) <= by for a, b in zip(colour.getRgb()[:3], other.getRgb()[:3]))


def test_bright_where_they_take_turns(app):
    """In the colours of the parts, and dim elsewhere, as `shade` makes them."""
    from hz441.gui.part_colours import COLOURS, GROUND, shade

    image = _painted(_shape())
    assert _near(image.pixelColor(88, 30), COLOURS["voice"]) and _near(image.pixelColor(70, 130), COLOURS["trumpet"])
    assert _near(image.pixelColor(550, 130), shade("trumpet", Q.DIM)) and _near(image.pixelColor(70, 50), GROUND)
    assert not _near(image.pixelColor(550, 130), COLOURS["trumpet"], 60) and image.pixelColor(300, 100).lightness() > 60    # the line


def test_no_clear_turns_is_said(app, monkeypatch):
    """In a corner of the picture, and only then."""
    from hz441.gui import talk

    steady = _shape({**_band(), "voice": np.full(N, -3.0), "trumpet": np.full(N, -8.0)})
    clear = _shape()
    assert clear.talk.clear and not steady.talk.clear
    with_words = [_painted(shape) for shape in (clear, steady)]
    monkeypatch.setattr(talk, "NOTHING_CLEAR", "")
    without = [_painted(shape) for shape in (clear, steady)]
    assert with_words[0] == without[0] and with_words[1] != without[1]


def test_names_can_be_read(app):
    """On a dim stream a name is white, on a bright one of the same colour dark."""
    from PySide6.QtGui import QPainter, QPicture

    from hz441.gui.river import INKS, Laid

    shape, pens = _shape(), []

    class Painter(QPainter):
        def drawText(self, *_a):  # noqa: N802 - Qt API
            pens.append(self.pen().color().name())

    page = QPicture()
    p = Painter(page)
    shape.paint_names(p, Laid([], [("trumpet", 70.0, 1.0), ("trumpet", 550.0, 1.0)], np.array([[0, 100, 500, 600], [1, 1, Q.DIM, Q.DIM]])))
    p.end()
    assert pens == [INKS[0].name(), INKS[1].name()]


def test_beside_the_track(app):
    """The names from the top down, with a line between the sides; a river has none."""
    from hz441.gui.river import key_text

    text = key_text("Question", ["bass", "piano", "trumpet", "voice"], np.ones((9, 4)), below=1)
    at = [text.index(word) for word in ("Question", "Voice", "Trumpet", "Piano", "──", "Bass")]
    assert at == sorted(at) and "──" not in key_text("River", ["trumpet", "bass"], np.ones((9, 2)))
    quiet = key_text("Question", ["trumpet", "bass", "voice"], np.array([[1, 0, 1.0]]), below=2)       # one of them hardly plays
    assert "Bass" not in quiet and quiet.index("Voice") < quiet.index("──") < quiet.index("Trumpet")


# --- what is kept, and what a picture is given ---------------------------------------------------


def test_the_choice_of_a_song(state):
    """Told when it is another; none is as before."""
    told, sides = [], Sides(("voice",), ("bass",))
    state.sidesChanged.connect(told.append)
    state.set_sides(3, None)
    assert not told
    state.set_sides(3, sides)
    state.set_sides(3, Sides(("voice",), ("bass",)))
    assert told == [3] and state.sides == {3: sides}
    state.set_sides(3, None)
    assert told == [3, 3] and not state.sides


def test_the_talk_of_a_song(state, ids, separate):
    from hz441.gui.picture_data import NO_SONG, NOT_SEPARATED, PictureData

    data = PictureData(state)
    assert data.talk(ids["mixed"]) is None and data.why_no_talk(ids["mixed"]) == NOT_SEPARATED
    assert data.talk(-1) is None and data.why_no_talk(-1) == NO_SONG
    tid, rows = separate("mixed"), state.embedding.rows(ids["mixed"])
    shape = data.talk(tid)
    assert shape.talk.sides == Sides(("voice",), ("trumpet",)) and shape.talk.clear
    assert shape.width.shape == (rows.stop - rows.start, 2) and np.allclose(shape.edges[:-1], state.embedding.times[rows])
    state.set_sides(tid, Sides(("piano",), ("drums",)))
    assert data.talk(tid).streams == ["drums", "piano"]
    state.set_sides(tid, Sides())
    assert data.talk(tid) is None and "either side" in data.why_no_talk(tid)


# --- the form ------------------------------------------------------------------------------------


@pytest.fixture
def form(app):
    from hz441.gui.sides_form import SidesForm

    form = SidesForm()
    form.show_sides(["voice", "trumpet", "drums"], Sides(("voice",), ("trumpet",)), by_hand=False, said="They take turns")
    yield form
    form.close()


def _places(form):
    return {name: next(place for place, button in buttons.items() if button.isChecked()) for name, buttons in form.rows.items()}


def test_the_form_shows_the_sides(form):
    assert _places(form) == {"voice": "above", "trumpet": "below", "drums": "out"}
    assert form.said.text() == "They take turns" and not form.auto.isEnabled()
    form.show_sides(["voice", "trumpet", "drums"], None, by_hand=True)
    assert set(_places(form).values()) == {"out"} and form.auto.isEnabled()


def test_a_click_puts_a_part_on_a_side(form):
    """All the sides are told, in the order of the river; showing them tells nothing."""
    told = []
    form.changed.connect(told.append)
    form.show_sides(["voice", "trumpet", "drums"], Sides(("voice",), ("trumpet",)), by_hand=True)
    assert not told
    form.rows["drums"]["below"].click()
    form.rows["voice"]["out"].click()
    assert told == [Sides(("voice",), ("drums", "trumpet")), Sides((), ("drums", "trumpet"))]
    form.auto.click()
    assert told[-1] is None


def test_the_form_for_another_song(app, form):
    """Its own parts, and none of those before."""
    from PySide6.QtWidgets import QLabel

    form.show()
    form.show_sides(["saxophone", "piano"], Sides(("saxophone",), ("piano",)), by_hand=False)
    app.processEvents()                                     # (a window that opens meanwhile, of another test, closes the form)
    assert list(form.rows) == ["saxophone", "piano"] and _places(form) == {"saxophone": "above", "piano": "below"}
    assert [w.text() for w in form.findChildren(QLabel) if w.isVisibleTo(form) and w.text()] == ["Saxophone", "Piano"]


# --- the picture ---------------------------------------------------------------------------------


@pytest.fixture
def picture(state):
    from hz441.gui.picture_data import PictureData
    from hz441.gui.talk_view import TalkPicture

    return TalkPicture(PictureData(state))


def test_songs_in_the_picture(state, ids, separate, picture):
    """Each in a view of its own, and a legend with everybody in any."""
    one, two = separate("mixed"), separate("high", names=("trumpet", "organ"))
    state.set_sides(two, Sides(("voice",), ("organ",)))
    views = [picture.view() for _ in range(3)]
    assert not picture.key().patches
    for view, tid in zip(views, (one, two, ids["low"])):
        picture.put(view, tid)
    assert [(v.track_id, v.title) for v in views[:2]] == [(tid, state.label(tid)) for tid in (one, two)]
    assert views[2].drawn is None and "not been separated" in views[2].message
    assert [name for name, _ in picture.key().patches] == ["Voice", "Trumpet", "Organ"]


def test_other_sides_for_a_song_that_is_shown(state, separate, picture):
    """Only that song is drawn again."""
    one, two = separate("mixed"), separate("high")
    views = [picture.view() for _ in range(2)]
    for view, tid in zip(views, (one, two)):
        picture.put(view, tid)
    before = views[1].drawn
    state.set_sides(one, Sides(("piano",), ("bass",)))
    assert views[0].drawn.streams == ["bass", "piano"] and views[1].drawn is before
    state.set_sides(one, None)
    assert views[0].drawn.streams == ["trumpet", "voice"]


def test_a_song_separated_meanwhile(state, ids, separate, picture):
    view = picture.view()
    picture.put(view, ids["mixed"])
    assert view.drawn is None
    separate("mixed")
    state.partsChanged.emit()
    assert view.drawn.streams == ["trumpet", "voice"]


# --- in the panels -------------------------------------------------------------------------------


@pytest.fixture
def timelines(app, state):
    """The panel with the preset *Question and answer*."""
    import shiboken6

    from hz441.gui.timelines_panel import TimelinesPanel

    panel = TimelinesPanel(state)
    panel.resize(1000, 600)
    panel.preset.setCurrentIndex(panel.preset.findData("Question and answer"))
    panel._preset_chosen(0)
    panel.show()
    yield panel
    panel.sides.form.close()
    panel.close()
    shiboken6.delete(panel)


def _notes(panel):
    return [i.toPlainText() for p in panel.plots for i in p.items if hasattr(i, "toPlainText")]


def test_the_track(app, state, ids, separate, timelines):
    """Drawn, named and told, of a song that is separated."""
    state.set_focus(ids["mixed"])
    assert timelines.keys() == ["talk", "river", "form"] and sum("not separated" in t for t in _notes(timelines)) == 2
    assert not timelines.sides.isEnabled() and "take turns" not in timelines.info.text()
    separate("mixed")
    state.partsChanged.emit()
    talk = timelines._shapes["talk"].drawn
    assert talk.streams == ["trumpet", "voice"] and not any("separated" in t for t in _notes(timelines))
    assert "sides proposed by the program: they take turns in " in timelines.info.text() and timelines.sides.isEnabled()
    beside = [timelines.glw.getItem(i, 0).text for i in range(2)]
    assert "Trumpet" in beside[0] and "Piano" not in beside[0] and "──" in beside[0] and "Piano" in beside[1] and "──" not in beside[1]
    app.processEvents()
    assert "Voice, " in timelines._describe_x(1.0, 0.55, "talk") and "Trumpet, " in timelines._describe_x(3.0, 0.45, "talk")
    assert "taking turns" in timelines._describe_x(1.0, 0.55, "talk") and "% of the band" in timelines._describe_x(1.0, 0.5, "river")


def test_no_clear_turns_in_the_track(state, separate, timelines):
    state.set_focus(separate("mixed", by_turns=False))
    assert "no clear turns" in timelines.info.text() and not timelines._shapes["talk"].drawn.talk.clear


def test_the_form_in_timelines(state, separate, timelines):
    """What is chosen is drawn at once, kept for the song, and *Auto* goes back."""
    one, two = separate("mixed"), separate("high")
    state.set_focus(one)
    form = timelines.sides.form
    assert set(form.rows) == {"voice", "trumpet", "piano", "left", "bass", "drums"} and not form.auto.isEnabled()
    form.rows["piano"]["above"].click()
    assert timelines._shapes["talk"].drawn.streams == ["trumpet", "piano", "voice"] and "chosen by you" in timelines.info.text()
    assert form.auto.isEnabled() and form.rows["piano"]["above"].isChecked() and "chosen by you" in form.said.text()
    state.set_focus(two)
    assert timelines._shapes["talk"].drawn.streams == ["trumpet", "voice"] and not form.auto.isEnabled()
    state.set_focus(one)
    assert timelines._shapes["talk"].drawn.streams == ["trumpet", "piano", "voice"]
    form.auto.click()
    assert timelines._shapes["talk"].drawn.streams == ["trumpet", "voice"] and not state.sides


def test_everybody_out(state, separate, timelines):
    """It is told, and somebody can be put on a side again."""
    state.set_focus(separate("mixed"))
    form = timelines.sides.form
    for name in ("voice", "trumpet"):
        form.rows[name]["out"].click()
    assert "talk" not in timelines._shapes and "Nobody is on either side" in _notes(timelines) and timelines.sides.isEnabled()
    form.rows["bass"]["below"].click()
    assert timelines._shapes["talk"].drawn.streams == ["bass"]


def test_the_button_only_with_the_track(state, separate, timelines):
    state.set_focus(separate("mixed"))
    assert not timelines.sides.isHidden()
    timelines._set_tracks(["river"])
    timelines._tracks_changed()
    assert timelines.sides.isHidden() and "take turns" not in timelines.info.text()
    timelines._add_track("talk")
    assert not timelines.sides.isHidden()
    pick(timelines.mode, "songs")
    assert timelines.sides.isHidden()


def test_a_click_plays(app, state, separate, timelines):
    """A click of the mouse on the picture itself, on either side of the line, and on the river's two."""
    tid, asked = separate("mixed"), []
    state.seekRequested.connect(lambda *it: asked.append(it))
    state.set_focus(tid)
    timelines._set_tracks(["talk", "river", "shares"])
    timelines._tracks_changed()
    app.processEvents()
    for row, seconds, height in ((0, 5.0, 0.6), (0, 7.0, 0.4), (1, 9.0, 0.5), (2, 11.0, 0.5)):
        asked.clear()
        click_track(timelines, row, seconds, height)
        assert asked == [(tid, pytest.approx(seconds, abs=0.1))], timelines.keys()[row]


def test_smoothed_over_seconds(state, separate, timelines):
    """As the river is; the turns stay."""
    state.set_focus(separate("mixed"))
    rough = timelines._shapes["talk"].drawn
    timelines.smoothing.setValue(4.0)
    soft = timelines._shapes["talk"].drawn
    assert np.ptp(soft.width[8:-8, 0]) < 0.7 * np.ptp(rough.width[8:-8, 0]) and np.array_equal(soft.talk.turns, rough.talk.turns)


def test_a_walk_has_none(state, separate, timelines):
    """It is not offered, and a track that is there says so."""
    from hz441.shadow import Piece

    tid = separate("mixed")
    state.walk_pieces = [Piece(0.0, 6.0, tid, 0.0, 0.0, 0.0), Piece(6.0, 6.0, tid, 12.0, 0.0, 0.0)]

    def offered():
        timelines._fill_add_menu()
        return {a.text() for group in timelines.add_menu.actions() for a in group.menu().actions()}

    assert "Question and answer" in offered()
    pick(timelines.mode, "walk")
    assert "River" in offered() and "Question and answer" not in offered()
    timelines._set_tracks(["talk", "river"])
    timelines._draw()
    assert "of one song only" in _notes(timelines) and list(timelines._shapes) == ["river"]


def test_side_by_side(app, state, separate):
    """Beside other pictures, with the sides chosen."""
    from hz441.gui.side_by_side import SideBySidePanel

    songs = [separate("mixed"), separate("high")]
    panel = SideBySidePanel(state)
    try:
        assert list(panel.pictures)[-2] == "talk"
        panel.options.pictures.choose(["talk"])
        state.set_shown(songs)
        panel.resize(900, 600)
        panel.show()

        def filled():
            until = time.monotonic() + 20
            while time.monotonic() < until and not panel.views.full():
                app.processEvents()
            assert panel.views.full()

        filled()
        state.set_sides(songs[1], Sides(("piano",), ("bass",)))
        filled()
        assert [panel.views.views[tid, "talk"].drawn.streams for tid in songs] == [["trumpet", "voice"], ["bass", "piano"]]
        assert "Piano" in {name for name, _ in panel.heads["talk"].view.key.patches}
        panel._open("talk")
    finally:
        panel.form.close()
        panel.close()


# --- the statistic -------------------------------------------------------------------------------


def test_the_turns_of_songs(state, ids, separate, monkeypatch):
    """Of those that are separated; none where there is nobody to answer; not of a damaged one."""
    store, emb = state.project.parts, state.embedding
    one, two, three = separate("mixed"), separate("high", by_turns=False), separate("low")
    found = Q.turns_of_songs(store, emb, [one, two, ids["quiet_intro"]])
    assert set(found) == {one, two} and found[one] > 0.7 and found[two] == 0
    monkeypatch.setattr(Q, "speakers", lambda _level: ["voice"])
    assert Q.turns_of_songs(store, emb, [one]) == {one: 0.0}
    monkeypatch.undo()
    real = store.levels
    monkeypatch.setattr(store, "levels", lambda tid: real(tid) if tid != three else (_ for _ in ()).throw(OSError("gone")))
    assert set(Q.turns_of_songs(store, emb, [one, three])) == {one}


def test_the_statistic(state, ids, separate):
    """In the song statistics: missing for a song that is not separated, whatever the sides chosen by hand."""
    tid = separate("mixed")
    state.set_sides(tid, Sides(("piano",), ("bass",)))
    stats = state.song_stats(state.embedding)
    turns = stats.column("turns")
    assert turns[stats.row(tid)] > 0.7 and np.isnan(turns[stats.row(ids["high"])])
    assert state._lines[tid]["turns"] == turns[stats.row(tid)]


def test_where_the_statistic_is(app):
    """Among the parts, in the preset of who plays, and in words for the Map."""
    from hz441.analysis.song_stats import BY_KEY, FROM_PARTS
    from hz441.analysis.songmap import WORDS
    from hz441.gui.stats_columns import PRESETS

    assert BY_KEY["turns"].group == "Parts" and "turns" in FROM_PARTS and "turns" in PRESETS["Who plays"] and "songstat.turns" in WORDS
