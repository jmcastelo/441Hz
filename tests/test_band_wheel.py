"""The band wheel (M51): what it holds (`analysis.band_wheel`), of a made-up band whose notes are known; its drawing and what the mouse
finds (`gui.band_wheel_view`); and the picture in the panels, of a song that is separated and read bit by bit."""

import dataclasses
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import ids_by_label, pick
from kept import save_parts

from hz441.analysis import band_wheel as BW
from hz441.analysis.bars import Bars
from hz441.analysis.rhythm_wheel import Wheel
from hz441.audio import load_audio
from hz441.features.hits import PLACES
from hz441.features.part_notes import HITS, STARTS
from hz441.parts import SAMPLE_RATE
from hz441.parts.store import PartsStore

BEAT = 0.5
LOUD, SILENT = -6.0, -60.0


def folded(n, group=4, first=0, sure=None):
    """The wheel of a song of n beats, whose beat `first` begins a bar."""
    count = np.arange(n) - first + (group if first else 0)
    sure = np.ones(n) if sure is None else sure
    nothing = np.zeros(group * 8)
    return Wheel(track_id=7, times=1 + BEAT * np.arange(n), durations=np.full(n, BEAT), strength=np.zeros((n, 8)), loudness=np.zeros(n),
                 audible=np.ones(n, bool), parts=None, group=group, auto_group=True, phase=first, turn=0, count=count, ring=count // group,
                 place=count % group, rings=int(count[-1]) // group + 1, tempo=120.0, steadiness=1.0, level=0.5, points=1.0,
                 signature=nothing, low=nothing, high=nothing, pattern=SimpleNamespace(found=True, likeness=np.zeros(28)),
                 bars=Bars(group, count, sure, True))


def band(n=32, group=4, first=0, sure=None, **levels):
    """The kick on 1 and 3, the snare on 2 and 4, the cymbals twice a beat; a bass on 1 and half after 2; a piano from beat 16 on,
    softly on every beat; an organ that holds its notes; and a trumpet that plays two beats."""
    w = folded(n, group, first, sure)
    hits, starts = np.zeros((n, 3, PLACES)), {name: np.zeros((n, PLACES)) for name in ("bass", "piano", "organ", "trumpet")}
    hits[w.place % 2 == 0, 0, 0] = hits[w.place % 2 == 1, 1, 0] = 8
    hits[:, 2, [0, 6]] = 4, 2
    starts["bass"][w.place == 0, 0] = starts["bass"][w.place == 1, 6] = 6
    starts["piano"][16:, 0] = 5
    starts["organ"][:, 0] = 0.2
    starts["trumpet"][:2, 0] = 9
    level = {name: np.full(n, LOUD) for name in ("drums", "bass", "voice", "left", "organ", "piano", "trumpet")} | levels
    level["piano"][:16] = level["trumpet"][2:] = level["voice"][:] = SILENT
    return BW.band_wheel(w, level, starts, hits)


def ring_of(bw, name):
    return next(ring for ring in bw.rings if ring.name == name)


# --- what it holds -------------------------------------------------------------------------------


def test_the_rings_and_their_order():
    """The drums inside, in three thin ones, then as in the river; none for who hardly plays, nor for what is left."""
    bw = band()
    assert [ring.name for ring in bw.rings] == ["Kick", "Snare", "Cymbals", "Bass", "Organ", "Piano"]
    assert [ring.part for ring in bw.rings] == ["drums"] * 3 + ["bass", "organ", "piano"]
    inner, outer = np.array([(ring.inner, ring.outer) for ring in bw.rings]).T
    assert np.isclose(inner[0], BW.RING_IN) and np.isclose(outer[-1], BW.RING_OUT) and np.allclose(outer[:-1], inner[1:])
    assert np.allclose((outer - inner)[:3], BW.THIN * (outer - inner)[3]) and np.allclose((outer - inner)[3:], (outer - inner)[3])
    assert ring_of(bw, "Piano").share == 0.5 and ring_of(bw, "Bass").share == 1


def test_of_a_song_with_its_instruments_the_rest_has_no_ring():
    assert BW.ring_names(["voice", "rest", "drums", "bass"]) == ["drums", "bass", "rest", "voice"]
    assert BW.ring_names(["voice", "rest", "left", "piano", "drums", "bass"]) == ["drums", "bass", "piano", "voice"]


def test_the_average_bar():
    bw = band()
    for name, places in (("Kick", [0, 24]), ("Snare", [12, 36]), ("Cymbals", [0, 12, 24, 36]), ("Bass", [0, 18])):
        ring = ring_of(bw, name)
        assert ring.average.shape == (4 * PLACES,) and np.allclose(ring.average[places], 1), name
        assert np.isclose(ring.average.sum(), len(places) if name != "Cymbals" else 4 * 1.5), name
        assert np.allclose(ring.glow[places], 1) and np.count_nonzero(ring.glow) == np.count_nonzero(ring.average)


def test_only_where_it_plays_counts():
    """A part that comes in half way through has a full average, and empty bars until then."""
    ring = ring_of(band(), "Piano")
    assert np.allclose(ring.average[::PLACES], 1)
    assert np.isnan(ring.bars[:4]).all() and np.isfinite(ring.bars[4:]).all()


def test_only_the_pulse_counts():
    """The beats of a lead-in or an ending are among the bars, not in the average; without any on the pulse, all are."""
    sure = np.ones(32)
    sure[16:24] = 0
    of = band(sure=sure)
    ring = ring_of(of, "Bass")
    other = dataclasses.replace(ring, bars=ring.bars.copy())
    other.bars[4:6] = 1
    assert np.allclose(other.average, ring.average) and np.allclose(other.often, ring.often) and other.glow_by_bars(8)[4].min() > 0.9
    assert np.allclose(ring_of(band(sure=np.zeros(32)), "Bass").average, ring_of(band(), "Bass").average)


def test_a_part_that_starts_no_notes_stays_dark():
    """Its rises are beside a floor, not beside its own strongest."""
    ring = ring_of(band(), "Organ")
    assert np.isclose(ring.average.max(), 0.1) and ring.glow.max() < 0.45 and not (ring.bars >= BW.STARTS).any()


def test_what_starts_all_the_time_stays_dark():
    """The crackle of an old record: strong everywhere, and nowhere more than elsewhere. But one place that stands out of it is bright."""
    ring = ring_of(band(400), "Bass")
    ring.bars[:] = np.random.default_rng(3).uniform(0.6, 1, ring.bars.shape)
    assert ring.average.min() > 0.7 and ring.glow.max() < 0.3 and np.median(ring.glow_by_bars(4)) < 0.2
    ring = ring_of(band(), "Bass")
    ring.bars[:] = 0.5
    ring.bars[:, 7] = 1
    assert ring.glow[7] == 1 and np.count_nonzero(ring.glow) == 1


def test_how_often_a_note_starts():
    """A note played a little late in some bars counts at the places beside."""
    ring = ring_of(band(), "Bass")
    ring.bars[::2, 0], ring.bars[::2, 1] = 0, 1
    ring.bars[1, 0] = 0
    assert np.isclose(ring.often[0], 7 / 8) and np.isclose(ring.often[1], 7 / 8) and np.isclose(ring.often[2], 0.5)
    ring = ring_of(band(), "Bass")
    ring.bars[2] = 0
    ring.bars[2, -1] = 1                      # just before a bar: beside the first place of the next, not of its own
    assert np.isclose(ring.often[0], 7 / 8)


def test_every_bar():
    """Bars go together when there is no room for each; the brightest are 1, and where the part does not play there is nothing."""
    bw = band()
    piano, bass = ring_of(bw, "Piano"), ring_of(bw, "Bass")
    assert piano.glow_by_bars(100).shape == (8, 48) and piano.glow_by_bars(3).shape == (3, 48) and piano.glow_by_bars(0).shape == (1, 48)
    each = piano.glow_by_bars(8)
    assert np.isnan(each[:4]).all() and np.allclose(each[4:, ::PLACES], 1) and np.nansum(each) == 16
    assert list(bass.bins(3)) == [0, 0, 0, 1, 1, 1, 2, 2]
    bass.bars[0] = 0
    assert np.allclose(bass.glow_by_bars(4)[:, 0], [0.5**BW.CURVE, 1, 1, 1])


def test_a_bar_of_seven():
    bw = band(35, 7)
    assert bw.places == 84 and np.isclose(np.degrees(np.diff(bw.edges(0))[0]), 360 / 84)
    assert np.flatnonzero(ring_of(bw, "Bass").average).tolist() == [0, 18]


def test_places_by_angle_and_radius():
    """A place is centred on its tick; the first one reaches to both sides of twelve o'clock."""
    bw = band()
    for k in (0, 1, 13, 47):
        a, e = bw.edges(k)
        assert bw.place_at(a + 1e-6) == bw.place_at(e - 1e-6) == bw.place_at((a + e) / 2 - 2 * np.pi) == k
    bass = ring_of(bw, "Bass")
    assert bw.ring_at(bass.inner) is bass and bw.ring_at(bass.outer - 1e-9) is bass
    assert bw.ring_at(0.1) is None and bw.ring_at(0.96) is None


def test_the_bar_and_the_place_of_a_moment():
    bw = band(first=2)                                          # two beats before the first full bar
    start = bw.wheel.times
    assert bw.cell(start[0]) == (0, 24) and bw.cell(start[2]) == (1, 0) and bw.cell(start[3] + BEAT / 2) == (1, 18)
    step = BEAT / PLACES
    assert bw.cell(start[2] - 0.6 * step) == (0, 47) and bw.cell(start[2] - 0.4 * step) == (1, 0)       # half a place early
    assert bw.cell(start[-1] + BEAT) == (int(bw.wheel.ring[-1]), int(bw.wheel.place[-1]) * PLACES + 11) and bw.cell(0) == (0, 24)


def test_once_round_from_a_place():
    bw = band(first=2)
    start = bw.wheel.times
    assert bw.beat(0, 0) is None and bw.turn(0, 0) is None and bw.beat(1, 18) == 3
    assert np.allclose(bw.turn(1, 18), (start[3] + BEAT / 2, 4 * BEAT))
    last = int(bw.wheel.ring[-1])
    assert np.allclose(bw.turn(last, 6), (start[-2] + BEAT / 2, 1.5 * BEAT))        # to the end of the song
    bw.wheel.count[8:] += 2                                     # a bar cut short after two beats: round it takes as long
    assert np.allclose(bw.turn(2, 0), (start[6], 2 * BEAT)) and np.allclose(bw.turn(2, 18), (start[7] + BEAT / 2, 2 * BEAT))
    assert np.allclose(bw.turn(1, 30), (start[4] + BEAT / 2, 3.5 * BEAT))       # it lacks the place: to where the next begins


def test_the_first_bar_to_hear_a_place_in():
    bw = band()
    bass, piano = ring_of(bw, "Bass"), ring_of(bw, "Piano")
    assert bass.first_bar(0) == 0 and piano.first_bar(0) == 4 and piano.first_bar(5) == 4
    bass.bars[:3, 0] = 0
    assert bass.first_bar(0) == 3
    assert bass.first_bar(0, np.arange(8) < 2) == 0 and piano.first_bar(0, np.arange(8) < 2) is None
    assert piano.first_bar(0, np.arange(8) > 5) == 6


# --- drawing it, and the mouse -------------------------------------------------------------------


@pytest.fixture
def app():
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
def view(app):
    from hz441.gui.band_wheel_view import BandWheelView

    view = BandWheelView()
    view.resize(500, 526)
    view.set_legend(False)
    view.set_band(band(), "A song")
    return view


def spot(view, name, k, across=0.5):
    """The point in the middle of a place of a ring, `across` its width."""
    from hz441.gui.band_wheel_view import room
    from hz441.gui.portrait_view import _point

    cx, cy, radius = view._frame(view.width(), view.height())
    ri, ro = room(ring_of(view.band, name), radius)
    return _point(cx, cy, ri + across * (ro - ri), sum(view.band.edges(k)) / 2)


def colour(view, name, k, across=0.5):
    return view.grab().toImage().pixelColor(spot(view, name, k, across).toPoint())


def near(a, b):
    return max(abs(x - y) for x, y in zip(a.getRgb(), b.getRgb())) <= 3


def test_bright_where_the_notes_start(view):
    from hz441.gui.band_wheel_view import DARK
    from hz441.gui.part_colours import COLOURS, shade

    assert near(colour(view, "Bass", 0), COLOURS["bass"]) and near(colour(view, "Bass", 18), COLOURS["bass"])
    assert near(colour(view, "Bass", 6), shade("bass", DARK)) and near(colour(view, "Snare", 12), COLOURS["drums"])
    assert near(colour(view, "Piano", 36), COLOURS["piano"])


def test_every_bar_shows_when_a_part_comes_in(view):
    """Empty near the inside of its ring, where it does not play yet."""
    from hz441.gui.part_colours import COLOURS, GROUND

    before = view.grab().toImage()
    view.set_every(True)
    assert view.grab().toImage() != before
    assert near(colour(view, "Piano", 12, 0.2), GROUND) and near(colour(view, "Piano", 12, 0.8), COLOURS["piano"])


def test_the_bar_that_sounds_is_marked(view):
    """Its notes, not those of the average: bright once the hand has passed, fainter before."""
    ring = ring_of(view.band, "Bass")
    ring.bars[2] = 0
    ring.bars[2, [6, 40]] = 1
    before = [colour(view, "Bass", k) for k in (0, 6, 40)]
    view.set_playhead(float(view.band.wheel.times[9]))                  # beat 2 of bar 2
    now = [colour(view, "Bass", k) for k in (0, 6, 40)]
    assert now[0] == before[0]
    assert now[1].lightness() > now[2].lightness() > before[2].lightness() + 20 and before[1] == before[2]
    assert colour(view, "Bass", 6, 0.15) == before[1]                    # the average is seen round the mark
    view.set_playhead(float(view.band.wheel.times[11]) + 0.4 * BEAT)      # past both
    assert near(colour(view, "Bass", 40), now[1])
    view.set_playhead(None)
    assert [colour(view, "Bass", k) for k in (0, 6, 40)] == before


def test_of_every_bar_the_one_that_sounds_is_marked(view):
    view.set_every(True)
    before = view.grab().toImage()
    view.set_playhead(float(view.band.wheel.times[17]))                 # bar 4 of 0 … 7: just over the middle of the ring
    after = view.grab().toImage()
    at, other = spot(view, "Bass", 0, 4.5 / 8).toPoint(), spot(view, "Bass", 0, 1.5 / 8).toPoint()
    assert after.pixelColor(at) != before.pixelColor(at) and after.pixelColor(other) == before.pixelColor(other)


def test_what_a_place_says(view):
    from hz441.gui.band_wheel_view import describe_place, say_place

    assert [say_place(k) for k in (0, 6, 12, 16, 45)] == ["on beat 1", "half a beat after beat 1", "on beat 2", "1/3 of a beat after beat 2",
                                                         "3/4 of a beat after beat 4"]
    at = spot(view, "Bass", 18)
    said = view.text_under(at.x(), at.y(), 0).split("\n")
    assert said[0] == "Bass, half a beat after beat 2" and said[1].startswith("A note starts here, or just beside, in 100 % of the bars")
    assert said[2] == "Click to play bar 1 from here (0:01), once round"
    assert "It is hit here" in describe_place(view.band, ring_of(view.band, "Kick"), 0, 0)
    assert len(describe_place(view.band, ring_of(view.band, "Kick"), 0, None).split("\n")) == 2


def clicked(view, *where):
    """What a click there asks to hear."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    told = []
    view.beatClicked.connect(lambda *x: told.append(x))
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=spot(view, *where).toPoint())
    return told[0] if told else None


def test_a_click_plays_once_round(view):
    """In the first bar with a note there; or in the bar that sounds."""
    start = view.band.wheel.times
    assert np.allclose(clicked(view, "Bass", 18), (7, start[1] + BEAT / 2, 4 * BEAT))
    assert np.allclose(clicked(view, "Piano", 12), (7, start[17], 4 * BEAT))
    view.set_playhead(float(start[10]))
    assert np.allclose(clicked(view, "Piano", 12), (7, start[9], 4 * BEAT))


def test_a_click_in_every_bar_plays_that_one(view):
    view.set_every(True)
    start = view.band.wheel.times
    assert np.allclose(clicked(view, "Bass", 0, 5.5 / 8), (7, start[20], 4 * BEAT))
    assert clicked(view, "Piano", 0, 1.5 / 8) is None                    # it does not play there


def test_a_double_click_plays_on(view):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    told = []
    view.beatDoubleClicked.connect(lambda *x: told.append(x))
    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=spot(view, "Bass", 18).toPoint())
    assert np.allclose(told, [(7, view.band.wheel.times[1] + BEAT / 2)])


def test_nothing_under_the_mouse_outside_the_rings(view):
    cx, cy, radius = view._frame(view.width(), view.height())
    assert view.beat_under(cx, cy) is None and view.beat_under(cx, cy - 0.97 * radius) is None and view._span_under(cx, cy) is None
    view.set_band(None, message="Nothing")
    assert view.drawn is None and view.beat_under(cx, cy - 0.5 * radius) is None
    view.grab()


def legend(view):
    """The rows of its legend."""
    from unittest.mock import patch

    from hz441.gui import band_wheel_view as V

    with patch.object(V, "paint_rows") as rows:
        view.grab()
    return rows.call_args.args[1] if rows.called else None


def test_the_legend(view):
    """Everybody once, from the rim in, with their colours; and how to read it, for the average and for every bar."""
    from hz441.gui.part_colours import COLOURS

    assert legend(view) is None
    view.set_legend(True)
    rows = legend(view)
    named = [text for patch, text in rows if patch is not None]
    assert named == ["Piano: plays in 50 % of the song", "Organ: plays in 100 % of the song", "Bass: plays in 100 % of the song",
                     "Drums: cymbals, snare, kick; play in 100 %"]
    assert [patch for patch, _ in rows][:4] == [COLOURS[name] for name in ("piano", "organ", "bass", "drums")]
    said = " ".join(text for patch, text in rows if patch is None)
    assert "Once round: 4 beats" in said and "At twelve o'clock: the bar's first beat (100 % sure)" in said and "The average" in said
    view.set_every(True)
    said = " ".join(text for _, text in legend(view))
    assert "every bar" in said and "The average" not in said


def test_small_and_saved(view, tmp_path):
    """A thumbnail has no numbers; a saved image has everything but the hand."""
    from PySide6.QtGui import QColor, QImage, QPainter

    from hz441.gui.band_wheel_view import paint_band_wheel
    from hz441.gui.part_colours import COLOURS

    image = QImage(120, 120, QImage.Format.Format_ARGB32)
    image.fill(QColor("#121216"))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint_band_wheel(p, view.band, 60, 60, 58)
    p.end()
    bass = ring_of(view.band, "Bass")
    assert near(image.pixelColor(60, round(60 - 58 * (bass.inner + bass.outer) / 2)), COLOURS["bass"])
    view.save(str(tmp_path / "w.png"), size=400)
    view.set_playhead(3.0)
    view.save(str(tmp_path / "again.png"), size=400)
    view.save(str(tmp_path / "w.svg"), size=400)
    assert QImage(str(tmp_path / "w.png")) == QImage(str(tmp_path / "again.png")) and "<path" in (tmp_path / "w.svg").read_text()


# --- the picture in the panels -------------------------------------------------------------------


def test_the_options(app):
    from hz441.gui.picture_options import BandOptions

    group, told = BandOptions(), []
    group.changed.connect(lambda: told.append("changed"))
    group.largeChanged.connect(lambda: told.append("large"))
    assert not group.every()
    pick(group.rings, "every")
    assert group.every() and told == ["large"]                          # small, there is only the average bar


@pytest.fixture
def state(app, project, monkeypatch, tmp_path):
    from hz441.gui.state import AppState

    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.shutdown()


@pytest.fixture
def song(state):
    """A song of the test library, not separated yet."""
    return ids_by_label(state.project, state.embedding)["mixed"]


def separate(state, tid):
    """Its four parts, all of them loud all the time."""
    x = load_audio(state.project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
    save_parts(state.project.parts, tid, np.stack([x / 4] * 4), x)
    state.partsChanged.emit()


def read(state, tid):
    """The hits of its drums and the starts of its notes: the kick on every beat, a bass half a beat later."""
    n = len(state.embedding.times[state.embedding.rows(tid)])
    hits, starts = np.zeros((n, 3, PLACES), np.float32), {part: np.zeros((n, PLACES), np.uint8) for part in ("bass", "rest", "voice")}
    hits[:, 0, 0], starts["bass"][:, 6] = 9, 90
    state.project.parts.save_notes(tid, state.project.cfg.key, {HITS: hits} | {f"{part}_{STARTS}": v for part, v in starts.items()})
    state.partNotesRead.emit()


def test_the_data_and_why_there_is_none(state, song):
    from hz441.gui import picture_data as PD

    data = PD.PictureData(state)
    assert data.band_wheel(song) is None and data.why_no_band(song) == PD.NOT_SEPARATED
    separate(state, song)
    assert data.band_wheel(song) is None and data.why_no_band(song) == PD.PARTS_NOT_READ
    read(state, song)
    bw = data.band_wheel(song)
    assert [ring.name for ring in bw.rings] == ["Kick", "Snare", "Cymbals", "Bass", "The rest", "Voice"] and bw.track_id == song
    assert bw.wheel is data.wheel(song) and np.allclose(ring_of(bw, "Bass").average.reshape(-1, PLACES), np.eye(PLACES)[6])
    turned = data.band_wheel(song, 3, 1)
    assert turned.places == 36 and turned.wheel is data.wheel(song, 3, 1)
    levels = state.project.parts.levels(song)
    levels[:4] = 0
    np.save(state.project.parts.path(song) / "levels.npy", levels)
    assert data.band_wheel(song) is None and data.why_no_band(song) == PD.TOO_LITTLE
    assert data.band_wheel(-1) is None and data.why_no_band(-1) == PD.NO_SONG
    state.embedding.percussive, kept = None, state.embedding.percussive
    try:
        without = PD.PictureData(state)
        assert without.band_wheel(song) is None and without.why_no_band(song) == PD.NO_PERCUSSION
    finally:
        state.embedding.percussive = kept


@pytest.fixture
def picture(state):
    from hz441.gui.picture_data import PictureData
    from hz441.gui.picture_options import BandOptions, FoldOptions
    from hz441.gui.pictures import BandWheelPicture

    return BandWheelPicture(PictureData(state), FoldOptions(), BandOptions())


def test_the_picture_follows_the_song(state, song, picture):
    """It is drawn when the song is separated and read, and again with other options; a view it was told to forget is left alone."""
    from hz441.gui import picture_data as PD

    view, told = picture.view(), []
    picture.changed.connect(lambda: told.append(True))
    picture.put(view, song)
    assert view.drawn is None and view.message == PD.NOT_SEPARATED
    separate(state, song)
    assert view.message == PD.PARTS_NOT_READ
    read(state, song)
    assert view.drawn.track_id == song and view.title == state.label(song) and len(told) == 2
    pick(picture.fold.group_box, 5)
    assert view.drawn.wheel.group == 5 and len(told) == 3
    pick(picture.options.rings, "every")
    assert view.every and len(told) == 3
    left = view.drawn
    picture.forget(view)
    pick(picture.fold.group_box, 3)
    assert view.drawn is left
    make, paint = picture.thumbnail()
    assert make(song).wheel.group == 3 and make(-1) is None and callable(paint)


def test_its_key(state, song, picture):
    """Who is there, and what may be compared between songs: the places and the colours, not the brightness."""
    from hz441.gui.part_colours import COLOURS

    separate(state, song)
    read(state, song)
    assert picture.key().patches == () and not any("read by" in text or "drums" in text for text in picture.key().notes)
    picture.put(picture.view(), song)
    key = picture.key()
    assert key.patches == tuple((name, COLOURS[part]) for name, part in (("Voice", "voice"), ("The rest", "rest"), ("Bass", "bass"),
                                                                        ("Drums", "drums")))
    assert any("place in the bar" in text for text in key.same) and any("brightness" in text for text in key.own)
    assert "The drums inside: kick, snare, cymbals" in key.notes
    assert "The average bar" in key.notes and "Once round: as suits each rhythm" in key.notes and any("once round" in x for x in key.own)
    pick(picture.fold.group_box, 8)
    pick(picture.options.rings, "every")
    key = picture.key()
    assert "The average bar" not in key.notes and "Once round: 8 beats" in key.notes and "once round: 8 beats" in key.same
    assert any("its first beat at the top" in text for text in key.same)
    picture.fold.turn_box.setValue(1)
    assert not any("its first beat at the top" in text for text in picture.key().same)


def test_in_the_portraits_and_the_herbarium(app, state, song, tmp_path):
    """*Wheel of*: the mix or the band, large and small, with the options of each."""
    import shiboken6

    from hz441.gui.band_wheel_view import paint_band_wheel
    from hz441.gui.portraits_panel import PortraitsPanel
    from hz441.gui.rhythm_view import paint_signature

    separate(state, song)
    read(state, song)
    panel = PortraitsPanel(state)
    try:
        panel.resize(700, 800)
        panel.show()
        state.set_focus(song)
        rings, colour, group = panel.options.band.rings, panel.options.wheel.colour, panel.options.fold.group_box
        assert not panel.choice.wheel_of.isVisible() and not rings.isVisible()
        pick(panel.choice.view, "wheel")
        assert panel.stack.currentWidget() is panel.views["wheel"] and panel.choice.wheel_of.isVisible()
        assert colour.isVisible() and not rings.isVisible()
        pick(panel.choice.wheel_of, "band")
        view = panel.views["band"]
        assert panel.stack.currentWidget() is view and view.drawn.track_id == song
        assert rings.isVisible() and group.isVisible() and panel.image.legend.isVisible() and not colour.isVisible()
        pick(group, 3)
        assert view.drawn.wheel.group == 3 and panel.options.fold.turn_box.maximum() == 2
        state.set_current_track(song, 5.0)
        assert view.playhead == 5.0
        pick(panel.choice.view, "herbarium")
        pick(panel.choice.drawn, "grooves")
        grid = panel.herbarium.grid
        assert panel.choice.wheel_of.isVisible() and not rings.isVisible() and grid.paint is paint_band_wheel
        until = time.monotonic() + 20
        while not grid.done() and time.monotonic() < until:
            app.processEvents()
        assert {tid for tid, pix in grid.cache.items() if pix is not None} == {song}
        pick(panel.choice.wheel_of, "wheel")
        assert grid.paint is paint_signature
    finally:
        panel.close()
        shiboken6.delete(panel)


def test_side_by_side(state, song):
    """One of the pictures to choose from, with its options in the form."""
    import shiboken6

    from hz441.gui.side_by_side import SideBySidePanel

    separate(state, song)
    read(state, song)
    state.set_shown([song, next(int(t) for t in state.embedding.track_ids if t != song)])
    panel = SideBySidePanel(state)
    try:
        panel.resize(900, 700)
        panel.show()
        panel.options.pictures.choose(["band"])
        panel.views.fill_now()
        one, other = (panel.views.views[tid, "band"] for tid in state.shown[:2])
        assert one.drawn.track_id == song and other.drawn is None and other.message.startswith("This song has not been separated")
        assert panel.heads["band"].view.key.patches
        panel._open("band")
        assert panel.how.band.rings.isVisible() and panel.how.fold.group_box.isVisible() and not panel.how.wheel.colour.isVisible()
        panel.form.close()
    finally:
        panel.close()
        shiboken6.delete(panel)
