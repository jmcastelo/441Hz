"""The river of the band, small (M50, step 4): its shape for any size (`river.RiverShape`), what the picture is given, the view, and the
picture (`river_view`). Each alone, then in the panel. The river itself, and in Timelines: `test_parts.py`."""

import os
import time

import numpy as np
import pytest

from helpers import ids_by_label, pick
from test_parts import SAMPLE_RATE, PartsStore, load_audio, save_with_instruments

NAMES = ["drums", "saxophone", "trumpet"]


def _widths():
    """120 beats of a saxophone, then 120 of a trumpet, over quiet drums."""
    width = np.zeros((240, 3))
    width[:, 0], width[:120, 1], width[120:, 2] = 0.1, 1.0, 0.9
    return width


def _shape(shares=False):
    """In 120 s."""
    from hz441.gui.river import RiverShape

    return RiverShape(np.arange(240) / 2, _widths(), NAMES, 120.0, shares)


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
    """The songs of the test library, none of them separated."""
    from hz441.gui.state import AppState

    monkeypatch.setattr(project, "parts", PartsStore(tmp_path / "parts"))
    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.chords.shutdown()


@pytest.fixture
def ids(state):
    return ids_by_label(state.project, state.embedding)


@pytest.fixture
def separate(state, ids):
    """Separate a song into these instruments, beside the four parts."""
    def separate(label, *names):
        tid = ids[label]
        save_with_instruments(state.project.parts, tid, load_audio(state.project.tracks()[tid].path, SAMPLE_RATE, stereo=True), names)
        return tid

    return separate


@pytest.fixture
def picture(state):
    """The picture, and its options."""
    from hz441.gui.picture_data import PictureData
    from hz441.gui.picture_options import RiverOptions
    from hz441.gui.river_view import RiverPicture

    options = RiverOptions("side")
    return RiverPicture(PictureData(state), options), options


@pytest.fixture
def view(app):
    """Of the saxophone and the trumpet, in a window of 308 × 260."""
    from hz441.gui.shape_view import ShapeView

    view = ShapeView()
    view.resize(308, 260)
    view.set_shape(_shape(), 7, "Two solos")
    view.show()
    app.processEvents()
    yield view
    view.close()


def _wait(app, done, seconds=20.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until and not done():
        app.processEvents()
        time.sleep(0.002)
    assert done()


# --- the shape -----------------------------------------------------------------------------------


def test_laid_out_for_a_size(app):
    """Within its rectangle, the foot below; a name on its stream."""
    laid = _shape().lay_out(2.5, 10.0, -200.0, 230.0, 0.0, 120.0)
    streams = {name: shape.boundingRect() for name, shape in laid.streams}
    assert list(streams) == NAMES
    for box in streams.values():
        assert box.left() == 10 and 310 <= box.right() < 312 and 30 <= box.top() < box.bottom() <= 230
    assert streams["drums"].center().y() > streams["saxophone"].center().y()
    assert [name for name, _x, _y in laid.names] == NAMES
    (_, x, y), (_, x2, _y2) = laid.names[1:]
    assert 10 < x < 160 < x2 < 310 and streams["saxophone"].top() < y < streams["saxophone"].bottom()
    assert _shape().lay_out(2.5, 10.0, -200.0, 230.0, 50.0, 50.0).streams == []


def _named(widths, seconds=120.0, scale=10.0, tall=200.0):
    """Where the names of two made-up streams are written: {name: [(x, y)]}"""
    from hz441.gui.river import RiverShape

    laid = RiverShape(np.arange(len(widths)) * seconds / len(widths), widths, ["drums", "saxophone"], seconds).lay_out(scale, 0.0, -tall, tall, 0.0, seconds)
    out = {name: [] for name, _ in laid.streams}
    for name, x, y in laid.names:
        out[name].append((x, y))
    return out


def test_a_stream_that_is_no_wider_than_a_hair_is_left_out(app):
    widths = np.ones((240, 2))
    widths[:, 1] = 0
    assert list(_named(widths)) == ["drums"]


def test_a_name_where_its_stream_has_room_for_it(app):
    """The saxophone plays loud only from 60 to 100 s; elsewhere it is thinner than its name is tall."""
    widths = np.ones((240, 2))
    widths[:, 1] = 0.02
    widths[120:200, 1] = 1.0
    names = _named(widths)
    assert names["saxophone"] and all(600 < x < 1000 for x, _ in names["saxophone"])
    widths[120:200, 1] = 0.02
    assert not _named(widths)["saxophone"]


def test_a_long_river_says_its_names_again(app):
    from hz441.gui.river import NAME_EVERY

    for name, at in _named(np.ones((240, 2)), scale=20.0).items():
        x = [x for x, _ in at]
        assert 3 <= len(x) <= 2400 / NAME_EVERY + 1 and np.diff(x).min() >= NAME_EVERY / 2, name


def test_a_name_lies_within_the_picture(app):
    """Also where there is room only at the very edge."""
    from hz441.gui.river import label
    from PySide6.QtGui import QFontMetricsF

    widths = np.ones((240, 2))
    widths[:, 1] = 0.02
    widths[:60, 1] = 1.0
    half = QFontMetricsF(_shape().font).horizontalAdvance(label("saxophone")) / 2
    assert all(x > half for x, _ in _named(widths)["saxophone"])


def test_the_names_lie_in_the_middle_of_their_streams(app):
    """Two streams as wide as each other: a quarter and three quarters of the way up."""
    names = _named(np.ones((240, 2)))
    y = {name: at[0][1] for name, at in names.items()}
    assert abs(y["drums"] - y["saxophone"]) == pytest.approx(100, abs=8) and y["drums"] > y["saxophone"]


def test_a_part_of_a_river_is_the_river_of_that_part(app):
    """Also once the whole has been drawn, with its edges softened."""
    whole = _shape()
    whole.lay_out(2.5, 0.0, -200.0, 200.0, 0.0, 120.0)
    whole._keep(slice(80, 160), None)
    np.testing.assert_allclose(whole._soft[1], _widths()[80:160])
    assert whole.full == _shape().full


def test_as_loud_or_as_shares(app):
    """The trumpet's half is thinner, but its share fills the height as the saxophone's does."""
    at = np.array([30.0, 90.0])
    loud, shares = (np.ptp(_shape(s).banks(at, 0.4), axis=0) for s in (False, True))
    assert loud[0] == pytest.approx(1) and loud[1] == pytest.approx(1.0 / 1.1, abs=0.01) and shares == pytest.approx([1, 1])


def test_who_is_seen():
    """From the top down, and not one of whom there is hardly anything."""
    from hz441.gui.river import seen

    assert seen(NAMES, _widths()) == ["trumpet", "saxophone", "drums"]
    assert seen(NAMES, _widths() * [0.02, 1, 1]) == ["trumpet", "saxophone"] and seen(NAMES, np.full((9, 3), np.nan)) == []


# --- what it is given ----------------------------------------------------------------------------


def test_the_river_of_a_song(state, ids, separate):
    from hz441.gui.picture_data import NO_SONG, NOT_SEPARATED, PictureData

    data = PictureData(state)
    assert data.river(ids["mixed"]) is None and data.why_no_river(ids["mixed"]) == NOT_SEPARATED
    assert data.river(-1) is None and data.why_no_river(-1) == NO_SONG
    tid = separate("mixed", "saxophone", "piano")
    river, rows = data.river(tid), state.embedding.rows(tid)
    assert river.streams == ["drums", "bass", "left", "piano", "saxophone", "voice"] and not river.shares
    assert river.width.shape == (rows.stop - rows.start, 6) and np.allclose(river.edges[:-1], state.embedding.times[rows])
    assert data.river(tid, shares=True).shares


def test_a_damaged_song_has_none(state, separate, monkeypatch):
    from hz441.gui.picture_data import PictureData

    tid = separate("mixed", "piano")

    def broken(_tid):
        raise OSError("gone")

    monkeypatch.setattr(state.project.parts, "levels", broken)
    assert PictureData(state).river(tid) is None


# --- the view ------------------------------------------------------------------------------------


def _at(view, seconds, height):
    """The point of the view at a moment and a height (0–1)."""
    from PySide6.QtCore import QPointF

    place = view._place(view.width(), view.height())
    return QPointF(place.left() + seconds / 120 * place.width(), place.bottom() - height * place.height())


def test_the_river_in_its_place(app, view):
    """It fills the view under its title, with everybody in their colour from left to right."""
    from hz441.gui.part_colours import COLOURS, GROUND

    place = view._place(308, 260)
    assert (place.left(), place.right(), place.bottom()) == (4, 304, 256) and place.top() == view.headroom() + 4 > 4
    seen = view.grab().toImage()

    def colour(seconds, height):
        return seen.pixelColor(_at(view, seconds, height).toPoint()).name()

    assert colour(10, 0.5) == colour(50, 0.7) == COLOURS["saxophone"].name() and colour(110, 0.3) == COLOURS["trumpet"].name()
    assert colour(30, 0.03) == COLOURS["drums"].name() and colour(110, 0.99) == GROUND.name() == seen.pixelColor(2, 150).name()
    view.set_titled(False)
    assert view._place(308, 260).top() == 4


def test_a_click_plays_that_moment(app, view):
    """Also beside the river, over or under it; not beyond its ends."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    played = []
    view.beatClicked.connect(lambda *a: played.append(a))
    view.beatDoubleClicked.connect(lambda *a: played.append(a))
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_at(view, 30.2, 0.5).toPoint())
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_at(view, 100.2, 0.99).toPoint())
    assert played == [(7, 30.0, 0.5), (7, 100.0, 0.5)]
    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=_at(view, 60.2, 0.5).toPoint())
    assert played[-1] == (7, 60.0)
    played.clear()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(1, 150))
    assert not played


def test_who_is_under_the_mouse(view):
    def said(seconds, height):
        at = _at(view, seconds, height)
        return view.text_under(at.x(), at.y(), view.beat_under(at.x(), at.y()))

    assert said(30.2, 0.5) == "0:30\nSaxophone, 0 dB, 91 % of the band" and said(30.2, 0.03).startswith("0:30\nDrums, −20 dB")
    assert said(100.2, 0.5).startswith("1:40\nTrumpet, −1 dB") and said(100.2, 0.99) == "1:40"
    assert view.beat_under(1, 100) is None


def test_the_playhead(app, view, monkeypatch):
    """A line across the height, at its moment; the river is not laid out again for it."""
    from hz441.gui.river import RiverShape

    laid, real = [], RiverShape.lay_out
    monkeypatch.setattr(RiverShape, "lay_out", lambda self, *a: laid.append(a) or real(self, *a))
    bare = view.grab().toImage()
    view.set_playhead(90.0)
    seen = view.grab().toImage()

    def lit(seconds, height):
        at = _at(view, seconds, height).toPoint()
        return any(seen.pixelColor(at.x() + dx, at.y()) != bare.pixelColor(at.x() + dx, at.y()) for dx in (-1, 0, 1))

    assert lit(90, 0.99) and lit(90, 0.02) and lit(90, 0.5) and not lit(80, 0.5) and not lit(100, 0.5) and not laid
    view.set_shape(None, message="No song")
    view.grab()                                             # nothing to be at


def test_another_river_or_none(view):
    """What was drawn does not stay."""
    from hz441.gui.part_colours import COLOURS, GROUND

    view.grab()
    view.set_shape(_shape(shares=True), 8, "The same, as shares")
    top = _at(view, 110, 0.985).toPoint()                   # where the trumpet is only in shares
    assert view.grab().toImage().pixelColor(top).name() == COLOURS["trumpet"].name()
    view.set_shape(None, message="Why there is none")
    assert view.grab().toImage().pixelColor(top).name() == GROUND.name()
    assert view.drawn is None and view.beat_under(150, 150) is None and view.message == "Why there is none"


def test_a_river_in_a_file(view, tmp_path):
    """A drawing keeps its streams as shapes."""
    from PySide6.QtGui import QImage

    from hz441.gui.part_colours import COLOURS

    view.save(str(tmp_path / "a.png"), 600)
    view.save(str(tmp_path / "a.svg"), 400)
    svg = (tmp_path / "a.svg").read_text()
    assert QImage(str(tmp_path / "a.png")).width() == 600 and "<image" not in svg and COLOURS["saxophone"].name() in svg
    assert "Saxophone" in svg and "Drums" in svg                    # with their names


# --- the picture ---------------------------------------------------------------------------------


def test_two_bands(state, ids, separate, picture):
    """Each in a view of its own, and a legend with everybody in either, from the top of the river down."""
    river, _options = picture
    one, two = separate("mixed", "saxophone", "piano"), separate("high", "organ")
    views = [river.view() for _ in range(3)]
    assert not river.key().patches
    for view, tid in zip(views, (one, two, ids["low"])):
        river.put(view, tid)
    assert [(v.track_id, v.title) for v in views[:2]] == [(tid, state.label(tid)) for tid in (one, two)]
    assert views[2].drawn is None and "not been separated" in views[2].message
    names = [name for name, _ in river.key().patches]
    assert names == ["Voice", "Saxophone", "Piano", "Organ", "What is left", "Bass", "Drums"]
    river.forget(views[0])
    assert [name for name, _ in river.key().patches] == ["Voice", "Organ", "What is left", "Bass", "Drums"]


def test_loudness_or_shares(app, separate, picture):
    """Drawn again, and what may be compared from song to song is another thing."""
    river, options = picture
    view, told = river.view(), []
    river.changed.connect(lambda: told.append(True))
    river.put(view, separate("mixed", "piano"))
    assert not view.drawn.shares and "loudest moment" in river.key().own[0] and len(river.key().same) == 2
    pick(options.measure, "shares")
    assert told and view.drawn.shares and options.shares()
    assert "share" in river.key().same[-1] and "share" in river.key().notes[0] and len(river.key().own) == 1


def test_a_song_separated_meanwhile(state, ids, separate, picture):
    river, _options = picture
    view = river.view()
    river.put(view, ids["mixed"])
    assert view.drawn is None
    separate("mixed", "piano")
    state.partsChanged.emit()
    assert "piano" in view.drawn.streams


# --- in the panel --------------------------------------------------------------------------------


def test_rivers_side_by_side(app, state, separate):
    from hz441.gui.side_by_side import SideBySidePanel

    songs = [separate("mixed", "saxophone"), separate("high", "piano")]
    panel = SideBySidePanel(state)
    try:
        assert {"river", "talk"} <= set(panel.pictures)
        panel.options.pictures.choose(["river"])
        state.set_shown(songs)
        panel.resize(900, 600)
        panel.show()
        _wait(app, panel.views.full)
        assert ["saxophone" in panel.views.views[tid, "river"].drawn.streams for tid in songs] == [True, False]
        assert ("Piano" in {name for name, _ in panel.heads["river"].view.key.patches})
        pick(panel.how.river.measure, "shares")
        _wait(app, panel.views.full)
        assert all(panel.views.views[tid, "river"].drawn.shares for tid in songs)
        panel.views.set_playhead(songs[0], 5.0)
        assert [panel.views.views[tid, "river"].playhead for tid in songs] == [5.0, None]
    finally:
        panel.form.close()
        panel.close()
