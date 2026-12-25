"""A song against itself, small (M50, step 3): what a square of points shows and says (`song_squares`), what the pictures are given
(`PictureData`), the view that draws it (`matrix_view`), and the three pictures (`matrix_pictures`). Each alone, then in the panel."""

import os
import time

import numpy as np
import pytest

from hz441.analysis import comes_back as CB
from hz441.analysis.lead import Lead

from helpers import ids_by_label, pick
from test_comes_back import beats_of, read, separated, theme_returns, theme_solo_theme
from test_parts import PartsStore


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
    monkeypatch.setattr(CB, "LEAST", 32)                    # (they have 48 beats)
    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.chords.shutdown()


@pytest.fixture
def ids(state):
    return ids_by_label(state.project, state.embedding)


@pytest.fixture
def data(state):
    from hz441.gui.picture_data import PictureData

    return PictureData(state)


@pytest.fixture
def short(monkeypatch):
    """Recurrence plots of short songs, too."""
    import hz441.analysis.recurrence as R

    monkeypatch.setattr(R, "MIN_BEATS", 16)


@pytest.fixture
def pictures(data):
    """(their options, the pictures)."""
    from hz441.gui.matrix_pictures import every_picture
    from hz441.gui.picture_options import EveryOption

    options = EveryOption("side", scale="space")
    return options, every_picture(data, options)


def _wait(app, done, seconds=20.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until and not done():
        app.processEvents()
        time.sleep(0.002)
    assert done()


def _separate(state, label, names=("saxophone", "piano")):
    """A song of the library separated into these, and its notes read."""
    tid, times, _ = separated(state.project, state.project.parts, label, names)
    read(state.project.parts, state.project, tid, len(times), names)
    return tid


def _led_by(*names, beats=128):
    """These lead one after the other, each as long."""
    lines = np.full((len(names), beats), 60.0)
    return Lead(names, np.arange(beats) * len(names) // beats, lines, np.full(lines.shape, -10.0))


def _rgb(colour):
    return np.array(colour.getRgb()[:3])


# --- the squares: what they show -----------------------------------------------------------------


@pytest.mark.parametrize("bins", [7, 24, 60, 200])
def test_every_beat_is_in_its_point(bins):
    """In the one that has its middle, and in one only; a point between two middles has the beat that goes on in its own middle."""
    from hz441.gui.song_squares import Beats

    cuts = np.sort(np.random.default_rng(1).uniform(0.5, 60, 100))      # (nothing before the first beat)
    beats = Beats(cuts[:-1], cuts[1:], float(cuts[-1]))
    first = beats.points(bins)
    width, middles = beats.duration / bins, (beats.times + beats.ends) / 2
    assert len(first) == bins and (np.diff(first) >= 0).all() and first[0] == 0
    for k, b in enumerate(first):
        inside = np.flatnonzero((middles >= k * width) & (middles < (k + 1) * width))
        assert b == (inside[0] if len(inside) else beats.at((k + 0.5) * width))


def test_the_points_of_a_square():
    """As many as asked for, on an even grid of time: a long beat takes more of them. None finer than a quarter of a second."""
    from hz441.gui.song_squares import Beats, SimilaritySquare

    times = np.array([0.0, 1.0, 2.0, 6.0])                  # the third takes 4 s of the 8
    x = np.eye(4)
    square = SimilaritySquare(Beats(times, np.array([1.0, 2.0, 6.0, 8.0]), 8.0), x)
    assert square.image(1000).shape == (32, 32, 3) and square.image(16).shape == (16, 16, 3) and square.image(16).dtype == np.uint8
    image = square.image(16)
    same = (image == image[0, 0]).all(axis=-1)              # as alike as a beat is to itself
    assert same[2 * 2:2 * 6, 2 * 2:2 * 6].all() and same[:2, :2].all() and same.sum() == 4 + 4 + 64 + 16
    assert square.image(1).shape == (1, 1, 3)


def test_alike_moments_are_bright():
    from hz441.gui.song_squares import LEVELS, SimilaritySquare
    from hz441.gui.tapestry_view import inferno_rgb

    x = np.repeat([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], 8, axis=0)
    square = SimilaritySquare(beats_of(24), x)
    image = square.image(3).astype(int)
    assert np.array_equal(image[0, 0], image[0, 2]) and image[0, 0].sum() > 2 * image[0, 1].sum()
    middle = (0.0 - LEVELS[0]) / (LEVELS[1] - LEVELS[0])    # a point with as much alike as unlike in it
    half = SimilaritySquare(beats_of(16), x[:16]).image(1)[0, 0]
    assert np.abs(half - 255 * inferno_rgb(np.array([middle]))[0]).max() <= 1
    assert square.says(1, 17) == "Alike: 1.00" and square.says(1, 9) == "Alike: −1.00"


def test_how_bright_does_not_depend_on_the_length():
    """The share of the pairs that recur, not how many: a song twice as long, drawn as small, is as bright."""
    from hz441.analysis.recurrence import pairs
    from hz441.gui.song_squares import RecurrenceSquare

    r = np.random.default_rng(0).random((400, 400)) < 0.05
    one, two = (RecurrenceSquare(beats_of(n), pairs(r[:n, :n])).image(10) for n in (200, 400))
    assert one.shape == two.shape == (10, 10, 3) and abs(one.mean() - two.mean()) < 0.05 * two.mean()


def test_colours_of_a_recurrence_plot():
    """Each point in the colour of the moment across; the held ones grey, and under the others; nothing elsewhere."""
    from hz441.gui.form_strip import form_rgba
    from hz441.gui.part_colours import GROUND
    from hz441.gui.song_squares import HELD, PLAIN, RecurrenceSquare, part_colours

    labels = np.full(40, -1)
    labels[:20] = 1
    beats = beats_of(40)
    square = RecurrenceSquare(beats, np.array([[4], [24]]), part_colours(labels), np.array([[9, 4], [13, 24]]))
    image = square.image(80)                                # two points for a beat
    part = np.round(255 * form_rgba(np.array([1]))[0, :3])
    assert np.array_equal(image[8, 48], part) and np.array_equal(image[48, 8], np.round(255 * PLAIN))
    assert np.array_equal(image[18, 26], np.round(255 * HELD)) and np.array_equal(image[26, 18], image[18, 26])
    assert (image != _rgb(GROUND)).any(axis=-1).sum() == 4 * 4
    plain = RecurrenceSquare(beats, np.array([[4], [24]])).image(80)
    assert np.array_equal(plain[8, 48], np.round(255 * PLAIN)) and np.array_equal(plain, plain.transpose(1, 0, 2))


def test_half_the_pairs_give_all_the_colour():
    from hz441.gui.song_squares import FULL, brightness

    v = brightness(np.array([0.0, 0.01, 0.1, FULL, 1.0]))
    assert v[0] == 0 and v[1] > 0.05 and 0.2 < v[2] < 0.6 and v[3] == v[4] == 1 and (np.diff(v[:4]) > 0).all()


def test_colour_of_a_point():
    """All of the colour from the limit up, less below, none far from it or where there is nothing."""
    from hz441.gui.song_squares import strength

    v = strength(np.array([1.0, 0.7, 0.5, 0.2, -0.5, np.nan]), 0.7)
    assert v[0] == v[1] == 1 and 0.2 < v[2] < 0.7 and not v[3:].any()
    assert strength(np.array(0.5), CB.DRUMS_ALIKE) == 1


def test_mixture_of_several_parts():
    from hz441.gui.part_colours import GROUND
    from hz441.gui.song_squares import QUIET, returns_image

    red, blue, ground = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), _rgb(GROUND)
    #               both, red alone, red (blue rests), neither, nobody plays
    a = np.array([[1.0, 1.0, 1.0, 0.0, np.nan]])
    b = np.array([[1.0, 0.0, np.nan, 0.0, np.nan]])
    one = returns_image([(a, red, 0.7)])[0]
    assert one[0].tolist() == [255, 0, 0] and np.array_equal(one[3], ground)
    assert np.array_equal(one[4], np.round(ground * QUIET))
    two = returns_image([(a, red, 0.7), (b, blue, 0.7)])[0].astype(int)
    assert two[0].tolist() == [128, 0, 128] and two[2].tolist() == [255, 0, 0]
    assert 128 < two[1][0] < 255 and two[1][2] < 20             # red, but darker: the blue one plays something else


def test_the_tune_has_the_colour_of_who_leads():
    """At the moment across: the theme that the piano takes up is the saxophone's on one side, the piano's on the other."""
    from hz441.gui.part_colours import COLOURS
    from hz441.gui.song_squares import ReturnsSquare

    found = CB.returns(CB.pitch_classes(theme_solo_theme()), np.ones(128, bool))
    square = ReturnsSquare(beats_of(128), {CB.TUNE: found}, _led_by("saxophone", "piano"))
    image = square.image(256)                               # two points for a beat
    assert np.array_equal(image[20, 212], _rgb(COLOURS["saxophone"])) and np.array_equal(image[212, 20], _rgb(COLOURS["piano"]))
    assert square.players() == {"saxophone", "piano"}
    beside = ReturnsSquare(beats_of(128), {CB.TUNE: found, "bass": found}, _led_by("saxophone", "drums"))
    assert beside.players() == {"saxophone", "bass"} and ReturnsSquare(beats_of(128), {"drums": found}).players() == {"drums"}


# --- what they say -------------------------------------------------------------------------------


def test_the_nearest_pair():
    from hz441.gui.song_squares import RecurrenceSquare

    square = RecurrenceSquare(beats_of(200), np.array([[20, 23], [130, 130]]))
    assert square.says(20, 130) == square.says(130, 21) == "The sound of 0:10 comes back at 1:05"
    assert square.says(22, 130) == "The sound of 0:11 comes back at 1:05" and square.says(18, 130) == ""
    assert square.says(18, 130, reach=2) and RecurrenceSquare(beats_of(9), np.zeros((2, 0), np.int32)).says(1, 5) == ""


def test_the_passages_that_are_the_same():
    from hz441.gui.song_squares import ReturnsSquare

    square = ReturnsSquare(beats_of(128), theme_returns())
    assert square.repeats(10, 106) == square.repeats(106, 10) == (["piano"], 10, 106)
    assert square.repeats(10, 10) is None and square.repeats(40, 80) is None
    assert square.repeats(10, 109) is None and square.repeats(10, 109, reach=2)[0] == ["piano"]
    assert square.says(10, 106) == "Piano: 8 beats at 0:05 come back at 0:53" and square.says(40, 80) == ""


def test_who_plays_the_tune_there_and_there():
    from hz441.gui.song_squares import ReturnsSquare

    found = theme_returns()["piano"]
    said = [ReturnsSquare(beats_of(128), {CB.TUNE: found}, _led_by(*names)).says(10, 106) for names in (("voice",), ("saxophone", "piano"))]
    assert said == ["Tune (voice): 8 beats at 0:05 come back at 0:53", "Tune (saxophone, then piano): 8 beats at 0:05 come back at 0:53"]
    both = ReturnsSquare(beats_of(128), {CB.TUNE: found, "piano": found}, _led_by("piano"))
    assert both.says(10, 106).startswith("Tune (piano), piano: 8 beats")


# --- what the pictures are given -----------------------------------------------------------------


def test_squares_of_a_song(state, data, ids, short):
    from hz441.gui.form_strip import form_rgba
    from hz441.gui.song_squares import PLAIN

    tid, emb = ids["mixed"], state.embedding
    alike, plain, coloured = data.similarity(tid), data.recurrence(tid), data.recurrence(tid, coloured=True)
    assert np.array_equal(alike.x, emb.coords[emb.rows(tid)]) and alike.beats.duration == pytest.approx(24, abs=0.5)
    assert plain.pairs is coloured.pairs and plain.pairs.size and (plain.colours == PLAIN).all()
    parts = data.parts_of(tid)
    assert np.allclose(coloured.colours[parts >= 0], form_rgba(parts[parts >= 0])[:, :3])


def test_a_song_too_short_to_come_back(data, ids):
    assert data.recurrence(ids["mixed"]) is None and data.similarity(ids["mixed"]) is not None


def test_the_last_squares_are_kept(state, data, ids, monkeypatch):
    """So many of them, those not asked for the longest going first; none of another space."""
    from hz441.gui import picture_data

    monkeypatch.setattr(picture_data, "KEPT", 2)
    one, two, three = list(ids.values())[:3]
    first, second = data.similarity(one), data.similarity(two)
    assert data.similarity(one) is first
    data.similarity(three)                                  # the second has waited longer
    assert data.similarity(one) is first and data.similarity(two) is not second
    data.scales()
    assert len(data._made) == 1                             # they are not kept twice
    third = data.similarity(two)
    state.embedding = state.project.load_embedding("all")
    assert data.similarity(one) is not first and data.similarity(two) is not third


def test_returns_of_a_song(state, data):
    from hz441.gui.picture_data import EVERY

    tid = _separate(state, "mixed")
    tune, every, piano = data.returns(tid), data.returns(tid, EVERY), data.returns(tid, "piano")
    assert list(tune.shown) == [CB.TUNE] and "saxophone" in tune.lead.names
    assert list(every.shown) == ["voice", "saxophone", "piano", "bass", "drums"] and list(piano.shown) == ["piano"]
    assert data.returns(tid, "organ") is None and data.returns(tid) is tune
    data.forget_returns()
    assert data.returns(tid) is not tune and data.similarity(tid) is data.similarity(tid)


def test_why_nothing_comes_back(state, data, ids, monkeypatch):
    from hz441.gui import picture_data as D

    tid = ids["mixed"]
    assert data.returns(tid) is None and data.why_no_returns(tid, CB.TUNE) == D.NOT_SEPARATED
    assert data.why_no_returns(-1, CB.TUNE) == D.NO_SONG
    separated(state.project, state.project.parts, "mixed", ("piano",))
    data.forget_returns()
    assert data.returns(tid, D.EVERY) is None and data.why_no_returns(tid, D.EVERY) == D.PARTS_NOT_READ
    _separate(state, "mixed")
    data.forget_returns()
    assert data.returns(tid, D.EVERY) is not None
    assert data.why_no_returns(tid, "organ") == "No organ in this song, or hardly any"
    assert data.why_no_returns(tid, CB.TUNE) == D.NO_TUNE   # somebody leads, so if there is none …
    monkeypatch.setattr(D, "who_leads", lambda *_a: None)
    assert data.why_no_returns(tid, CB.TUNE) == D.NO_LEADER


# --- the view ------------------------------------------------------------------------------------


@pytest.fixture
def view(app):
    """Of the theme that comes back, 64 s long, in a window of 330 × 300."""
    from hz441.gui.matrix_view import MatrixView
    from hz441.gui.song_squares import ReturnsSquare

    view = MatrixView()
    view.resize(330, 300)
    view.set_square(ReturnsSquare(beats_of(128), theme_returns()), 7, "Theme and solo")
    view.show()
    app.processEvents()
    yield view
    view.close()


def _at(view, across, down):
    """The point of the view at two moments, in seconds."""
    from PySide6.QtCore import QPointF

    place = view._place(view.width(), view.height())
    return QPointF(place.left() + across / 64 * place.width(), place.top() + down / 64 * place.height())


def test_across_and_down(app, view):
    """The first axis of a square goes across, and time goes down from the top."""
    from hz441.gui.matrix_view import as_qimage

    points = np.zeros((3, 3, 3), np.uint8)
    points[2, 0] = 255, 0, 0
    image = as_qimage(points)
    assert image.pixelColor(2, 0).red() == 255 and image.pixelColor(0, 2).red() == 0

    class Corner:
        beats = beats_of(128)

        def image(self, bins):
            out = np.zeros((bins, bins, 3), np.uint8)
            out[bins // 2:, :bins // 4] = 0, 255, 0
            return out

    view.set_square(Corner(), 7)
    seen = view.grab().toImage()
    colour = {where: seen.pixelColor(_at(view, *where).toPoint()).green() for where in ((50, 8), (8, 50), (20, 8), (50, 20))}
    assert colour == {(50, 8): 255, (8, 50): 0, (20, 8): 0, (50, 20): 0}


def test_its_place(view):
    """A square of whole pixels in the middle, under the title; the title's room is its own when there is none."""
    place = view._place(330, 300)
    assert place.width() == place.height() == int(place.width()) and place.center().x() == pytest.approx(165, abs=1)
    assert place.top() >= view.headroom() > 0 and place.bottom() <= 300
    view.set_titled(False)
    assert view._place(330, 300).width() == 292 and view._place(100, 300).width() == 92


def test_points_as_there_are_pixels(app, view, monkeypatch):
    """No points between pixels; while the size changes, those there were, then as many as fit."""
    asked, real = [], type(view.square).image
    monkeypatch.setattr(type(view.square), "image", lambda self, bins: asked.append(bins) or real(self, bins))
    before = view._image[0]
    assert before == view._place(330, 300).width()
    view.resize(230, 200)
    view.grab()
    assert not asked and view._image[0] == before
    size = view._place(230, 200).width()
    _wait(app, lambda: asked)
    app.processEvents()
    assert asked == [size] == [view._image[0]]
    view.set_playhead(10.0)
    view.grab()
    assert asked == [size]                                  # nothing is worked out for the playhead


def test_a_click_plays_the_moment_across(app, view):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    played = []
    view.beatClicked.connect(lambda *a: played.append(a))
    view.beatDoubleClicked.connect(lambda *a: played.append(a))
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=_at(view, 53.2, 5.2).toPoint())
    assert played == [(7, 53.0, 0.5)]
    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=_at(view, 5.2, 53.2).toPoint())
    assert played[-1] == (7, 5.0)
    played.clear()
    for x, y in ((2, 150), (165, 5)):                       # beside the square, and on the title
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(x, y))
    assert not played


def test_what_the_mouse_says(view):
    def said(across, down):
        at = _at(view, across, down)
        return view.text_under(at.x(), at.y(), view.beat_under(at.x(), at.y()))

    assert said(5.2, 53.2) == "0:05 across, 0:53 down\nPiano: 8 beats at 0:05 come back at 0:53"
    assert said(20.2, 40.2) == "0:20 across, 0:40 down"
    assert view.beat_under(1, 1) is None


def test_how_near_is_under_the_mouse(app, view, monkeypatch):
    """What is within two pixels, but a beat at least, and not everything in a very small picture."""
    from hz441.gui.matrix_view import FARTHEST

    reaches = []
    monkeypatch.setattr(type(view.square), "says", lambda _self, _i, _j, reach=1: reaches.append(reach) or "")
    for beats, size in ((128, 1000), (128, 200), (3000, 200)):
        view.square.beats = beats_of(beats)
        view.resize(size, size)
        view.text_under(size / 2, size / 2, 0)
    assert reaches == [1, round(2 * 128 / view._place(200, 200).width()), FARTHEST] and reaches[1] == 2


def test_the_playhead_across_and_down(app, view):
    bare = view.grab().toImage()
    view.set_playhead(32.0)
    seen = view.grab().toImage()
    place = view._place(330, 300)

    def lit(across, down):
        at = _at(view, across, down).toPoint()
        return any(seen.pixelColor(at.x() + dx, at.y() + dy).lightness() > bare.pixelColor(at.x() + dx, at.y() + dy).lightness() + 60
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    assert lit(32, 10) and lit(32, 60) and lit(10, 32) and lit(60, 32) and not lit(20, 10) and place.contains(_at(view, 32, 32))
    view.set_square(None, message="No song")
    view.grab()                                             # nothing to be at


def test_a_view_without_a_square(view):
    view.set_square(None, message="Why there is none")
    assert view.drawn is None and view.beat_under(150, 150) is None and view.message == "Why there is none"
    view.grab()


def test_a_square_in_a_file(view, tmp_path):
    """An image has a point for each of its pixels; a drawing two for each of its units."""
    from PySide6.QtGui import QImage

    asked, real = [], type(view.square).image
    view.square.image = lambda bins: asked.append(bins) or real(view.square, bins)
    view.save(str(tmp_path / "a.png"), 600)
    view.save(str(tmp_path / "a.svg"), 400)
    assert asked == [view._place(600, 600).width(), 2 * view._place(400, 400).width()]
    assert QImage(str(tmp_path / "a.png")).size().width() == 600 and "<image" in (tmp_path / "a.svg").read_text()
    assert view._image[0] == view._place(330, 300).width()  # the screen keeps its own


# --- the pictures --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["similarity", "recurrence", "returns"])
def test_two_songs_against_themselves(state, pictures, short, name):
    """Each in a view of its own, with its title; none without a song."""
    songs = [_separate(state, label) for label in ("mixed", "high")]
    picture = pictures[1][name]
    views = [picture.view() for _ in songs]
    for view, tid in zip(views, songs):
        picture.put(view, tid)
    assert [(v.track_id, v.title) for v in views] == [(tid, state.label(tid)) for tid in songs]
    assert views[0].drawn is not views[1].drawn and None not in {v.drawn for v in views}
    picture.put(views[0], -1)
    assert views[0].drawn is None and views[0].message.startswith("No song") and views[1].drawn is not None


def test_the_colour_of_recurrence(state, ids, pictures, short):
    from hz441.gui.song_squares import PLAIN

    options, made = pictures
    picture, view, told = made["recurrence"], made["recurrence"].view(), []
    picture.changed.connect(lambda: told.append(True))
    picture.put(view, ids["mixed"])
    assert (view.drawn.colours == PLAIN).all() and "Colours" not in " ".join(picture.key().notes) and len(picture.key().own) == 2
    pick(options.recurrence.colour, "parts")
    assert told and (view.drawn.colours != PLAIN).any()
    assert picture.key().notes[0].startswith("Colours") and "part A" in " ".join(picture.key().own)


def test_a_recurrence_plot_says_why_there_is_none(ids, pictures):
    from hz441.gui.picture_data import LENGTH

    picture = pictures[1]["recurrence"]
    view = picture.view()
    picture.put(view, ids["mixed"])
    assert view.drawn is None and view.message == LENGTH


def test_the_bar_of_recurrence(pictures):
    """From the ground to the whole colour, as the points have it."""
    from hz441.gui.part_colours import GROUND
    from hz441.gui.song_squares import PLAIN

    (_, bar), = pictures[1]["recurrence"].key().bars
    assert (bar.low, bar.high) == ("none", "half")
    assert np.abs(_rgb(bar.colours[0]) - _rgb(GROUND)).max() <= 1 and np.abs(_rgb(bar.colours[-1]) - 255 * PLAIN).max() <= 1


def test_what_comes_back_of_what(state, pictures):
    from hz441.gui.picture_data import EVERY

    options, made = pictures
    tid, picture = _separate(state, "mixed"), made["returns"]
    view = picture.view()
    picture.put(view, tid)
    assert options.returns.of() == CB.TUNE and list(view.drawn.shown) == [CB.TUNE] and "who leads" in " ".join(picture.key().same)
    pick(options.returns.of_box, "piano")
    assert list(view.drawn.shown) == ["piano"] and [name for name, _ in picture.key().patches] == ["Piano"]
    assert len(picture.key().same) == 2
    pick(options.returns.of_box, EVERY)
    assert {name for name, _ in picture.key().patches} == {"Voice", "Saxophone", "Piano", "Bass", "Drums"}
    assert "mixed" in " ".join(picture.key().same)
    pick(options.returns.of_box, "organ")
    assert view.drawn is None and view.message.startswith("No organ") and not picture.key().patches


def test_it_comes_back_when_the_notes_are_read(state, pictures):
    """Songs separated or read meanwhile."""
    from hz441.gui.picture_data import NOT_SEPARATED, PARTS_NOT_READ

    picture = pictures[1]["returns"]
    view = picture.view()
    tid, times, _ = separated(state.project, PartsStore(state.project.parts.root.parent / "other"), "mixed", ("piano",))
    picture.put(view, tid)
    assert view.message == NOT_SEPARATED
    separated(state.project, state.project.parts, "mixed", ("piano",))
    state.partsChanged.emit()
    assert view.drawn is None and view.message == PARTS_NOT_READ
    read(state.project.parts, state.project, tid, len(times), ("piano",))
    state.partNotesRead.emit()
    assert view.drawn is not None


# --- in the panel --------------------------------------------------------------------------------


def test_songs_against_themselves_side_by_side(app, state, short):
    """Beside the other pictures, with their legends; the options are in their forms and none of another's."""
    from hz441.gui.side_by_side import SideBySidePanel

    songs = [_separate(state, label) for label in ("mixed", "high")]
    panel = SideBySidePanel(state)
    try:
        names = ["similarity", "recurrence", "returns"]
        assert set(names) < set(panel.pictures)
        panel.options.pictures.choose(names)
        state.set_shown(songs)
        panel.resize(900, 900)
        panel.show()
        _wait(app, panel.views.full)
        assert all(panel.views.views[tid, name].drawn is not None for tid in songs for name in names)
        pick(panel.how.returns.of_box, "piano")
        _wait(app, panel.views.full)
        assert all(list(panel.views.views[tid, "returns"].drawn.shown) == ["piano"] for tid in songs)
        panel.views.set_playhead(songs[0], 5.0)
        assert panel.views.views[songs[0], "similarity"].playhead == 5.0
    finally:
        panel.form.close()
        panel.close()
