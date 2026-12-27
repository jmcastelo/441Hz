"""The image tracks of several songs under each other (Timelines, *One track, several songs*): an image as a shape for any size
(`image_shape`), the names of its rows beside it (`song_rows.RowScale`), all of it in the panel, and the list of tracks in groups."""

import time

import numpy as np
import pytest

import test_score
import test_song_rows
from helpers import click_track, pick

app, state, ids, separate, read = (getattr(test_score, name) for name in ("app", "state", "ids", "separate", "read"))
panel = test_song_rows.panel

NOTES = ("C1", *(f"n{i}" for i in range(1, 84)))
IMAGES = ("spectrogram", "pitch_energy", "notes", "measure:spectrum", "measure:harmony", "measure:timbre", "measure:pitch", "measure:bass",
          "measure:groove", "measure:modulation")


# --- many values in a pixel ----------------------------------------------------------------------


def test_many_moments_in_a_column():
    """The mean of those that begin in it; one that lasts longer fills several."""
    from hz441.gui.image_shape import over_columns

    values = np.arange(6.0)[:, None] * [1, 10]
    assert over_columns(values, np.array([0, 0, 1, 3]), 6)[:, 0] == pytest.approx([0, 0, 1.5, 4])
    assert over_columns(values, np.array([2, 2]), 3)[:, 1] == pytest.approx([20, 20])      # (what comes after is not in it)


def test_many_rows_in_a_pixel():
    """Each pixel is the mean of what it covers, so that no row is lost and none counts twice."""
    from hz441.gui.image_shape import over_rows

    values = np.array([[0, 3, 6, 9.0]])
    assert over_rows(values, 3)[0] == pytest.approx([0.75, 4.5, 8.25]) and over_rows(values, 4)[0] == pytest.approx(values[0])
    noise = np.random.default_rng(0).random((5, 84))
    assert over_rows(noise, 31).mean(1) == pytest.approx(noise.mean(1))


# --- the colours ---------------------------------------------------------------------------------


def test_one_scale_for_all_songs():
    """Wide enough for the darkest and the brightest."""
    from hz441.gui.image_shape import scale_of

    quiet, loud = np.linspace(0, 1, 1001)[:, None], np.linspace(5, 9, 101)[:, None]
    scale = scale_of("measure:harmony", [quiet, loud])
    assert (scale.low, scale.high) == pytest.approx((0.02, 8.98)) and scale.colours == "viridis" and scale_of("measure:harmony", [loud, quiet]) == scale
    assert scale_of("spectrogram", [quiet, loud]).low == pytest.approx(8.98 - 70) and scale_of("pitch_energy", [loud]).low == pytest.approx(8.98 - 60)
    assert scale_of("notes", [loud]).low == 0 and scale_of("notes", [loud]).colours == "inferno"
    empty = np.full((5, 3), np.nan)
    assert scale_of("measure:harmony", [empty, loud]) == scale_of("measure:harmony", [loud]) and scale_of("measure:harmony", [empty]).high == 1


def test_the_colour_of_a_value():
    """From one end of the map to the other, and not past them; nothing where there is no value."""
    from hz441.gui.image_shape import Scale

    scale = Scale("viridis", -10.0, 10.0)
    low, high, under, over, none = scale.rgba(np.array([-10.0, 10.0, -99.0, 99.0, np.nan]))
    assert (low == scale.table[0]).all() and (high == scale.table[-1]).all() and (low != high).any() and low[3] == 255
    assert (under == low).all() and (over == high).all() and none[3] == 0


# --- an image as a shape -------------------------------------------------------------------------


def shape_of(values, seconds=1.0, rows=None, unit=""):
    from hz441.gui.image_shape import ImageShape, Scale

    values = np.asarray(values, float)
    rows = rows or [f"row {i}" for i in range(values.shape[1])]
    return ImageShape(np.arange(len(values)) * seconds, len(values) * seconds, values, rows, Scale("viridis", 0.0, 1.0), unit)


def pixel(laid, x, y):
    return laid.image.pixelColor(x, y).getRgb()


def colour(shape, value):
    return tuple(int(c) for c in shape.scale.rgba(np.float32([value]))[0])


def test_a_beat_and_a_row(app):
    """A beat is as wide as it lasts, and the first row is at the foot."""
    shape = shape_of([[0, 1.0], [0.5, 0]])
    laid = shape.lay_out(10.0, 5.0, -80.0, 100.0, 0.0, 2.0)
    assert laid.place.getRect() == (5, 20, 20, 80) and (laid.image.width(), laid.image.height()) == (20, 2)
    assert [pixel(laid, x, 1) for x in (0, 9, 10, 19)] == [colour(shape, v) for v in (0, 0, 0.5, 0.5)]
    assert [pixel(laid, x, 0) for x in (0, 9, 10, 19)] == [colour(shape, v) for v in (1, 1, 0, 0)]


def test_only_what_is_in_sight(app):
    shape = shape_of(np.linspace(0, 1, 100)[:, None])
    laid = shape.lay_out(10.0, 0.0, -80.0, 80.0, 40.0, 42.0)
    assert laid.place.left() == 400 and laid.image.width() == 20
    assert (pixel(laid, 0, 0), pixel(laid, 19, 0)) == (colour(shape, 40 / 99), colour(shape, 41 / 99))


def test_small(app):
    """Far more moments and rows than pixels: each pixel is the mean of its own."""
    values = np.zeros((1000, 40))
    values[500:, 20:] = 1.0
    laid = shape_of(values, 0.02).lay_out(0.5, 0.0, -4.0, 4.0, 0.0, 20.0)
    assert (laid.image.width(), laid.image.height()) == (10, 4)
    shape = shape_of(values)
    assert [pixel(laid, x, y) for x, y in ((9, 0), (9, 3), (0, 0))] == [colour(shape, v) for v in (1, 0, 0)]
    values[::2] = 0
    assert pixel(shape_of(values, 0.02).lay_out(0.5, 0.0, -4.0, 4.0, 0.0, 20.0), 9, 0) == colour(shape, 0.5)


def test_what_is_said_of_a_value(app):
    """The name of the row and the value, with its unit if it has one."""
    shape = shape_of([[0.123456, -20.0], [np.nan, 1.0]], rows=["C", "D"])
    assert shape.describe(0.5, 0.2, 0.1) == "C, 0.123" and shape.describe(0.5, 0.7, 0.1) == "D, −20" and shape.describe(1.5, 0.2, 0.1) == "C, –"
    assert shape_of([[-20.4]], rows=["1 kHz"], unit="dB").describe(0.5, 0.5, 0.1) == "1 kHz, −20 dB"
    assert shape.describe(2.0, 0.2, 0.1) == shape.describe(-0.1, 0.2, 0.1) == shape.describe(0.5, 1.0, 0.1) == ""


def test_an_image_over_another_axis(app):
    """Only the beats that have a place, where it is."""
    values = np.arange(10.0)[:, None] / 10
    placed = shape_of(values).placed(lambda t: np.where(np.asarray(t) < 4, np.nan, np.asarray(t) * 2 + 100))
    assert placed.edges[[0, -1]] == pytest.approx([108, 120]) and placed.values[:, 0] == pytest.approx(values[4:, 0])
    assert placed.describe(108.5, 0.5, 0.1) == "row 0, 0.4"


# --- the names beside the rows -------------------------------------------------------------------


@pytest.mark.parametrize("tall, named", [(200, [0, 12, 24, 36, 48, 60, 72]), (60, [12, 36, 60]), (40, [12, 48]), (14, [36])])
def test_the_cs_that_are_named(tall, named):
    """All of them, or as many as there is room for, evenly."""
    from hz441.gui.song_rows import rows_named

    assert rows_named(NOTES, tall) == named


def test_the_other_rows_that_are_named():
    """Of a few rows all, of many some; of the modulation spectrum each band once, in its middle."""
    from hz441.features.extract import modulation_rows
    from hz441.gui.song_rows import NAMES, rows_named

    classes = [str(i) for i in range(12)]
    assert rows_named(classes[:5], 100) == [0, 1, 2, 3, 4] and rows_named(classes, 40) == [2, 6, 10] and rows_named(classes, 5) == [6]
    assert len(rows_named([str(i) for i in range(128)], 1000)) <= NAMES
    assert rows_named(modulation_rows(), 200) == [2, 7, 12, 17, 22, 27]


def test_a_name_stands_at_its_row(app):
    """In the row of each song: what is under the mouse there has that name."""
    from PySide6.QtGui import QFont

    from hz441.gui.song_rows import RowItem, RowScale

    beside = RowScale({0: NOTES, 2: NOTES}, QFont())
    (_, at), = beside.tickValues(3.0, 0.0, 600.0)           # (a chart from the top down)
    names = beside.tickStrings(at, 1.0, 1.0)
    assert len(at) == 14 and names[0] == names[7] == "C1" and max(at[:7]) < 1 and 2 < min(at[7:]) and max(at[7:]) < 3
    items = {row: RowItem(shape_of(np.zeros((4, 84)), rows=NOTES), row) for row in (0, 2)}
    assert [items[int(y)].said(1.0, y).partition(",")[0] for y in at] == names
    assert len(beside.tickValues(3.0, 0.0, 150.0)[0][1]) < 14


def test_a_band_without_its_rates(app):
    """Its name alone, and the scale is as wide as the longest."""
    from PySide6.QtGui import QFont, QFontMetrics

    from hz441.gui.song_rows import RowScale

    beside = RowScale({0: ["low · slow", "low · fast", "low and more · slow"]}, QFont())
    assert beside.tickStrings(beside.tickValues(1.0, 0.0, 300.0)[0][1], 1.0, 1.0) == ["low and more"]
    widths = [QFontMetrics(QFont()).horizontalAdvance(text) for text in ("low and more", "low and more · slow")]
    assert widths[0] < beside.width() < widths[1]


# --- in the panel --------------------------------------------------------------------------------


@pytest.fixture
def two(state, ids):
    """Two songs, checked, the first in focus."""
    tids = [ids["low"], ids["high"]]
    state.set_shown(tids)
    state.set_focus(tids[0])
    return tids


def drawn(panel):
    return [panel._shapes[tid].drawn for tid in panel._rows]


@pytest.mark.parametrize("key", IMAGES)
def test_an_image_for_each_song(app, state, two, panel, key):
    """Its own values in its row, the same colours for all, what they mean at the side, and the rows named."""
    from hz441.analysis.timeline import song_series
    from hz441.gui.timelines_panel import bar_label

    pick(panel.source, key)
    app.processEvents()
    assert panel._rows == two and [type(shape).__name__ for shape in drawn(panel)] == ["ImageShape"] * 2
    for tid, shape in zip(two, drawn(panel)):
        s = song_series(key, panel._context(tid, False))
        assert np.array_equal(shape.values, s.values) and shape.rows == s.rows and shape.edges[-1] == pytest.approx(s.duration)
    first, second = drawn(panel)
    assert first.scale == second.scale and panel._shapes[two[0]].laid is not None
    bar = panel.glw.getItem(0, 2)
    assert bar.levels() == pytest.approx((first.scale.low, first.scale.high)) and bar.getAxis("right").labelText == bar_label(key, s)
    names = panel.plots[0].getAxis("right")
    assert names.isVisible() and set(names._name.values()) <= {name.partition(" · ")[0] for name in s.rows} and len(names._name) >= 4
    assert panel.how_shown.isHidden()


def test_the_low_song_and_the_high_one(two, panel):
    """The low one has its notes under those of the high one."""
    pick(panel.source, "notes")
    middles = [float((shape.values.mean(0) * np.arange(84)).sum() / shape.values.mean(0).sum()) for shape in drawn(panel)]
    assert middles[0] < middles[1] - 12


def test_a_note_under_the_mouse(state, two, panel):
    """The song, the row there and its value; in per cent also the time in the song."""
    pick(panel.source, "notes")
    shape = drawn(panel)[1]
    row = int(np.argmax(shape.values[10]))
    x, y = float(shape.middles[10]), test_song_rows.middle(panel, two[1], (row + 0.5) / 84)
    value = f"{shape.values[10, row]:.3g}"
    assert panel._describe_x(x, y).endswith(f"{state.label(two[1])} · {shape.rows[row]}, {value}")
    pick(panel.time_mode, "percent")
    assert panel._describe_x(x / shape.edges[-1] * 100, y).endswith(f" · {shape.rows[row]}, {value}")
    pick(panel.source, "spectrogram")
    assert panel._describe_x(x, y).endswith(" dB")


def test_a_click_on_an_image(app, state, two, panel):
    """A click of the mouse in the second row plays that song from there."""
    asked = []
    state.seekRequested.connect(lambda *it: asked.append(it))
    pick(panel.source, "spectrogram")
    app.processEvents()
    click_track(panel, 0, 5.0, height=0.75)
    assert asked[-1] == (two[1], pytest.approx(5.0, abs=0.1))


def test_smoothed(two, panel):
    pick(panel.source, "spectrogram")
    rough = drawn(panel)[0].values
    panel.smoothing.setValue(4.0)
    smooth = drawn(panel)[0].values
    assert smooth.shape == rough.shape and np.abs(np.diff(smooth, axis=0)).mean() < 0.5 * np.abs(np.diff(rough, axis=0)).mean()


def test_images_aligned(app, state, ids, panel):
    """A song and its copy: the same moments one under the other."""
    state.set_shown([ids["low"], ids["low_copy"]])
    state.set_focus(ids["low"])
    pick(panel.source, "measure:harmony")
    pick(panel.time_mode, "aligned")
    end = time.monotonic() + 20
    while len(panel._shapes) < 2:
        assert time.monotonic() < end
        app.processEvents()
        time.sleep(0.005)
    first, second = drawn(panel)
    assert second.edges == pytest.approx(first.edges[:len(second.edges)], abs=0.6)


def test_images_per_frame(app, state, two, panel):
    """Per beat until the songs are analysed; then many more moments, and a spectrogram of twice as many bands."""
    pick(panel.source, "spectrogram")
    beats, bands = drawn(panel)[0].values.shape
    pick(panel.resolution, "frame")
    assert "analysing 2 songs" in panel.info.text() and drawn(panel)[0].values.shape == (beats, bands)
    end = time.monotonic() + 40
    while "analysing" in panel.info.text():
        assert time.monotonic() < end
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert [shape.values.shape[1] for shape in drawn(panel)] == [2 * bands] * 2 and len(drawn(panel)[0].values) > 10 * beats
    assert all(item.laid.image.width() < 1000 for item in panel._shapes.values())


def test_one_song_has_the_scale_of_its_own(two, panel):
    """In *One song, several tracks*, as before."""
    from hz441.gui.image_shape import scale_of

    pick(panel.mode, "song")
    panel._set_tracks(["spectrogram", "notes"])
    panel._tracks_changed()
    for row, key in enumerate(("spectrogram", "notes")):
        scale = scale_of(key, [panel.images[row].values])
        assert panel.glw.getItem(row, 2).levels() == pytest.approx((scale.low, scale.high))


# --- the list of tracks --------------------------------------------------------------------------


def groups(box):
    from hz441.gui.picker import PATH

    found = {}
    for i in range(box.count()):
        group, = box.itemData(i, PATH)
        found.setdefault(group, []).append(box.itemData(i))
    return found


def test_the_groups_of_the_list(state, panel):
    """Those of *Add track*, with the same tracks: every measure, and the components of the current space alone."""
    from hz441.embedding.measures import MEASURES

    found = groups(panel.source)
    pick(panel.mode, "song")
    panel._fill_add_menu()
    menus = [action.menu() for action in panel.add_menu.actions()]
    own = [menu for menu in menus if not menu.title().startswith("Space '")]
    assert list(found) == [menu.title() for menu in own] and [len(keys) for keys in found.values()] == [len(menu.actions()) for menu in own]
    keys = [key for keys in found.values() for key in keys]
    assert len(set(keys)) == len(keys) and {key.partition(":")[2] for key in keys if key.startswith("measure:")} == set(MEASURES)
    assert {key for key in keys if key.startswith("pc:")} == {f"pc:@:{k}" for k in range(min(4, state.embedding.coords.shape[1]))}
    assert set(IMAGES) <= set(keys) and {"river", "chords", "form", "novelty", "stays"} <= set(keys)


def test_a_component_says_its_space(state, panel):
    """In the closed list, where its group is not seen."""
    pick(panel.source, "pc:@:0")
    assert panel.source.currentText() == f"{state.embedding.name} PC1"


def test_every_track_can_be_compared(state, separate, read, ids, panel):
    """One after another, of a song with parts and one without: none of them fails."""
    state.set_shown([read(separate("mixed", "saxophone")), ids["high"]])
    for i in range(panel.source.count()):
        panel.source.setCurrentIndex(i)
        assert len(panel.plots) == 1 and len(panel._x_of) == 2, panel.source.currentText()


def test_picked_by_hand(app, two, panel):
    """The list opens at the group of the track shown; a click opens another group, and one on a track draws it."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    pick(panel.source, "measure:loudness")
    QTest.mouseClick(panel.source, Qt.MouseButton.LeftButton)
    view = panel.source._popup.view

    def at(text, parent=None):
        model = view.model()
        rows = range(model.rowCount(parent) if parent is not None else model.rowCount())
        return next(i for i in (model.index(r, 0, parent) if parent is not None else model.index(r, 0) for r in rows) if i.data().startswith(text))

    def click(index):
        view.scrollTo(index)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.visualRect(index).center())

    assert view.isExpanded(at("Dynamics and texture")) and not view.isExpanded(at("Sound"))
    click(at("Sound"))
    assert view.isExpanded(at("Sound"))
    click(at("Spectrogram", at("Sound")))
    assert panel.source._popup is None and panel.source.currentData() == "spectrogram"
    assert [type(shape).__name__ for shape in drawn(panel)] == ["ImageShape"] * 2
